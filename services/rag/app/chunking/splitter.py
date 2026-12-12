"""Markdown-structure-aware chunking, measured in tokens.

Works on any Markdown the loaders produce; it relies only on generic syntax (ATX headings
`#`..`######`, `|` table rows, ``` / ~~~ code fences, blank-line paragraphs), never on what a
particular document says.

1. Pages are joined into one text, so a section that runs across a page break stays together;
   every chunk is mapped back to the page(s) its text came from.
2. A heading stack turns headings into a section path, e.g. ["Leave Policy", "Sick Leave"]. A
   heading of level n closes every open heading of level >= n, so skipped levels are fine.
3. Each section is cut into units: its text (heading included) and its tables. A unit that is too
   big is split: text with the recursive splitter (the only place overlap applies), tables by rows
   with the header row repeated in every piece.
4. Units are packed into chunks. A new chunk starts at each heading unless the current one is
   still under `min_tokens`, so heading-only and tiny sections join the next section instead of
   becoming fragments. A chunk's section path is the common prefix of the sections it holds.

A document without headings is one section and is split exactly like the plain recursive splitter.

`MarkdownSectionSplitter` is the LangChain entry point (a document transformer): the page
Documents of one file in, chunk Documents out.
"""

import bisect
import re
from dataclasses import dataclass, field
from functools import lru_cache

import tiktoken
from langchain_core.documents import BaseDocumentTransformer, Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# The tokenizer used by text-embedding-3-small (and close to gpt-4o-mini's).
ENCODING = "cl100k_base"
# Coarse to fine: paragraphs, lines, sentences, words, characters.
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
PAGE_SEPARATOR = "\n\n"
UNIT_SEPARATOR = "\n\n"
BREADCRUMB_SEPARATOR = " > "

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(```|~~~)")
_TABLE_DELIMITER = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


@lru_cache
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING)


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text, disallowed_special=()))


def clean_heading(title: str) -> str:
    """Heading text without Markdown emphasis/code marks and with collapsed whitespace."""
    return " ".join(re.sub(r"[*_`]+", "", title).split())


def breadcrumb(path: list[str]) -> str:
    return BREADCRUMB_SEPARATOR.join(path)


@dataclass
class TextChunk:
    text: str
    tokens: int  # of embed_text, i.e. what is actually embedded
    page_start: int | None  # 1-based; None when the source has no pages (DOCX, TXT)
    page_end: int | None
    section_path: list[str] = field(default_factory=list)

    @property
    def section(self) -> str:
        return breadcrumb(self.section_path)

    @property
    def embed_text(self) -> str:
        """The chunk with its heading path in front: what gets embedded."""
        return with_section(self.section, self.text)


def with_section(section: str, text: str) -> str:
    return f"{section}\n\n{text}" if section else text


# ---- parsing --------------------------------------------------------------------------------

@dataclass
class _Item:
    kind: str  # "heading" | "text" | "table"
    start: int
    end: int
    level: int = 0
    title: str = ""


def _parse(text: str) -> list[_Item]:
    """Split Markdown into headings, tables and runs of other text (paragraphs, lists, code)."""
    items: list[_Item] = []
    current: _Item | None = None
    fence: str | None = None
    pos = 0

    def flush() -> None:
        nonlocal current
        if current is not None:
            items.append(current)
            current = None

    for line in text.splitlines(keepends=True):
        start = pos
        pos += len(line)
        body = line.rstrip("\r\n")
        end = start + len(body)
        stripped = body.strip()

        if fence is None:
            heading = _HEADING.match(body)
            if heading and clean_heading(heading.group(2)):
                flush()
                items.append(_Item("heading", start, end, len(heading.group(1)), clean_heading(heading.group(2))))
                continue
            if stripped.startswith("|"):
                if current is None or current.kind != "table":
                    flush()
                    current = _Item("table", start, end)
                current.end = end
                continue
            if not stripped:
                if current is not None and current.kind == "table":
                    flush()
                continue  # blank lines inside a text run stay part of it via the span
            if (match := _FENCE.match(body)) is not None:
                fence = match.group(1)
        elif stripped.startswith(fence):
            fence = None  # closing fence: still part of the text run below

        if current is None or current.kind != "text":
            flush()
            current = _Item("text", start, end)
        current.end = end
    flush()
    return items


@dataclass
class _Unit:
    text: str
    start: int  # span in the joined text, for page mapping
    end: int
    path: list[str]
    opens_section: bool = False  # first unit of a section that has a heading
    group: int | None = None  # pieces of one oversized run share a group (they overlap)


# ---- chunker ----------------------------------------------------------------------------------

class MarkdownChunker:
    def __init__(self, chunk_tokens: int, overlap_tokens: int, min_tokens: int):
        self._chunk_tokens = chunk_tokens
        self._overlap_tokens = overlap_tokens
        self._min_tokens = min_tokens

    def split(self, pages: list[str], paginated: bool = True) -> list[TextChunk]:
        page_starts, pos = [], 0
        for page in pages:
            page_starts.append(pos)
            pos += len(page) + len(PAGE_SEPARATOR)
        text = PAGE_SEPARATOR.join(pages)

        chunks = self._pack(self._units(text))
        out = []
        for units in chunks:
            path = _common_prefix([u.path for u in units])
            body = UNIT_SEPARATOR.join(u.text for u in units)
            if paginated:
                start, end = min(u.start for u in units), max(u.end for u in units)
                page_start = bisect.bisect_right(page_starts, start)
                page_end = bisect.bisect_right(page_starts, max(end - 1, start))
            else:
                page_start = page_end = None
            out.append(TextChunk(body, count_tokens(with_section(breadcrumb(path), body)),
                                 page_start, page_end, path))
        return out

    # -- sections -> units

    def _units(self, text: str) -> list[_Unit]:
        units: list[_Unit] = []
        stack: list[tuple[int, str]] = []  # (level, title) of the open headings
        group = 0
        path: list[str] = []
        run: list[_Item] = []  # heading + text items waiting to become one text unit
        opens = False

        def emit_run() -> None:
            nonlocal run, opens, group
            if not run:
                return
            start, end = run[0].start, run[-1].end
            heads = [i for i in run if i.kind == "heading"]  # headings only ever lead a run
            lead_len = heads[-1].end - start if heads else 0
            pieces = self._fit_text(text[start:end], start, path, lead_len)
            group += 1
            for i, (piece, s, e) in enumerate(pieces):
                units.append(_Unit(piece, s, e, path, opens_section=opens and i == 0,
                                   group=group if len(pieces) > 1 else None))
            run, opens = [], False

        def headings_only() -> bool:
            return bool(run) and all(i.kind == "heading" for i in run)

        for item in _parse(text):
            if item.kind == "heading":
                # A heading with nothing under it (a parent followed by its first subheading)
                # is carried into the next section instead of becoming a chunk of its own.
                if not headings_only():
                    emit_run()
                while stack and stack[-1][0] >= item.level:
                    stack.pop()
                stack.append((item.level, item.title))
                path = [title for _, title in stack]
                run.append(item)
                opens = True
            elif item.kind == "text":
                run.append(item)
            else:  # table: its own unit(s), never cut mid-row
                lead = None
                if headings_only():  # a section that starts with a table: headings lead its first piece
                    lead = (text[run[0].start:run[-1].end], run[0].start)
                    run = []
                else:
                    emit_run()
                for i, (piece, s, e) in enumerate(self._fit_table(text[item.start:item.end], item.start, path, lead)):
                    units.append(_Unit(piece, s, e, path, opens_section=lead is not None and i == 0))
                opens = False
        emit_run()
        return units

    def _budget(self, path: list[str]) -> int:
        """Tokens left for text once the breadcrumb and its separator are counted."""
        crumb = breadcrumb(path)
        return max(self._chunk_tokens - (count_tokens(crumb) + 1 if crumb else 0), 50)

    def _fits(self, text: str, path: list[str]) -> bool:
        return count_tokens(with_section(breadcrumb(path), text)) <= self._chunk_tokens

    def _fit_text(self, chunk: str, offset: int, path: list[str], lead_len: int = 0) -> list[tuple[str, int, int]]:
        """Fit text into chunk-sized pieces. The first `lead_len` chars are the section's heading
        lines: only the body is split, and the headings go in front of its first piece."""
        if self._fits(chunk, path):
            return [(chunk, offset, offset + len(chunk))]
        lead = chunk[:lead_len]
        body_start = lead_len + (len(chunk[lead_len:]) - len(chunk[lead_len:].lstrip()))
        body = chunk[body_start:]
        budget = self._budget(path) - (count_tokens(lead) + 1 if lead else 0)
        budget = max(budget, 50)
        splitter = _recursive_splitter(budget, min(self._overlap_tokens, budget // 4))
        pieces, cursor = [], 0
        for piece in splitter.split_text(body):
            found = body.find(piece, cursor)
            if found == -1:
                found = body.find(piece)
            start = max(found, 0)
            cursor = start + 1  # pieces overlap, so the next one may start before this one ends
            pieces.append((piece, offset + body_start + start, offset + body_start + start + len(piece)))
        if lead and pieces:
            piece, _, end = pieces[0]
            pieces[0] = (lead + UNIT_SEPARATOR + piece, offset, end)
        elif lead:
            pieces = [(lead, offset, offset + lead_len)]
        return pieces

    def _fit_table(self, table: str, offset: int, path: list[str],
                   lead: tuple[str, int] | None = None) -> list[tuple[str, int, int]]:
        """Split a table by rows, repeating its header row(s) in every piece. `lead` (text, start)
        is put in front of the first piece: the headings of a section that opens with the table."""
        lead_text = lead[0] + UNIT_SEPARATOR if lead else ""
        if self._fits(lead_text + table, path):
            return [(lead_text + table, lead[1] if lead else offset, offset + len(table))]
        lines, starts, pos = table.split("\n"), [], 0
        for line in lines:
            starts.append(offset + pos)
            pos += len(line) + 1
        n_header = 2 if len(lines) > 1 and _TABLE_DELIMITER.match(lines[1]) else 1
        header = "\n".join(lines[:n_header])

        pieces: list[tuple[str, int, int]] = []
        rows: list[int] = []

        def prefix() -> str:
            return lead_text if not pieces else ""  # the lead goes on the first piece only

        def flush() -> None:
            if rows:
                body = prefix() + "\n".join([header] + [lines[i] for i in rows])
                start = lead[1] if lead and not pieces else starts[rows[0]]
                pieces.append((body, start, starts[rows[-1]] + len(lines[rows[-1]])))
                rows.clear()

        for i in range(n_header, len(lines)):
            candidate = prefix() + "\n".join([header] + [lines[j] for j in rows] + [lines[i]])
            if rows and not self._fits(candidate, path):
                flush()
            if not self._fits(prefix() + "\n".join([header, lines[i]]), path):
                flush()
                if lead and not pieces:  # the lead can't share a piece with this row
                    pieces.append((lead[0], lead[1], lead[1] + len(lead[0])))
                if not self._fits("\n".join([header, lines[i]]), path):
                    pieces.extend(self._fit_text(lines[i], starts[i], path))  # one huge row: split as text
                    continue
            rows.append(i)
        flush()
        if lead and not pieces:
            pieces.append((lead[0], lead[1], lead[1] + len(lead[0])))
        return pieces or [(header, offset, offset + len(header))]

    # -- units -> chunks

    def _pack(self, units: list[_Unit]) -> list[list[_Unit]]:
        chunks: list[list[_Unit]] = []
        current: list[_Unit] = []

        def tokens(group: list[_Unit]) -> int:
            path = _common_prefix([u.path for u in group])
            return count_tokens(with_section(breadcrumb(path), UNIT_SEPARATOR.join(u.text for u in group)))

        for unit in units:
            if current:
                new_section = unit.opens_section and tokens(current) >= self._min_tokens
                same_split = unit.group is not None and current[-1].group == unit.group
                too_big = tokens(current + [unit]) > self._chunk_tokens
                if new_section or same_split or too_big:
                    chunks.append(current)
                    current = []
            current.append(unit)
        if current:
            chunks.append(current)
        return chunks


def _common_prefix(paths: list[list[str]]) -> list[str]:
    prefix = list(paths[0])
    for path in paths[1:]:
        n = 0
        while n < len(prefix) and n < len(path) and prefix[n] == path[n]:
            n += 1
        prefix = prefix[:n]
    return prefix


@lru_cache
def _recursive_splitter(chunk_tokens: int, overlap_tokens: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING,
        chunk_size=chunk_tokens,
        chunk_overlap=overlap_tokens,
        separators=SEPARATORS,
        keep_separator="end",  # sentences keep their full stop; chunks don't start with ". "
    )


# Page-level keys set by the loader that don't belong on chunks.
_PAGE_KEYS = ("page", "paginated")


def embed_text(doc: Document) -> str:
    """What gets embedded and BM25-indexed for a chunk Document: its section path, then its text."""
    return with_section(doc.metadata.get("section", ""), doc.page_content)


class MarkdownSectionSplitter(BaseDocumentTransformer):
    """LangChain document transformer around MarkdownChunker.

    Takes the page Documents of one file (as DocumentFileLoader yields them) and returns one
    Document per chunk: `page_content` is the chunk text; metadata is the file's metadata plus
    chunk_index, tokens (of the embedded text), section / section_path (when under a heading) and
    page_start / page_end (when the file has pages).
    """

    def __init__(self, chunk_tokens: int, overlap_tokens: int, min_tokens: int):
        self._chunker = MarkdownChunker(chunk_tokens, overlap_tokens, min_tokens)

    def transform_documents(self, documents, **kwargs) -> list[Document]:
        documents = list(documents)
        if not documents:
            return []
        if len({d.metadata.get("source") for d in documents}) > 1:
            raise ValueError("MarkdownSectionSplitter takes the pages of one file at a time")
        first = documents[0].metadata
        paginated = first.get("paginated", "page" in first)
        file_meta = {k: v for k, v in first.items() if k not in _PAGE_KEYS}

        chunks = [c for c in self._chunker.split([d.page_content for d in documents], paginated)
                  if c.text.strip()]
        out = []
        for index, chunk in enumerate(chunks):
            meta = {**file_meta, "chunk_index": index, "tokens": chunk.tokens}
            if chunk.section_path:
                meta["section"] = chunk.section
                meta["section_path"] = chunk.section_path
            if chunk.page_start is not None:
                meta["page_start"] = chunk.page_start
                meta["page_end"] = chunk.page_end
            out.append(Document(page_content=chunk.text, metadata=meta))
        return out
