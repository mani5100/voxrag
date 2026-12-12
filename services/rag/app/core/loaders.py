"""Document loaders: every format is converted to Markdown.

- PDF: PyMuPDF4LLM (layout-aware; headings, lists and tables come out as Markdown), per page.
- DOCX: mammoth (DOCX -> semantic HTML) then markdownify (HTML -> Markdown).
- TXT / MD: decoded as-is; plain text is already valid Markdown.

`DocumentFileLoader` is the LangChain entry point: one `Document` per PDF page, one for the other
formats. Every Document carries the file-level metadata: source, file_type, size_bytes, sha256,
plus what the file itself stores, normalized to the same keys for every format (title, author,
subject, keywords, creator, producer, last_modified_by, created, modified, total_pages; keys the
file doesn't provide are left out), and `page` (1-based) when the format has pages.
"""

import hashlib
import io
import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from xml.etree import ElementTree

import mammoth
import pymupdf
import pymupdf4llm
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from markdownify import markdownify

from app.core.text_cleaning import remove_control_chars, repair_unmapped_glyphs

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")


@dataclass
class LoadedDocument:
    pages: list[str]  # PDF: one Markdown entry per page. Other formats: a single entry.
    paginated: bool  # False when the format doesn't store page numbers
    metadata: dict


def clean_text(text: str) -> str:
    """Light cleanup shared by every format: control characters out, `�` from unmapped PDF font
    glyphs repaired from context (see text_cleaning.py), runs of blank lines collapsed."""
    text = repair_unmapped_glyphs(remove_control_chars(text))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _compact(meta: dict) -> dict:
    return {k: v for k, v in meta.items() if v not in (None, "", [])}


# PDF dates look like D:20240102030405+05'30' (everything after the year is optional).
_PDF_DATE = re.compile(r"D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?([Zz+\-])?(\d{2})?'?(\d{2})?")


def _pdf_date(raw: str | None) -> str | None:
    """Turn a PDF date string into ISO 8601; return the raw value if it can't be parsed."""
    if not raw:
        return None
    m = _PDF_DATE.match(raw.strip())
    if not m:
        return raw
    year, month, day, hour, minute, second, sign, tz_h, tz_m = m.groups()
    try:
        tz = None
        if sign in ("Z", "z"):
            tz = timezone.utc
        elif sign in ("+", "-"):
            offset = timedelta(hours=int(tz_h or 0), minutes=int(tz_m or 0))
            tz = timezone(offset if sign == "+" else -offset)
        return datetime(int(year), int(month or 1), int(day or 1), int(hour or 0),
                        int(minute or 0), int(second or 0), tzinfo=tz).isoformat()
    except ValueError:
        return raw


def load_pdf(data: bytes) -> LoadedDocument:
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        info = doc.metadata or {}
        page_chunks = pymupdf4llm.to_markdown(
            doc,
            page_chunks=True,  # one result per page, so chunks keep their page numbers
            header=False,  # drop repeating page headers/footers: noise for retrieval
            footer=False,
            use_ocr=False,  # no OCR engine in the image; scanned pages come back empty
            show_progress=False,
        )
    pages = [clean_text(chunk["text"]) for chunk in page_chunks]

    meta = {
        "total_pages": len(pages),
        "title": info.get("title"),
        "author": info.get("author"),
        "subject": info.get("subject"),
        "keywords": info.get("keywords"),
        "creator": info.get("creator"),
        "producer": info.get("producer"),
        "created": _pdf_date(info.get("creationDate")),
        "modified": _pdf_date(info.get("modDate")),
    }
    return LoadedDocument(pages=pages, paginated=True, metadata=_compact(meta))


# DOCX core properties live in docProps/core.xml inside the zip.
_CORE_NS = {
    "cp": "http://schemas.openxmlformats.org/package/2006/metadata/core-properties",
    "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/",
}
_CORE_FIELDS = {
    "title": "dc:title",
    "author": "dc:creator",
    "subject": "dc:subject",
    "keywords": "cp:keywords",
    "last_modified_by": "cp:lastModifiedBy",
    "created": "dcterms:created",
    "modified": "dcterms:modified",
}


def _docx_core_properties(data: bytes) -> dict:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            root = ElementTree.fromstring(zf.read("docProps/core.xml"))
    except (KeyError, zipfile.BadZipFile, ElementTree.ParseError):
        return {}
    meta = {}
    for key, tag in _CORE_FIELDS.items():
        el = root.find(tag, _CORE_NS)
        if el is not None and el.text:
            meta[key] = el.text.strip()
    return meta


def load_docx(data: bytes) -> LoadedDocument:
    # Images are dropped: they'd otherwise be inlined as huge base64 data URIs.
    html = mammoth.convert_to_html(
        io.BytesIO(data), convert_image=mammoth.images.img_element(lambda image: {})
    ).value
    markdown = markdownify(html, heading_style="ATX", bullets="-", strip=["img"], table_infer_header=True)
    return LoadedDocument(
        pages=[clean_text(markdown)], paginated=False, metadata=_compact(_docx_core_properties(data))
    )


def load_text(data: bytes) -> LoadedDocument:
    """Plain text and Markdown files: decode and keep as-is (plain text is valid Markdown)."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = data.decode("utf-8", errors="replace")
    return LoadedDocument(pages=[clean_text(text)], paginated=False, metadata={})


def load_document(filename: str, data: bytes) -> LoadedDocument:
    """Load a supported file from bytes as Markdown. Blocking: call it from a worker thread."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return load_pdf(data)
    if ext == ".docx":
        return load_docx(data)
    if ext in (".txt", ".md"):
        return load_text(data)
    raise ValueError(f"Unsupported file type: {ext or '(none)'}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}")


class DocumentFileLoader(BaseLoader):
    """LangChain loader for PDF, DOCX, TXT and MD, from a path or from bytes (uploads).

    PDF pages become separate Documents (`metadata["page"]`), so chunks can be mapped back to
    pages; DOCX, TXT and MD have no pages and become one Document (`metadata["paginated"]` is
    False). Loading is blocking: in async code use `aload()` / `alazy_load()`, which run it in a
    worker thread.
    """

    def __init__(self, file_path: str | Path, data: bytes | None = None):
        self._name = Path(file_path).name
        self._path = Path(file_path)
        self._data = data

    def lazy_load(self) -> Iterator[Document]:
        data = self._data if self._data is not None else self._path.read_bytes()
        loaded = load_document(self._name, data)
        metadata = {
            "source": self._name,
            "file_type": Path(self._name).suffix.lower().lstrip("."),
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            **loaded.metadata,
            "paginated": loaded.paginated,
        }
        for number, text in enumerate(loaded.pages, start=1):
            page_meta = {**metadata, "page": number} if loaded.paginated else dict(metadata)
            yield Document(page_content=text, metadata=page_meta)
