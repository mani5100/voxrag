"""Preview how documents will be chunked, using exactly the service's loader and splitter.

    cd services/rag
    uv run python -m scripts.preview_chunks ../../data/a.pdf ../../data/b.docx
    uv run python -m scripts.preview_chunks ../../data/a.pdf --chunk-size 300 --chunk-overlap 40 --min-tokens 80

Nothing is embedded or stored. Writes, per document, to ../../output/<file>/:
    document_metadata.json   document-level metadata (what would be stored on every chunk)
    chunks.md                every chunk with its section, pages and token count, readable
    chunks.jsonl             the exact Qdrant payload of every chunk, one per line
    summary.md               chunk count and size distribution
"""

import argparse
import json
import re
import statistics
from pathlib import Path

from app.chunking.splitter import MarkdownSectionSplitter
from app.config import get_settings
from app.core.loaders import DocumentFileLoader

REPO_ROOT = Path(__file__).resolve().parents[3]


def pages_label(start: int | None, end: int | None) -> str:
    if start is None:
        return "no pages"
    return f"p. {start}" if start == end else f"pp. {start}-{end}"


def preview(path: Path, out_root: Path, splitter: MarkdownSectionSplitter, size: int, overlap: int, min_tokens: int) -> None:
    chunks = splitter.transform_documents(DocumentFileLoader(path).load())
    payloads = [{**c.metadata, "content": c.page_content} for c in chunks]
    chunk_keys = ("content", "chunk_index", "tokens", "section", "section_path", "page_start", "page_end")
    document_metadata = {k: v for k, v in payloads[0].items() if k not in chunk_keys} if payloads else {}
    out = out_root / re.sub(r"[^A-Za-z0-9._-]+", "-", path.stem)
    out.mkdir(parents=True, exist_ok=True)

    (out / "document_metadata.json").write_text(json.dumps(document_metadata, indent=2, ensure_ascii=False))

    with (out / "chunks.jsonl").open("w") as f:
        for payload in payloads:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    setup = f"Markdown-section chunker, {size} tokens, {overlap} overlap, {min_tokens} min"
    lines = [f"# Chunks: {path.name}", "", f"{setup} · **{len(payloads)} chunks**", ""]
    for i, c in enumerate(payloads):
        lines += [f"## Chunk {i}", f"`{pages_label(c.get('page_start'), c.get('page_end'))}` · `{c['tokens']} tokens`",
                  f"Section: **{c.get('section') or '(none)'}**", "",
                  "```text", c["content"].replace("```", "'''"), "```", ""]
    (out / "chunks.md").write_text("\n".join(lines))

    tokens = sorted(c["tokens"] for c in payloads) or [0]
    spanning = sum(c.get("page_start") is not None and c["page_start"] != c["page_end"] for c in payloads)
    with_section = sum(bool(c.get("section_path")) for c in payloads)
    with_table = sum("\n|" in "\n" + c["content"] for c in payloads)
    summary = [
        f"# Summary: {path.name}", "",
        "| | |", "|---|---|",
        f"| Splitter | {setup} |",
        f"| Chunks | {len(payloads)} |",
        f"| Tokens min / median / max | {tokens[0]} / {int(statistics.median(tokens))} / {tokens[-1]} |",
        f"| Total tokens | {sum(tokens):,} |",
        f"| Chunks spanning two or more pages | {spanning} |",
        f"| Chunks with a section path | {with_section} |",
        f"| Chunks containing a table | {with_table} |",
        "", "Document metadata: see `document_metadata.json`.",
    ]
    (out / "summary.md").write_text("\n".join(summary) + "\n")
    print(f"{path.name}: {len(payloads)} chunks, tokens {tokens[0]}/{int(statistics.median(tokens))}"
          f"/{tokens[-1]} (min/median/max) -> {out}")


def main() -> None:
    settings = get_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("documents", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "output")
    ap.add_argument("--chunk-size", type=int, default=settings.chunk_size, help="tokens")
    ap.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap, help="tokens")
    ap.add_argument("--min-tokens", type=int, default=settings.chunk_min_tokens,
                    help="sections smaller than this merge into the next one")
    args = ap.parse_args()

    splitter = MarkdownSectionSplitter(args.chunk_size, args.chunk_overlap, args.min_tokens)
    for path in args.documents:
        preview(path.resolve(), args.out, splitter, args.chunk_size, args.chunk_overlap, args.min_tokens)


if __name__ == "__main__":
    main()
