"""Checks an uploaded file before it's queued, so a bad file is refused at once with a clear
reason instead of failing later (or tying up a worker).

- The content must match the extension: a .pdf really is a PDF (and opens, without a password),
  a .docx really is a Word document, a .txt / .md is text and not a binary file.
- A PDF may have at most `max_pages` pages.
- A .docx is a zip archive: what it unpacks to is limited (`max_unzipped_bytes`), so a small
  file can't expand into gigabytes while it's read ("zip bomb").

The size of the upload itself is limited where it's read (routes.py).
"""

import io
import zipfile
from pathlib import Path

import pymupdf


class UploadRejected(ValueError):
    """The file can't be indexed; the message says why, for the person uploading it."""


def check_upload(filename: str, data: bytes, max_pages: int, max_unzipped_bytes: int) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        _check_pdf(data, max_pages)
    elif suffix == ".docx":
        _check_docx(data, max_unzipped_bytes)
    elif suffix in (".txt", ".md"):
        _check_text(data)


def _check_pdf(data: bytes, max_pages: int) -> None:
    if b"%PDF-" not in data[:1024]:
        raise UploadRejected("This isn't a PDF file (its content doesn't match the .pdf extension)")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise UploadRejected("This PDF is password-protected. Remove the password and upload it again")
            pages = doc.page_count
    except UploadRejected:
        raise
    except Exception:
        raise UploadRejected("This PDF is damaged and can't be opened") from None
    if pages == 0:
        raise UploadRejected("This PDF has no pages")
    if pages > max_pages:
        raise UploadRejected(f"This PDF has {pages} pages; the limit is {max_pages}. Split it into smaller files")


def _check_docx(data: bytes, max_unzipped_bytes: int) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            names = {entry.filename for entry in entries}
            unpacked = sum(entry.file_size for entry in entries)
    except zipfile.BadZipFile:
        raise UploadRejected("This isn't a Word (.docx) file (an older .doc? Save it as .docx)") from None
    if "word/document.xml" not in names:
        raise UploadRejected("This isn't a Word (.docx) file")
    if unpacked > max_unzipped_bytes:
        raise UploadRejected(f"This document unpacks to more than {max_unzipped_bytes // (1024 * 1024)} MB "
                             "and can't be read")


def _check_text(data: bytes) -> None:
    if b"\x00" in data[:8192]:
        raise UploadRejected("This looks like a binary file, not text")
