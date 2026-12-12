"""Limits and upload safety: rate limits, file checks, upload size, indexing time limit."""

import asyncio
import io
import zipfile

import pymupdf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import auth
from app.api.limits import make_limiters
from app.api.routes import public, router
from app.config import Settings
from app.core.auth import TokenIssuer
from app.core.file_checks import UploadRejected, check_upload
from app.core.ingest_worker import IngestionWorker
from app.core.jobs import InMemoryJobQueue
from app.core.rate_limit import RateLimiter
from app.core.users import InMemoryUserStore
from tests.helpers import sign_in
from tests.test_ingestion_jobs import FakeGraph

MB = 1024 * 1024


# -- Rate limiter ----------------------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_rate_limiter_allows_the_limit_then_says_how_long_to_wait():
    clock = Clock()
    limiter = RateLimiter(3, 60, clock)
    assert [limiter.hit("ana") for _ in range(3)] == [None, None, None]
    clock.now += 10
    assert limiter.hit("ana") == pytest.approx(50)  # the first action leaves the window in 50 s
    assert limiter.hit("ben") is None  # each key counts on its own
    clock.now += 50
    assert limiter.hit("ana") is None  # the window slid


def test_rate_limiter_wait_only_checks():
    clock = Clock()
    limiter = RateLimiter(2, 60, clock)
    assert limiter.wait("ana") is None
    limiter.hit("ana"), limiter.hit("ana")
    assert limiter.wait("ana") == pytest.approx(60)
    clock.now += 61
    assert limiter.wait("ana") is None


def test_rate_limiter_costs_and_off():
    clock = Clock()
    limiter = RateLimiter(5, 60, clock)
    assert limiter.hit("ana", cost=4) is None
    assert limiter.hit("ana", cost=2) is not None  # 6 > 5, and nothing was recorded
    assert limiter.hit("ana", cost=1) is None
    assert limiter.hit("ana", cost=10) == 60
    assert all(RateLimiter(0, 60).hit("x") is None for _ in range(100))


# -- File checks -----------------------------------------------------------------------------------

def make_pdf(pages: int = 1, password: str | None = None) -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"Page {i + 1}")
    if password:
        data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw=password, user_pw=password)
    else:
        data = doc.tobytes()
    doc.close()
    return data


def make_docx(extra: dict[str, bytes] | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", "<w:document/>")
        for name, data in (extra or {}).items():
            archive.writestr(name, data)
    return buffer.getvalue()


def rejected(filename: str, data: bytes, max_pages: int = 100, max_unzipped: int = 10 * MB) -> str:
    with pytest.raises(UploadRejected) as e:
        check_upload(filename, data, max_pages, max_unzipped)
    return str(e.value)


def test_real_files_pass():
    check_upload("a.pdf", make_pdf(3), 100, 10 * MB)
    check_upload("a.docx", make_docx(), 100, 10 * MB)
    check_upload("a.md", "# Café\nText.".encode(), 100, 10 * MB)


def test_content_must_match_the_extension():
    assert "isn't a PDF" in rejected("a.pdf", b"just some text")
    assert "isn't a Word" in rejected("a.docx", make_pdf())
    assert "isn't a Word" in rejected("a.docx", _zip({"other.xml": b"<x/>"}))
    assert "binary" in rejected("a.txt", b"\x89PNG\r\n\x1a\n\x00\x00\x00")


def test_damaged_protected_and_long_pdfs():
    assert "damaged" in rejected("a.pdf", b"%PDF-1.7\n" + b"garbage" * 50)
    assert "password" in rejected("a.pdf", make_pdf(password="secret"))
    assert "5 pages; the limit is 4" in rejected("a.pdf", make_pdf(5), max_pages=4)


def test_docx_that_unpacks_too_large():
    bomb = make_docx({"word/media/huge.bin": b"\0" * (3 * MB)})  # compresses to a few KB
    assert len(bomb) < 100_000
    assert "unpacks to more than 2 MB" in rejected("a.docx", bomb, max_unzipped=2 * MB)


def _zip(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


# -- Indexing time limit ---------------------------------------------------------------------------

async def test_indexing_that_takes_too_long_fails_with_a_reason():
    queue = InMemoryJobQueue()
    job = await queue.enqueue("ana", "ana", "slow.md", b"x")
    worker = IngestionWorker(queue, FakeGraph(delay=5), workers=1, poll_seconds=0.05, timeout_seconds=0.1)
    await worker.start()
    try:
        for _ in range(100):
            if (await queue.get(job.id, "ana")).status == "failed":
                break
            await asyncio.sleep(0.02)
    finally:
        await worker.stop()
    failed = await queue.get(job.id, "ana")
    assert failed.status == "failed" and "took longer than" in failed.error


# -- The endpoints ---------------------------------------------------------------------------------

def make_app(**settings) -> FastAPI:
    app = FastAPI()
    app.include_router(public)
    app.include_router(auth.router)
    app.include_router(router)
    app.state.settings = Settings(openai_api_key="test", max_documents_per_user=0, **settings)
    app.state.limits = make_limiters(app.state.settings)
    app.state.users = InMemoryUserStore()
    app.state.tokens = TokenIssuer("s" * 40, 60)
    app.state.jobs = InMemoryJobQueue()
    app.state.ingest_worker = IngestionWorker(app.state.jobs, FakeGraph())  # not started: jobs stay queued
    return app


def test_upload_size_and_file_checks_reject_at_once():
    app = make_app(upload_max_mb=0.01)  # ~10 KB
    sign_in(app)
    with TestClient(app) as client:
        body = client.post("/upload_document", files=[
            ("file", ("big.txt", b"a" * 20_000, "text/plain")),
            ("file", ("fake.pdf", b"not a pdf", "application/pdf")),
            ("file", ("ok.pdf", make_pdf(), "application/pdf")),
        ]).json()
    assert [j["filename"] for j in body["jobs"]] == ["ok.pdf"]
    assert {r["filename"]: r["error"] for r in body["rejected"]} == {
        "big.txt": "The file is larger than 0.01 MB",
        "fake.pdf": "This isn't a PDF file (its content doesn't match the .pdf extension)",
    }


def test_upload_rate_limit_counts_files():
    app = make_app(rate_uploads_per_hour=3)
    sign_in(app)
    with TestClient(app) as client:
        files = [("file", (f"{i}.md", b"# x\ny", "text/markdown")) for i in range(2)]
        assert client.post("/upload_document", files=files).status_code == 202
        refused = client.post("/upload_document", files=files)  # 4 > 3
    assert refused.status_code == 429 and int(refused.headers["retry-after"]) > 0
    assert "uploaded more files than allowed" in refused.json()["detail"]


def test_question_rate_limit():
    app = make_app(rate_questions_per_minute=2)
    sign_in(app)

    class Graph:  # answers nothing: the limit is checked before the graph runs
        async def ainvoke(self, *args, **kwargs):
            raise RuntimeError("should not run")

    app.state.query_graph = Graph()
    with TestClient(app, raise_server_exceptions=False) as client:
        codes = [client.post("/query", json={"query": "q"}).status_code for _ in range(3)]
        speak = client.post("/speak", json={"text": "hello"})
    assert codes[:2] == [500, 500] and codes[2] == 429  # the third is refused before running
    assert speak.status_code == 429 and "Try again in" in speak.json()["detail"]


def test_failed_login_attempts_are_limited_per_account():
    app = make_app(rate_logins_per_15_minutes=3)
    with TestClient(app) as client:
        client.post("/auth/register", json={"email": "ana@example.com", "password": "correct horse"})
        right = {"email": "ana@example.com", "password": "correct horse"}
        assert all(client.post("/auth/login", json=right).status_code == 200 for _ in range(5))  # not counted
        wrong = {"email": "ana@example.com", "password": "wrong guess"}
        assert [client.post("/auth/login", json=wrong).status_code for _ in range(3)] == [401, 401, 401]
        blocked = client.post("/auth/login", json={"email": "ANA@example.com", "password": "correct horse"})
        assert blocked.status_code == 429 and "sign-in attempts" in blocked.json()["detail"]
        other = client.post("/auth/login", json={"email": "ben@example.com", "password": "anything"})
        assert other.status_code == 401  # other accounts are unaffected


def test_registrations_are_limited_per_address():
    app = make_app(rate_registrations_per_hour=2)
    with TestClient(app) as client:
        codes = [client.post("/auth/register", json={"email": f"u{i}@example.com", "password": "password1"})
                 .status_code for i in range(3)]
    assert codes == [201, 201, 429]


def test_forwarded_address_only_when_trusted():
    from starlette.requests import Request

    from app.api.limits import client_address

    def request(trust: bool) -> Request:
        app = FastAPI()
        app.state.settings = Settings(openai_api_key="test", trust_forwarded_for=trust)
        return Request({"type": "http", "app": app, "client": ("10.0.0.2", 1234),
                        "headers": [(b"x-forwarded-for", b"203.0.113.7, 10.0.0.2")]})

    assert client_address(request(False)) == "10.0.0.2"
    assert client_address(request(True)) == "203.0.113.7"
