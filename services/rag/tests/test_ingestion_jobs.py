"""Background indexing: the job queue (in memory and in Postgres), the worker and the endpoints.

The Postgres cases use a throwaway table in CHECKPOINT_DB_URL's database (dropped afterwards) and
are skipped when Postgres isn't reachable.
"""

import asyncio
import os
import time
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.api.routes import router
from app.config import Settings
from app.core.ingest_worker import IngestionWorker
from app.core.jobs import INTERRUPTED, InMemoryJobQueue, PostgresJobQueue
from tests.helpers import TEST_USER, sign_in

ANA, BEN = "ana-id", "ben-id"
DB_URL = os.environ.get("CHECKPOINT_DB_URL", "postgresql://voxrag:voxrag@localhost:5432/voxrag")


async def _postgres_up() -> bool:
    try:
        async with AsyncConnectionPool(DB_URL, open=False, timeout=2) as pool:
            await pool.open(wait=True, timeout=2)
        return True
    except Exception:
        return False


@pytest.fixture(params=["memory", "postgres"])
async def queue(request):
    if request.param == "memory":
        yield InMemoryJobQueue()
        return
    if DB_URL == "memory" or not await _postgres_up():
        pytest.skip("Postgres not reachable")
    table = f"test_jobs_{uuid.uuid4().hex[:8]}"
    kwargs = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    async with AsyncConnectionPool(DB_URL, open=False, kwargs=kwargs, max_size=8) as pool:
        q = PostgresJobQueue(pool, table)
        await q.setup()
        try:
            yield q
        finally:
            async with pool.connection() as conn:
                await conn.execute(f"DROP TABLE {table}")


# -- The queue -----------------------------------------------------------------------------------

async def test_jobs_are_claimed_oldest_first_and_once(queue):
    first = await queue.enqueue(ANA, ANA, "a.md", b"one")
    await asyncio.sleep(0.01)
    await queue.enqueue(ANA, ANA, "b.md", b"two")
    assert first.status == "queued" and first.size_bytes == 3 and first.data is None

    claimed = await queue.claim()
    assert (claimed.id, claimed.status, claimed.attempts, claimed.data) == (first.id, "processing", 1, b"one")
    assert (await queue.claim()).filename == "b.md"
    assert await queue.claim() is None


async def test_finished_jobs_keep_their_outcome_and_drop_the_file(queue):
    ok = await queue.enqueue(ANA, ANA, "ok.md", b"text")
    bad = await queue.enqueue(ANA, ANA, "bad.pdf", b"junk")
    await queue.claim(), await queue.claim()
    await queue.complete(ok.id, {"status": "created", "chunks": 2})
    await queue.fail(bad.id, "No text could be extracted")

    done = await queue.get(ok.id, ANA)
    assert done.status == "ready" and done.result == {"status": "created", "chunks": 2} and done.data is None
    failed = await queue.get(bad.id, ANA)
    assert failed.status == "failed" and failed.error == "No text could be extracted"


async def test_each_user_sees_only_their_own_uploads(queue):
    mine = await queue.enqueue(ANA, ANA, "a.md", b"1")
    shared = await queue.enqueue("shared", ANA, "h.md", b"2")  # an admin's shared upload is theirs to follow
    await queue.enqueue(BEN, BEN, "b.md", b"3")
    assert [j.id for j in await queue.list(ANA)] == [shared.id, mine.id]
    assert await queue.get(mine.id, BEN) is None
    assert await queue.get("not-a-uuid", ANA) is None
    assert [j.filename for j in await queue.list(BEN)] == ["b.md"]


async def test_unfinished_jobs_are_requeued_until_they_fail(queue):
    job = await queue.enqueue(ANA, ANA, "a.md", b"1")
    for attempt in (1, 2):
        assert (await queue.claim()).attempts == attempt
        assert await queue.recover(max_attempts=3) == (1, 0)  # the service stopped mid-way
    await queue.claim()
    assert await queue.recover(max_attempts=3) == (0, 1)
    failed = await queue.get(job.id, ANA)
    assert failed.status == "failed" and failed.error == INTERRUPTED
    assert await queue.claim() is None


async def test_delete_for_user(queue):
    await queue.enqueue(ANA, ANA, "a.md", b"1")
    await queue.enqueue("shared", ANA, "h.md", b"2")
    await queue.enqueue(BEN, BEN, "b.md", b"3")
    assert await queue.delete_for_user(ANA) == 2
    assert await queue.list(ANA) == [] and len(await queue.list(BEN)) == 1


async def test_concurrent_claims_never_share_a_job(queue):
    for i in range(20):
        await queue.enqueue(ANA, ANA, f"{i}.md", b"x")

    async def take():
        taken = []
        while (job := await queue.claim()) is not None:
            taken.append(job.id)
        return taken

    batches = await asyncio.gather(*(take() for _ in range(5)))
    ids = [job_id for batch in batches for job_id in batch]
    assert len(ids) == 20 and len(set(ids)) == 20


# -- The worker ----------------------------------------------------------------------------------

class FakeGraph:
    """Stands in for the ingestion graph: "bad" files fail, the rest are 'created'."""

    def __init__(self, delay: float = 0):
        self.seen = []
        self.delay = delay

    async def ainvoke(self, state):
        self.seen.append((state["filename"], state["owner"], state["data"]))
        await asyncio.sleep(self.delay)
        if state["filename"].startswith("bad"):
            raise ValueError("No text could be extracted (the file may be scanned images)")
        return {"status": "created", "document_id": "doc-" + state["filename"], "filename": state["filename"],
                "chunks": [1, 2], "replaced": [], "owner": state["owner"], "metadata": {}}


async def test_worker_indexes_queued_jobs_and_records_failures():
    queue, graph = InMemoryJobQueue(), FakeGraph()
    worker = IngestionWorker(queue, graph, workers=2, poll_seconds=0.05)
    good = await queue.enqueue(ANA, ANA, "good.md", b"text")
    bad = await queue.enqueue(ANA, ANA, "bad.pdf", b"junk")
    await worker.start()
    try:
        for _ in range(100):
            jobs = {j.id: j for j in await queue.list(ANA)}
            if all(j.status in ("ready", "failed") for j in jobs.values()):
                break
            await asyncio.sleep(0.02)
    finally:
        await worker.stop()
    assert jobs[good.id].status == "ready" and jobs[good.id].result["chunks"] == 2
    assert jobs[bad.id].status == "failed" and "No text" in jobs[bad.id].error
    assert sorted(graph.seen) == [("bad.pdf", ANA, b"junk"), ("good.md", ANA, b"text")]


async def test_notify_wakes_the_worker_before_the_next_poll():
    queue, graph = InMemoryJobQueue(), FakeGraph()
    worker = IngestionWorker(queue, graph, workers=1, poll_seconds=60)
    await worker.start()
    try:
        await asyncio.sleep(0.05)  # the worker is now waiting
        job = await queue.enqueue(ANA, ANA, "a.md", b"x")
        worker.notify()
        for _ in range(100):
            if (await queue.get(job.id, ANA)).status == "ready":
                break
            await asyncio.sleep(0.01)
        assert (await queue.get(job.id, ANA)).status == "ready"
    finally:
        await worker.stop()


async def test_a_job_interrupted_by_shutdown_runs_again_after_restart():
    queue = InMemoryJobQueue()
    job = await queue.enqueue(ANA, ANA, "slow.md", b"x")
    worker = IngestionWorker(queue, FakeGraph(delay=10), workers=1, poll_seconds=0.05)
    await worker.start()
    await asyncio.sleep(0.1)
    assert (await queue.get(job.id, ANA)).status == "processing"
    await worker.stop()  # the service stops mid-way

    restarted = IngestionWorker(queue, FakeGraph(), workers=1, poll_seconds=0.05)
    await restarted.start()
    try:
        for _ in range(100):
            if (await queue.get(job.id, ANA)).status == "ready":
                break
            await asyncio.sleep(0.01)
        finished = await queue.get(job.id, ANA)
        assert finished.status == "ready" and finished.attempts == 2
    finally:
        await restarted.stop()


# -- The endpoints -------------------------------------------------------------------------------

@pytest.fixture
def client():
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(app):
        worker = IngestionWorker(app.state.jobs, FakeGraph(), workers=1, poll_seconds=0.05)
        await worker.start()
        app.state.ingest_worker = worker
        yield
        await worker.stop()

    app = FastAPI(lifespan=lifespan)
    app.include_router(router)
    app.state.settings = Settings(openai_api_key="test", max_documents_per_user=0)  # quota: tested with Qdrant
    app.state.jobs = InMemoryJobQueue()
    sign_in(app)
    with TestClient(app) as c:
        yield c


def test_upload_returns_jobs_at_once_and_rejects_what_cant_be_indexed(client):
    response = client.post("/upload_document", files=[
        ("file", ("notes.md", b"# Notes\nSomething.", "text/markdown")),
        ("file", ("photo.png", b"\x89PNG", "image/png")),
        ("file", ("empty.txt", b"", "text/plain")),
    ])
    assert response.status_code == 202
    body = response.json()
    [job] = body["jobs"]
    assert job["filename"] == "notes.md" and job["status"] in ("queued", "processing", "ready")
    assert job["shared"] is False and job["size_bytes"] == 18
    assert [(r["filename"], r["error"].split(":")[0]) for r in body["rejected"]] == [
        ("photo.png", "Unsupported file type"), ("empty.txt", "The file is empty")]

    deadline = time.monotonic() + 5
    while (status := client.get(f"/documents/jobs/{job['job_id']}").json())["status"] != "ready":
        assert time.monotonic() < deadline, status
        time.sleep(0.02)
    assert status["result"]["status"] == "created"
    assert [j["job_id"] for j in client.get("/documents/jobs").json()["jobs"]] == [job["job_id"]]


def test_someone_elses_job_is_not_found(client):
    other = client.app.state.jobs
    job = asyncio.run(other.enqueue(BEN, BEN, "b.md", b"x"))
    assert client.get(f"/documents/jobs/{job.id}").status_code == 404
    assert client.get("/documents/jobs/not-a-job").status_code == 404
    assert client.get("/documents/jobs").json()["jobs"] == []
    assert TEST_USER.id != BEN
