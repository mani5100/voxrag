"""Per-user documents: who can search, list and delete what.

The owner filters run inside Qdrant, so most of these tests use a real Qdrant (QDRANT_URL,
default localhost:6333) with a throwaway collection and fake embeddings: no OpenAI calls. They are
skipped when Qdrant isn't reachable.
"""

import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langgraph.checkpoint.memory import InMemorySaver
from qdrant_client import models

from app.api.routes import router
from app.chunking.splitter import MarkdownSectionSplitter
from app.config import Settings
from app.core.generator import answer_chain, condense_chain
from app.core.ingest_worker import IngestionWorker
from app.core.jobs import InMemoryJobQueue
from app.core.users import User
from app.core.vectorstore import OWNER, SHARED, HybridQdrantStore, visible_to
from app.graphs.ingestion import build_ingestion_graph
from app.graphs.query import build_query_graph, thread_config
from tests.helpers import sign_in
from tests.test_conversation import Recorder, StubReranker, StubRetriever

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
DIM = 16
ANA = User(id="11111111-1111-4111-8111-111111111111", email="ana@example.com", role="user",
           created_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
BEN = User(id="22222222-2222-4222-8222-222222222222", email="ben@example.com", role="user",
           created_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
ADMIN = User(id="33333333-3333-4333-8333-333333333333", email="admin@example.com", role="admin",
             created_at=datetime(2026, 1, 1, tzinfo=timezone.utc))


def _qdrant_up() -> bool:
    try:
        return httpx.get(QDRANT_URL, timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


needs_qdrant = pytest.mark.skipif(not _qdrant_up(), reason=f"Qdrant not reachable at {QDRANT_URL}")


# -- Offline: the query graph always searches with the asking user's filter -----------------------

def make_graph(retriever):
    return build_query_graph(retriever, StubReranker(), Recorder(["An answer [1]."], answer_chain).chain,
                             Recorder([], condense_chain).chain, "hybrid", InMemorySaver())


async def test_search_is_filtered_to_the_users_and_shared_documents():
    retriever = StubRetriever(queries=[], filters=[])
    await make_graph(retriever).ainvoke({"question": "q", "timings": {}}, thread_config(ANA.id, "t"),
                                        durability="exit")
    assert retriever.filters == [visible_to(ANA.id)]
    assert retriever.filters[0].must[0].match.any == [ANA.id, SHARED]


async def test_search_without_a_user_is_refused():
    retriever = StubRetriever(queries=[], filters=[])
    with pytest.raises(RuntimeError, match="No user"):
        await make_graph(retriever).ainvoke({"question": "q", "timings": {}},
                                            {"configurable": {"thread_id": "t"}}, durability="exit")
    assert retriever.queries == []


# -- Against Qdrant ------------------------------------------------------------------------------

@pytest.fixture
async def store():
    collection = f"test_ownership_{uuid.uuid4().hex[:8]}"
    s = HybridQdrantStore(DeterministicFakeEmbedding(size=DIM), QDRANT_URL, None, collection, DIM, "fake")
    await s.ensure_collection()
    yield s
    await s.client.delete_collection(collection)
    await s.close()


@pytest.fixture
def ingest(store):
    graph = build_ingestion_graph(store, MarkdownSectionSplitter(400, 40, 1), "fake")

    async def run(owner: str, filename: str, text: str) -> dict:
        return await graph.ainvoke({"filename": filename, "data": text.encode(), "owner": owner})

    return run


def sources(docs) -> set[str]:
    return {d.metadata["source"] for d in docs}


@needs_qdrant
@pytest.mark.parametrize("mode", ["hybrid", "dense", "sparse"])
async def test_each_user_searches_only_their_own_and_shared(store, ingest, mode):
    await ingest(ANA.id, "ana.md", "# Leave\nAna's notes about annual leave and holidays.")
    await ingest(BEN.id, "ben.md", "# Leave\nBen's notes about annual leave and holidays.")
    await ingest(SHARED, "handbook.md", "# Leave\nThe handbook's annual leave and holidays policy.")
    for user, expected in [(ANA, {"ana.md", "handbook.md"}), (BEN, {"ben.md", "handbook.md"})]:
        found = await store.asimilarity_search("annual leave holidays", k=10, mode=mode, filter=visible_to(user.id))
        assert sources(found) == expected


@needs_qdrant
async def test_listing_and_lookups_are_scoped(store, ingest):
    await ingest(ANA.id, "ana.md", "# A\nAna's document.")
    await ingest(BEN.id, "ben.md", "# B\nBen's document.")
    await ingest(SHARED, "handbook.md", "# H\nShared handbook.")
    assert {d["source"] for d in await store.list_documents([ANA.id, SHARED])} == {"ana.md", "handbook.md"}
    assert {d["source"] for d in await store.list_documents([BEN.id])} == {"ben.md"}
    assert await store.find_document("source", "ben.md", [ANA.id, SHARED]) == []


@needs_qdrant
async def test_duplicates_and_new_versions_are_per_owner(store, ingest):
    text = "# Policy\nThe same file, uploaded by two people."
    first = await ingest(ANA.id, "policy.md", text)
    assert first["status"] == "created"
    # The same content from someone else is their own copy: nothing reveals Ana has it.
    assert (await ingest(BEN.id, "policy.md", text))["status"] == "created"
    assert (await ingest(ANA.id, "policy.md", text))["status"] == "skipped"
    # A new version replaces only the uploader's own old version.
    newer = await ingest(BEN.id, "policy.md", text + " Updated.")
    assert newer["status"] == "replaced"
    assert len(await store.find_document("source", "policy.md", [ANA.id])) == 1
    assert len(await store.find_document("source", "policy.md", [BEN.id])) == 1


@needs_qdrant
async def test_delete_needs_the_right_owner(store, ingest):
    doc = await ingest(ANA.id, "ana.md", "# A\nAna's document.")
    assert await store.delete_document(doc["document_id"], BEN.id) == 0
    assert await store.delete_document(doc["document_id"], ANA.id) > 0
    assert await store.list_documents([ANA.id]) == []


@needs_qdrant
async def test_passages_stored_before_owners_existed_become_shared(store):
    await store.client.upsert(store._collection, points=[models.PointStruct(
        id=str(uuid.uuid4()), vector={"dense": [0.1] * DIM},
        payload={"content": "old", "document_id": "old-doc", "chunk_index": 0, "source": "old.md"})], wait=True)
    await store.ensure_collection()
    assert [d[OWNER] for d in await store.list_documents([SHARED])] == [SHARED]


async def test_chunks_without_an_owner_are_refused():
    s = HybridQdrantStore(DeterministicFakeEmbedding(size=DIM), QDRANT_URL, None, "unused", DIM, "fake")
    from langchain_core.documents import Document
    with pytest.raises(ValueError, match="owner"):
        await s.aadd_documents([Document("text", metadata={"document_id": "d", "chunk_index": 0})])
    await s.close()


# -- The document endpoints ----------------------------------------------------------------------

def make_api_app(store, **settings) -> FastAPI:
    """The document endpoints with the background worker running, as in the service."""
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        worker = IngestionWorker(app.state.jobs, app.state.ingestion_graph, workers=2, poll_seconds=0.05)
        await worker.start()
        app.state.ingest_worker = worker
        yield
        await worker.stop()

    app = FastAPI(lifespan=lifespan)
    app.include_router(router)
    app.state.settings = Settings(openai_api_key="test", **settings)
    app.state.store = store
    app.state.jobs = InMemoryJobQueue()
    app.state.ingestion_graph = build_ingestion_graph(store, MarkdownSectionSplitter(400, 40, 1), "fake")
    return app


@pytest.fixture
def api(store):
    app = make_api_app(store)
    with TestClient(app) as client:
        def as_user(user: User) -> TestClient:
            sign_in(app, user)
            return client
        yield as_user


def upload(client, name, text, scope=None):
    data = {"scope": scope} if scope else {}
    return client.post("/upload_document", files={"file": (name, text.encode(), "text/markdown")}, data=data)


def wait_for(client, job_id: str, timeout: float = 20) -> dict:
    """The job once it has finished (ready or failed)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/documents/jobs/{job_id}").json()
        if job["status"] in ("ready", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} still {job['status']}")


def indexed(client, name, text, scope=None) -> dict:
    """Upload one file and wait until it's indexed; the finished job."""
    response = upload(client, name, text, scope)
    assert response.status_code == 202, response.text
    job = wait_for(client, response.json()["jobs"][0]["job_id"])
    assert job["status"] == "ready", job
    return job


@needs_qdrant
def test_api_upload_scopes(api):
    assert indexed(api(ANA), "ana.md", "# A\nAna's.")["shared"] is False
    refused = upload(api(ANA), "x.md", "# X\nShared?", scope="shared")
    assert refused.status_code == 403 and "admin" in refused.json()["detail"]
    assert indexed(api(ADMIN), "handbook.md", "# H\nFor everyone.", scope="shared")["shared"] is True


@needs_qdrant
def test_api_list_and_delete(api):
    ana_doc = indexed(api(ANA), "ana.md", "# A\nAna's.")["result"]["document_id"]
    shared_doc = indexed(api(ADMIN), "handbook.md", "# H\nFor everyone.", scope="shared")["result"]["document_id"]

    listed = api(ANA).get("/documents").json()["documents"]
    assert {(d["source"], d["shared"]) for d in listed} == {("ana.md", False), ("handbook.md", True)}
    assert all(OWNER not in d for d in listed)
    assert [d["source"] for d in api(ANA).get("/documents?scope=mine").json()["documents"]] == ["ana.md"]
    assert [d["source"] for d in api(BEN).get("/documents").json()["documents"]] == ["handbook.md"]

    # Someone else's document is "not found"; a shared one needs an admin.
    assert api(BEN).delete(f"/documents/{ana_doc}").status_code == 404
    assert api(ANA).delete(f"/documents/{shared_doc}").status_code == 403
    assert api(ANA).delete(f"/documents/{ana_doc}").status_code == 200
    assert api(ADMIN).delete(f"/documents/{shared_doc}").status_code == 200
    assert api(BEN).get("/documents").json()["documents"] == []


@needs_qdrant
def test_document_quota(store):
    app = make_api_app(store, max_documents_per_user=2)
    with TestClient(app) as client:
        sign_in(app, ANA)
        indexed(client, "one.md", "# One\nFirst.")
        # Queued uploads count too: two more in one request, only one fits.
        body = client.post("/upload_document", files=[
            ("file", ("two.md", b"# Two\nSecond.", "text/markdown")),
            ("file", ("three.md", b"# Three\nThird.", "text/markdown")),
        ]).json()
        assert [j["filename"] for j in body["jobs"]] == ["two.md"]
        assert body["rejected"][0]["filename"] == "three.md"
        assert "limit of 2 documents" in body["rejected"][0]["error"]
        wait_for(client, body["jobs"][0]["job_id"])
        # A new version of a file you have replaces it, so it still fits.
        assert indexed(client, "one.md", "# One\nFirst, revised.")["result"]["status"] == "replaced"
        # Shared documents don't count against anyone.
        sign_in(app, ADMIN)
        for i in range(3):
            indexed(client, f"shared-{i}.md", f"# S{i}\nShared {i}.", scope="shared")
        # Deleting makes room again.
        sign_in(app, ANA)
        two = next(d for d in client.get("/documents?scope=mine").json()["documents"] if d["source"] == "two.md")
        client.delete(f"/documents/{two['document_id']}")
        assert indexed(client, "three.md", "# Three\nThird.")["status"] == "ready"
