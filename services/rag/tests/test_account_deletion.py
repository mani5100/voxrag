"""Deleting an account removes everything it owns, and nothing else; logs hold no one's words.

Uses Qdrant (throwaway collection, fake embeddings) and, for the Postgres checkpointer case, the
CHECKPOINT_DB_URL database (only this test's own users' rows are touched). Skipped when they
aren't reachable.
"""

import asyncio
import logging
import time
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.api import auth
from app.api.routes import router
from app.chunking.splitter import MarkdownSectionSplitter
from app.config import Settings
from app.core.accounts import delete_conversations
from app.core.auth import TokenIssuer
from app.core.conversations import ConversationIndex
from app.core.generator import answer_chain, condense_chain
from app.core.ingest_worker import IngestionWorker
from app.core.jobs import InMemoryJobQueue
from app.core.users import InMemoryUserStore
from app.core.vectorstore import SHARED
from app.graphs.ingestion import build_ingestion_graph
from app.graphs.query import build_query_graph, thread_config
from tests.test_conversation import Recorder, StubReranker, StubRetriever
from tests.test_document_ownership import needs_qdrant, store  # noqa: F401 (fixture)
from tests.test_ingestion_jobs import DB_URL, _postgres_up

PASSWORD = "a long test password"


@pytest.fixture
def app(store):  # noqa: F811
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        worker = IngestionWorker(app.state.jobs, app.state.ingestion_graph, workers=1, poll_seconds=0.05,
                                 store=app.state.store)
        await worker.start()
        app.state.ingest_worker = worker
        yield
        await worker.stop()

    app = FastAPI(lifespan=lifespan)
    app.include_router(auth.router)
    app.include_router(router)
    app.state.settings = Settings(openai_api_key="test")
    app.state.users = InMemoryUserStore()
    app.state.tokens = TokenIssuer("s" * 40, 60)
    app.state.store = store
    app.state.jobs = InMemoryJobQueue()
    app.state.ingestion_graph = build_ingestion_graph(store, MarkdownSectionSplitter(400, 40, 1), "fake")
    app.state.checkpointer = InMemorySaver()
    app.state.conversations = ConversationIndex(InMemoryStore())
    app.state.llm_model = "stub"
    app.state.query_graph = build_query_graph(
        StubRetriever(queries=[], filters=[]), StubReranker(),
        Recorder([f"Answer {i} [1]." for i in range(10)], answer_chain).chain,
        Recorder(["Rewritten?"] * 10, condense_chain).chain, "hybrid", app.state.checkpointer, 1500, None,
        app.state.conversations)
    return app


def signed_up(client, email: str, admin: bool = False) -> dict:
    session = client.post("/auth/register", json={"email": email, "password": PASSWORD}).json()
    if admin:
        asyncio.run(client.app.state.users.set_role(session["user"]["id"], "admin"))
    return {"Authorization": f"Bearer {session['access_token']}", "id": session["user"]["id"]}


def upload(client, who, name, text, scope="mine") -> None:
    job = client.post("/upload_document", headers=_h(who), data={"scope": scope},
                      files={"file": (name, text.encode(), "text/markdown")}).json()["jobs"][0]
    deadline = time.monotonic() + 20
    while client.get(f"/documents/jobs/{job['job_id']}", headers=_h(who)).json()["status"] != "ready":
        assert time.monotonic() < deadline
        time.sleep(0.05)


def _h(who: dict) -> dict:
    return {"Authorization": who["Authorization"]}


@needs_qdrant
def test_deleting_an_account_removes_everything_it_owns_and_nothing_else(app):
    with TestClient(app) as client:
        ana, ben = signed_up(client, "ana@example.com"), signed_up(client, "ben@example.com")
        admin = signed_up(client, "admin@example.com", admin=True)
        upload(client, ana, "ana-1.md", "# A\nAna's first.")
        upload(client, ana, "ana-2.md", "# B\nAna's second.")
        upload(client, ben, "ben.md", "# C\nBen's.")
        upload(client, admin, "handbook.md", "# H\nFor everyone.", scope="shared")
        for thread in ("one", "two"):
            client.post("/query", headers=_h(ana), json={"query": "a question", "thread_id": thread})
        client.post("/query", headers=_h(ben), json={"query": "his question", "thread_id": "one"})

        wrong = client.request("DELETE", "/auth/me", headers=_h(ana), json={"password": "not it"})
        assert wrong.status_code == 403 and client.get("/auth/me", headers=_h(ana)).status_code == 200

        done = client.request("DELETE", "/auth/me", headers=_h(ana), json={"password": PASSWORD})
        assert done.status_code == 200
        assert done.json()["deleted"] == {"documents": 2, "passages": 2, "conversations": 2, "uploads": 2}

        # Ana is gone: her token stops working, she can't sign in, her data is gone.
        assert client.get("/auth/me", headers=_h(ana)).status_code == 401
        assert client.post("/auth/login", json={"email": "ana@example.com", "password": PASSWORD}).status_code == 401
        store = app.state.store
        assert asyncio.run(store.count_documents(ana["id"])) == 0
        assert asyncio.run(app.state.conversations.list(ana["id"])) == []
        assert asyncio.run(app.state.jobs.list(ana["id"])) == []

        # Everyone else's is untouched, shared documents included.
        assert {d["source"] for d in client.get("/documents", headers=_h(ben)).json()["documents"]} \
            == {"ben.md", "handbook.md"}
        assert client.get("/conversations/one", headers=_h(ben)).status_code == 200
        assert len(client.get("/documents/jobs", headers=_h(admin)).json()["jobs"]) == 1


async def test_conversations_missing_from_the_list_are_deleted_too():
    saver, index = InMemorySaver(), ConversationIndex(InMemoryStore())
    graph = build_query_graph(StubRetriever(queries=[], filters=[]), StubReranker(),
                              Recorder(["A [1].", "B [1]."], answer_chain).chain, Recorder([], condense_chain).chain,
                              "hybrid", saver, 1500, None, index)
    await graph.ainvoke({"question": "q", "timings": {}}, thread_config("ana", "listed"), durability="exit")
    # Like a cancelled first question: saved, but never added to the list.
    await graph.aupdate_state(thread_config("ana", "unlisted"), {"messages": [HumanMessage("cut off")]})
    await graph.ainvoke({"question": "q", "timings": {}}, thread_config("ben", "listed"), durability="exit")
    assert len(await index.list("ana")) == 1

    assert await delete_conversations("ana", saver, index) == 2
    for thread in ("listed", "unlisted"):
        assert (await graph.aget_state(thread_config("ana", thread))).values == {}
    assert await index.list("ana") == []
    assert (await graph.aget_state(thread_config("ben", "listed"))).values["messages"]


async def test_postgres_finds_a_users_conversations():
    if DB_URL == "memory" or not await _postgres_up():
        pytest.skip("Postgres not reachable")
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    ana, ben = f"test-{uuid.uuid4()}", f"test-{uuid.uuid4()}"
    kwargs = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    async with AsyncConnectionPool(DB_URL, open=False, kwargs=kwargs) as pool:
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
        index = ConversationIndex(InMemoryStore())
        graph = build_query_graph(StubRetriever(queries=[], filters=[]), StubReranker(),
                                  Recorder(["A [1].", "B [1]."], answer_chain).chain,
                                  Recorder([], condense_chain).chain, "hybrid", saver, 1500, None, index)
        try:
            await graph.ainvoke({"question": "q", "timings": {}}, thread_config(ana, "t"), durability="exit")
            await graph.ainvoke({"question": "q", "timings": {}}, thread_config(ben, "t"), durability="exit")
            assert await delete_conversations(ana, saver, index) == 1
            assert (await graph.aget_state(thread_config(ana, "t"))).values == {}
            assert (await graph.aget_state(thread_config(ben, "t"))).values["messages"]
        finally:
            await delete_conversations(ana, saver, index)
            await delete_conversations(ben, saver, index)


@needs_qdrant
async def test_a_document_indexed_while_its_account_is_deleted_is_discarded(store):  # noqa: F811
    ingest = build_ingestion_graph(store, MarkdownSectionSplitter(400, 40, 1), "fake")
    started, release = asyncio.Event(), asyncio.Event()

    class SlowGraph:
        async def ainvoke(self, state):
            started.set()
            await release.wait()
            return await ingest.ainvoke(state)

    queue = InMemoryJobQueue()
    worker = IngestionWorker(queue, SlowGraph(), workers=1, poll_seconds=0.05, store=store)
    await queue.enqueue("ana", "ana", "late.md", b"# Late\nIndexed while the account was deleted.")
    await worker.start()
    try:
        await asyncio.wait_for(started.wait(), 5)
        await queue.delete_for_user("ana")  # account deletion runs now
        release.set()
        for _ in range(100):
            await asyncio.sleep(0.05)
            if not worker_busy(queue) and await store.count_documents("ana") == 0:
                break
        assert await store.count_documents("ana") == 0
    finally:
        await worker.stop()


def worker_busy(queue) -> bool:
    return any(j.status == "processing" for j in queue._jobs.values())


async def test_shared_documents_are_never_deleted_as_an_owner(store):  # noqa: F811
    with pytest.raises(ValueError, match="shared"):
        await store.delete_owner(SHARED)
    with pytest.raises(ValueError):
        await store.delete_owner("")


async def test_logs_hold_no_questions(caplog):
    secret = "my salary is 123456 and I am leaving"
    saver = InMemorySaver()
    graph = build_query_graph(StubRetriever(queries=[], filters=[]), StubReranker(),
                              Recorder(["A [1].", "B [1]."], answer_chain).chain,
                              Recorder([f"Rewritten: {secret}?"], condense_chain).chain, "hybrid", saver)
    with caplog.at_level(logging.DEBUG, logger="app"):
        await graph.ainvoke({"question": "first", "timings": {}}, thread_config("ana", "t"), durability="exit")
        await graph.ainvoke({"question": secret, "timings": {}}, thread_config("ana", "t"), durability="exit")
    assert "rewritten" in caplog.text.lower()  # the step is logged...
    assert "123456" not in caplog.text and "salary" not in caplog.text  # ...without the words
