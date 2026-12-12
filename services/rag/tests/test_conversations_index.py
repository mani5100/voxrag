"""The conversation index (GET /conversations), offline: stub models, in-memory store."""

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.api.routes import router
from app.config import Settings
from app.core.conversations import ConversationIndex, delete_ownerless, make_title
from app.core.generator import answer_chain, condense_chain
from app.graphs.query import build_query_graph, thread_config
from tests.helpers import TEST_USER, sign_in
from tests.test_conversation import Recorder, StubReranker, StubRetriever

USER = TEST_USER.id


def make_graph(answers, rewrites=()):
    index = ConversationIndex(InMemoryStore())
    graph = build_query_graph(StubRetriever(queries=[]), StubReranker(), Recorder(answers, answer_chain).chain,
                              Recorder(rewrites, condense_chain).chain, "hybrid", InMemorySaver(), 1500, None, index)
    return graph, index


async def ask(graph, thread_id, question):
    return await graph.ainvoke({"question": question, "timings": {}}, thread_config(USER, thread_id), durability="exit")


def test_make_title():
    assert make_title("  how many   leave days?  ") == "how many leave days?"
    long = "word " * 40
    title = make_title(long)
    assert len(title) <= 81 and title.endswith("…") and not title[:-1].endswith(" ")


async def test_first_turn_creates_entry_follow_up_counts():
    graph, index = make_graph(["Ten days [1].", "Three days [1]."], rewrites=["Leave days during probation?"])
    await ask(graph, "t1", "how many leave days do employees get")
    [entry] = await index.list(USER)
    assert entry["thread_id"] == "t1" and entry["turns"] == 1
    assert entry["title"] == "how many leave days do employees get"
    await ask(graph, "t1", "and during probation?")
    [entry] = await index.list(USER)
    assert entry["turns"] == 2 and entry["title"] == "how many leave days do employees get"  # title kept


async def test_failed_turn_is_not_recorded():
    graph, index = make_graph([])  # the fake model has no reply: generation fails
    with pytest.raises(Exception):
        await ask(graph, "t1", "a question")
    assert await index.list(USER) == []


async def test_list_newest_first_and_paging():
    graph, index = make_graph(["A [1].", "B [1].", "C [1].", "D [1]."], rewrites=["Follow-up?"])
    for thread in ("t1", "t2", "t3"):
        await ask(graph, thread, f"question {thread}")
        await asyncio.sleep(0.002)
    await ask(graph, "t1", "again")  # t1 becomes the most recent
    assert [c["thread_id"] for c in await index.list(USER)] == ["t1", "t3", "t2"]
    assert [c["thread_id"] for c in await index.list(USER, limit=1, offset=1)] == ["t3"]


@pytest.fixture
def client():
    saver, index = InMemorySaver(), ConversationIndex(InMemoryStore())
    app = FastAPI()
    app.include_router(router)
    sign_in(app)
    app.state.settings = Settings(openai_api_key="test")
    app.state.llm_model = "stub-llm"
    app.state.checkpointer = saver
    app.state.conversations = index
    app.state.query_graph = build_query_graph(
        StubRetriever(queries=[]), StubReranker(), Recorder(["One [1].", "Two [1]."], answer_chain).chain,
        Recorder([], condense_chain).chain, "hybrid", saver, 1500, None, index)
    with TestClient(app) as c:
        yield c


def test_api_list_and_delete(client):
    assert client.get("/conversations").json() == {"conversations": []}
    client.post("/query", json={"query": "first question", "thread_id": "a"})
    client.post("/query", json={"query": "second question", "thread_id": "b"})
    listed = client.get("/conversations").json()["conversations"]
    assert [c["thread_id"] for c in listed] == ["b", "a"]
    assert listed[1]["title"] == "first question" and listed[1]["turns"] == 1
    assert listed[0]["created_at"] and listed[0]["updated_at"]

    assert client.delete("/conversations/a").status_code == 200
    assert [c["thread_id"] for c in client.get("/conversations").json()["conversations"]] == ["b"]
    assert client.get("/conversations/a").status_code == 404


def test_api_paging_bounds(client):
    assert client.get("/conversations?limit=0").status_code == 422
    assert client.get("/conversations?limit=201").status_code == 422
    assert client.get("/conversations?offset=-1").status_code == 422


def test_history_keeps_the_passages_each_answer_used(client):
    """A reopened conversation shows the passages behind each answer, with their cited flags,
    exactly as the live answer did."""
    live = client.post("/query", json={"query": "first question", "thread_id": "s"}).json()
    messages = client.get("/conversations/s").json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert "sources" not in messages[0]
    assert messages[1]["sources"] == live["sources"]
    assert messages[1]["sources"] and any(s["cited"] for s in messages[1]["sources"])


def test_saved_passages_are_not_sent_back_to_the_model():
    from langchain_core.messages import AIMessage
    from langchain_openai.chat_models.base import _convert_message_to_dict

    sent = _convert_message_to_dict(AIMessage("An answer.", additional_kwargs={"sources": [{"ref": 1}]}))
    assert sent == {"role": "assistant", "content": "An answer."}


# -- Each user's conversations are their own ------------------------------------------------------

OTHER = "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def two_users():
    """A client per user, on one app (shared checkpointer, index and graph)."""
    from datetime import datetime, timezone

    from app.core.users import User
    from tests.helpers import TEST_USER

    saver, index = InMemorySaver(), ConversationIndex(InMemoryStore())
    app = FastAPI()
    app.include_router(router)
    app.state.settings = Settings(openai_api_key="test")
    app.state.llm_model = "stub-llm"
    app.state.checkpointer = saver
    app.state.conversations = index
    app.state.query_graph = build_query_graph(
        StubRetriever(queries=[]), StubReranker(), Recorder([f"Answer {i} [1]." for i in range(6)], answer_chain).chain,
        Recorder(["Rewritten?"] * 6, condense_chain).chain, "hybrid", saver, 1500, None, index)
    other = User(id=OTHER, email="other@example.com", role="user", created_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    with TestClient(app) as client:
        def as_user(user):
            sign_in(app, user)
            return client
        yield (lambda: as_user(TEST_USER)), (lambda: as_user(other)), saver


def test_users_see_only_their_own_conversations(two_users):
    me, other, _ = two_users
    me().post("/query", json={"query": "my question", "thread_id": "mine"})
    other().post("/query", json={"query": "their question", "thread_id": "theirs"})

    assert [c["thread_id"] for c in me().get("/conversations").json()["conversations"]] == ["mine"]
    assert [c["thread_id"] for c in other().get("/conversations").json()["conversations"]] == ["theirs"]
    # Someone else's conversation doesn't exist for you: not readable, not deletable.
    assert me().get("/conversations/theirs").status_code == 404
    me().delete("/conversations/theirs")
    assert other().get("/conversations/theirs").status_code == 200


def test_same_thread_id_for_two_users_stays_two_conversations(two_users):
    me, other, _ = two_users
    me().post("/query", json={"query": "my question", "thread_id": "same"})
    # Continuing "same" as another user starts their own conversation: no rewrite of my question.
    other().post("/query", json={"query": "their question", "thread_id": "same"})
    mine = me().get("/conversations/same").json()["messages"]
    theirs = other().get("/conversations/same").json()["messages"]
    assert [m["content"] for m in mine][0] == "my question" and len(mine) == 2
    assert [m["content"] for m in theirs][0] == "their question" and len(theirs) == 2
    assert other().get("/conversations").json()["conversations"][0]["title"] == "their question"


def test_delete_removes_only_your_conversation(two_users):
    me, other, _ = two_users
    me().post("/query", json={"query": "my question", "thread_id": "same"})
    other().post("/query", json={"query": "their question", "thread_id": "same"})
    assert me().delete("/conversations/same").status_code == 200
    assert me().get("/conversations/same").status_code == 404
    assert me().get("/conversations").json()["conversations"] == []
    assert other().get("/conversations/same").status_code == 200


async def test_conversations_without_an_owner_are_deleted():
    from langchain_core.messages import HumanMessage

    saver, store = InMemorySaver(), InMemoryStore()
    # An old-style conversation: checkpoint under a bare thread id, entry in the shared namespace.
    old = build_query_graph(StubRetriever(queries=[]), StubReranker(), Recorder([], answer_chain).chain,
                            Recorder([], condense_chain).chain, "hybrid", saver)
    await old.aupdate_state({"configurable": {"thread_id": "old"}}, {"messages": [HumanMessage("old question")]})
    await store.aput(("conversations",), "old", {"title": "old question", "turns": 1})
    new_index = ConversationIndex(store)
    new = build_query_graph(StubRetriever(queries=[]), StubReranker(), Recorder(["New [1]."], answer_chain).chain,
                            Recorder([], condense_chain).chain, "hybrid", saver, 1500, None, new_index)
    await new.ainvoke({"question": "new question", "timings": {}}, thread_config(USER, "new"), durability="exit")

    assert await delete_ownerless(saver, store) == (1, 1)
    assert (await old.aget_state({"configurable": {"thread_id": "old"}})).values == {}
    assert len((await new.aget_state(thread_config(USER, "new"))).values["messages"]) == 2
    assert [c["thread_id"] for c in await new_index.list(USER)] == ["new"]
    assert await delete_ownerless(saver, store) == (0, 0)  # safe to run again
