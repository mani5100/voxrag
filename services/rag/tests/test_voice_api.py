"""Voice endpoints, offline: the real routes and graph with stub models (see test_conversation)."""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.api.routes import router
from tests.helpers import sign_in
from app.config import Settings
from app.core.conversations import ConversationIndex
from app.graphs.query import build_query_graph
from tests.test_conversation import Recorder, StubReranker, StubRetriever, StubTranscriber
from app.core.generator import answer_chain, condense_chain


@pytest.fixture
def client():
    settings = Settings(openai_api_key="test", transcribe_max_mb=0.001)  # ~1 KB limit for the test
    answers = Recorder(["Answer one [1].", "Answer two [1].", "Answer three [1]."], answer_chain)
    condense = Recorder(["Rewritten follow-up?"] * 3, condense_chain)
    saver, transcriber = InMemorySaver(), StubTranscriber()
    app = FastAPI()
    app.include_router(router)
    sign_in(app)
    app.state.settings = settings
    app.state.llm_model = "stub-llm"
    app.state.checkpointer = saver
    app.state.conversations = conversations = ConversationIndex(InMemoryStore())
    app.state.transcriber = transcriber
    app.state.query_graph = build_query_graph(StubRetriever(queries=[]), StubReranker(), answers.chain, condense.chain,
                                              "hybrid", saver, 1500, transcriber, conversations)
    with TestClient(app) as c:
        yield c


def audio(data: bytes = b"how many leave days", name="q.webm"):
    return {"audio": (name, data, "audio/webm")}


def events(body: str) -> list[tuple[str, object]]:
    out = []
    for block in body.split("\n\n"):
        if block.strip():
            event, data = block.split("\n")
            out.append((event[len("event: "):], json.loads(data[len("data: "):])))
    return out


def test_transcribe_only(client):
    r = client.post("/transcribe", files=audio())
    assert r.status_code == 200
    assert r.json()["text"] == "how many leave days" and r.json()["model"] == "stub-transcribe"


def test_voice_query_shape(client):
    r = client.post("/voice/query", files=audio())
    body = r.json()
    assert r.status_code == 200
    assert body["transcript"] == "how many leave days"
    assert body["answer"] == "Answer one." and body["cited"] == [1]
    assert {"thread_id", "search_query", "sources", "usage", "timings_ms", "transcription_model"} <= set(body)
    assert "transcription" in body["timings_ms"]


def test_voice_follow_up_in_text_thread(client):
    thread = client.post("/query", json={"query": "typed question"}).json()["thread_id"]
    body = client.post("/voice/query", files=audio(b"and the other one"), data={"thread_id": thread}).json()
    assert body["thread_id"] == thread and body["search_query"] == "Rewritten follow-up?"
    history = client.get(f"/conversations/{thread}").json()["messages"]
    assert [m["content"] for m in history] == ["typed question", "Answer one.", "and the other one", "Answer two."]


def test_voice_stream(client):
    r = client.post("/voice/query/stream", files=audio(), data={"speak": "false"})  # speech: test_speech.py
    assert r.status_code == 200 and r.headers["x-thread-id"]
    evs = events(r.text)
    assert [e for e, _ in evs][:2] == ["transcript", "sources"] and evs[-1][0] == "done"
    assert evs[0][1]["text"] == "how many leave days"
    assert "".join(d for e, d in evs if e == "token") == "Answer one."  # no repeated text, no markers


@pytest.mark.parametrize("files,status", [
    (audio(name="q.txt"), 400),  # not an audio format
    (audio(b""), 400),  # empty
    (audio(b"x" * 5000), 413),  # over the size limit
    (audio(b"   "), 422),  # no speech
])
def test_voice_input_errors(client, files, status):
    assert client.post("/voice/query", files=files).status_code == status
    assert client.post("/voice/query/stream", files=files).status_code == status


def test_bad_thread_id(client):
    assert client.post("/voice/query", files=audio(), data={"thread_id": "bad id!"}).status_code == 422
