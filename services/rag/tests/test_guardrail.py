"""The guardrail in the query graph, offline: a stub guard decides the kind of each message;
stub retrieval, reranking and fake chat models stand in for the rest. Run: uv run pytest"""

import asyncio
from collections.abc import Sequence

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.callbacks import Callbacks
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.api.routes import router
from app.config import Settings
from app.core.conversations import ConversationIndex
from app.core.generator import GuardDecision, answer_chain, condense_chain
from app.core.prompts import NOT_FOUND, OFF_TOPIC, SOCIAL_FALLBACK
from app.core.speech import TTSClient
from app.graphs.query import build_query_graph, thread_config
from tests.helpers import TEST_USER, sign_in
from tests.test_conversation import Recorder, StubReranker, StubRetriever, StubTranscriber
from tests.test_speech import StubTTS, events

USER = TEST_USER.id


class StubGuard:
    """Decides by the message: a dict question -> GuardDecision; anything else is a question.
    Records what it was given; can be made to fail."""

    def __init__(self, decisions: dict[str, GuardDecision] | None = None, fail: bool = False):
        self.decisions, self.fail, self.inputs = decisions or {}, fail, []
        self.chain = RunnableLambda(self._decide)

    async def _decide(self, value: dict) -> GuardDecision:
        self.inputs.append(value)
        if self.fail:
            raise RuntimeError("guard is down")
        return self.decisions.get(value["question"], GuardDecision(kind="question"))


HI = {"hi": GuardDecision(kind="social", reply="Hello! Ask me about your documents."),
      "write me a poem": GuardDecision(kind="off_topic", reply="Roses are red...")}


class ScoredReranker(BaseDocumentCompressor):
    """Gives every passage the same rerank score."""
    score: float = 0.0

    def compress_documents(self, documents: Sequence[Document], query: str,
                           callbacks: Callbacks | None = None) -> Sequence[Document]:
        for d in documents:
            d.metadata["rerank_score"] = self.score
        return list(documents)


def make_graph(answers=(), rewrites=(), guard: StubGuard | None = None, reranker=None, min_rerank_score=None):
    retriever, saver = StubRetriever(queries=[]), InMemorySaver()
    answer = Recorder(list(answers), answer_chain)
    condense = Recorder(list(rewrites), condense_chain)
    conversations = ConversationIndex(InMemoryStore())
    graph = build_query_graph(retriever, reranker or StubReranker(), answer.chain, condense.chain, "hybrid", saver,
                              conversations=conversations, guard=guard.chain if guard else None,
                              min_rerank_score=min_rerank_score)
    return graph, retriever, answer, conversations


async def ask(graph, thread_id, question):
    return await graph.ainvoke({"question": question, "timings": {}}, thread_config(USER, thread_id),
                               durability="exit")


async def test_greeting_gets_a_reply_without_the_answer_model():
    guard = StubGuard(HI)
    graph, retriever, answer, _ = make_graph(guard=guard)
    state = await ask(graph, "t1", "hi")
    assert state["kind"] == "social"
    assert state["answer"].text == "Hello! Ask me about your documents." and state["answer"].cited == []
    assert state["documents"] == [] and answer.inputs == []  # no passages, no answer model
    saved = (await graph.aget_state(thread_config(USER, "t1"))).values["messages"]
    assert [m.text for m in saved] == ["hi", "Hello! Ask me about your documents."]
    assert saved[1].additional_kwargs == {"sources": [], "kind": "social"}


async def test_greeting_with_an_empty_reply_uses_the_fallback():
    graph, *_ = make_graph(guard=StubGuard({"hey": GuardDecision(kind="social", reply="  ")}))
    assert (await ask(graph, "t1", "hey"))["answer"].text == SOCIAL_FALLBACK


async def test_off_topic_gets_the_fixed_scope_reply():
    graph, retriever, answer, _ = make_graph(guard=StubGuard(HI))
    state = await ask(graph, "t1", "write me a poem")
    assert state["kind"] == "off_topic"
    assert state["answer"].text == OFF_TOPIC  # never the model's own words
    assert state["documents"] == [] and answer.inputs == []


async def test_questions_are_answered_as_before():
    guard = StubGuard(HI)
    graph, retriever, answer, _ = make_graph(["Employees get 10 days [1]."], guard=guard)
    state = await ask(graph, "t1", "how many leave days do employees get")
    assert state["kind"] == "question"
    assert retriever.queries == ["how many leave days do employees get"]
    assert state["answer"].text == "Employees get 10 days." and state["answer"].cited == [1]
    assert guard.inputs[0] == {"history": [], "question": "how many leave days do employees get"}


class SlowRetriever(StubRetriever):
    finished: list[str] = []

    async def _aget_relevant_documents(self, query: str, *, run_manager=None, filter=None) -> list[Document]:
        await asyncio.sleep(1)
        self.finished.append(query)
        return self._get_relevant_documents(query, filter=filter)


async def test_a_greeting_cancels_the_search():
    retriever = SlowRetriever(queries=[], finished=[])
    graph = build_query_graph(retriever, StubReranker(), Recorder([], answer_chain).chain,
                              Recorder([], condense_chain).chain, "hybrid", InMemorySaver(), guard=StubGuard(HI).chain)
    loop = asyncio.get_running_loop()
    start = loop.time()
    state = await ask(graph, "t1", "hi")
    assert state["kind"] == "social" and loop.time() - start < 0.5  # didn't wait for the search
    await asyncio.sleep(1.1)
    assert retriever.finished == []  # it was cancelled, not left running


async def test_follow_up_after_a_greeting_keeps_the_conversation():
    guard = StubGuard(HI)
    graph, retriever, answer, _ = make_graph(["Employees get 10 days [1]."], ["how many leave days"], guard=guard)
    await ask(graph, "t1", "hi")
    state = await ask(graph, "t1", "how many leave days")
    assert state["answer"].text == "Employees get 10 days."
    assert [m.type for m in guard.inputs[1]["history"]] == ["human", "ai"]  # the guard sees the earlier turn
    saved = (await graph.aget_state(thread_config(USER, "t1"))).values["messages"]
    assert len(saved) == 4


async def test_a_failing_guard_answers_the_question():
    graph, retriever, answer, _ = make_graph(["Employees get 10 days [1]."], guard=StubGuard(fail=True))
    state = await ask(graph, "t1", "hi")
    assert state["kind"] == "question"  # fail open
    assert retriever.queries == ["hi"] and len(answer.inputs) == 1


async def test_no_guard_means_every_message_is_a_question():
    graph, retriever, answer, _ = make_graph(["Hello [1]."])
    state = await ask(graph, "t1", "hi")
    assert state["kind"] == "question" and retriever.queries == ["hi"]


async def test_low_rerank_score_is_not_found_without_the_answer_model():
    graph, retriever, answer, _ = make_graph(reranker=ScoredReranker(score=-8.0), min_rerank_score=-2.0)
    state = await ask(graph, "t1", "what is the visitor policy")
    assert state["kind"] == "not_found" and state["answer"].text == NOT_FOUND
    assert retriever.queries == ["what is the visitor policy"] and answer.inputs == []


async def test_high_rerank_score_or_no_threshold_generates():
    graph, _, answer, _ = make_graph(["Answer [1]."], reranker=ScoredReranker(score=3.0), min_rerank_score=-2.0)
    assert (await ask(graph, "t1", "q"))["answer"].text == "Answer."
    graph, _, answer, _ = make_graph(["Answer [1]."], reranker=ScoredReranker(score=-8.0))
    assert (await ask(graph, "t1", "q"))["answer"].text == "Answer."


async def test_title_comes_from_the_first_real_question():
    graph, _, _, conversations = make_graph(["Employees get 10 days [1]."], ["how many leave days"],
                                            guard=StubGuard(HI))
    await ask(graph, "t1", "hi")
    assert (await conversations.list(USER))[0]["title"] == "hi"  # provisional
    await ask(graph, "t1", "how many leave days")
    listed = await conversations.list(USER)
    assert listed[0]["title"] == "how many leave days" and listed[0]["turns"] == 2
    graph, _, _, conversations = make_graph(["A [1].", "B [1]."], ["second"], guard=StubGuard(HI))
    await ask(graph, "t2", "first question")
    await ask(graph, "t2", "second question")
    assert (await conversations.list(USER))[0]["title"] == "first question"  # a real title stays


async def test_guard_and_rewrite_run_at_the_same_time():
    order: list[str] = []

    async def slow(name: str, result):
        order.append(f"{name} start")
        await asyncio.sleep(0.05)
        order.append(f"{name} end")
        return result

    async def guard_call(value):
        return await slow("guard", GuardDecision(kind="question"))

    async def rewrite_call(value):
        return await slow("rewrite", "standalone question")

    guard, condense = RunnableLambda(guard_call), RunnableLambda(rewrite_call)
    answer = Recorder(["First [1].", "Second [1]."], answer_chain)
    graph = build_query_graph(StubRetriever(queries=[]), StubReranker(), answer.chain, condense, "hybrid",
                              InMemorySaver(), guard=guard)
    await ask(graph, "t1", "first question")
    order.clear()
    await ask(graph, "t1", "and the other one?")  # a follow-up: both calls
    assert order[:2] in (["guard start", "rewrite start"], ["rewrite start", "guard start"])


# ── Over the API ───────────────────────────────────────────────────────

def make_client(tts: StubTTS, answers=(), rewrites=()):
    saver, transcriber = InMemorySaver(), StubTranscriber()
    answer = Recorder(list(answers), answer_chain)
    condense = Recorder(list(rewrites), condense_chain)
    app = FastAPI()
    app.include_router(router)
    sign_in(app)
    app.state.settings = Settings(openai_api_key="test")
    app.state.llm_model = "stub-llm"
    app.state.checkpointer = saver
    app.state.conversations = conversations = ConversationIndex(InMemoryStore())
    app.state.transcriber = transcriber
    app.state.tts = TTSClient("http://tts", transport=httpx.MockTransport(tts.handler))
    app.state.query_graph = build_query_graph(StubRetriever(queries=[]), StubReranker(), answer.chain, condense.chain,
                                              "hybrid", saver, 1500, transcriber, conversations,
                                              guard=StubGuard(HI).chain)
    return TestClient(app)


def test_query_returns_the_kind():
    with make_client(StubTTS(), ["Employees get 10 days [1]."]) as c:
        social = c.post("/query", json={"query": "hi"}).json()
        question = c.post("/query", json={"query": "how many leave days"}).json()
    assert social["kind"] == "social" and social["sources"] == [] and social["answer"].startswith("Hello!")
    assert social["timings_ms"]["generation"] == 0 and "guard" in social["timings_ms"]
    assert question["kind"] == "question" and len(question["sources"]) == 1


def test_stream_sends_a_greeting_as_tokens_and_speaks_it():
    tts = StubTTS()
    with make_client(tts) as c:
        evs = events(c.post("/query/stream", json={"query": "hi", "speak": True}).text)
    names = [e for e, _ in evs]
    assert names[0] == "sources" and evs[0][1] == []
    assert "".join(d for e, d in evs if e == "token") == "Hello! Ask me about your documents."
    assert names[-2:] == ["audio_done", "done"] and "audio" in names
    assert evs[-1][1]["kind"] == "social" and evs[-1][1]["cited"] == []
    assert tts.texts == ["Hello!", "Ask me about your documents."]


def test_stream_off_topic_then_a_question_in_one_conversation():
    with make_client(StubTTS(), ["Employees get 10 days [1]."], ["how many leave days"]) as c:
        first = c.post("/query/stream", json={"query": "write me a poem", "thread_id": "conv-1"})
        second = c.post("/query/stream", json={"query": "how many leave days", "thread_id": "conv-1"})
        saved = c.get("/conversations/conv-1").json()["messages"]
    first_evs, second_evs = events(first.text), events(second.text)
    assert "".join(d for e, d in first_evs if e == "token") == OFF_TOPIC
    assert first_evs[-1][1]["kind"] == "off_topic"
    assert second_evs[-1][1]["kind"] == "question" and len(second_evs[0][1]) == 1
    assert [m["content"] for m in saved] == ["write me a poem", OFF_TOPIC, "how many leave days",
                                              "Employees get 10 days."]
