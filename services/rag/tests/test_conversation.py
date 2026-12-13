"""Conversation memory in the query graph, offline: fake chat models, stub retrieval and
reranking, in-memory checkpointer. Run: uv run pytest"""

from collections.abc import Sequence

import pytest
from langchain_core.callbacks import Callbacks
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from app.core.generator import answer_chain, condense_chain
from tests.helpers import TEST_USER
from app.graphs.query import build_query_graph, display_text, thread_config

USER = TEST_USER.id


class StubRetriever(BaseRetriever):
    queries: list[str] = []
    filters: list = []

    def _get_relevant_documents(self, query: str, *, run_manager=None, filter=None) -> list[Document]:
        self.queries.append(query)
        self.filters.append(filter)
        return [Document(page_content=f"Passage about {query}.", metadata={"source": "doc.md", "section": "S"})]

    async def _aget_relevant_documents(self, query: str, *, run_manager=None, filter=None) -> list[Document]:
        return self._get_relevant_documents(query, filter=filter)


class StubReranker(BaseDocumentCompressor):
    def compress_documents(self, documents: Sequence[Document], query: str,
                           callbacks: Callbacks | None = None) -> Sequence[Document]:
        return [d for d in documents]


class Recorder:
    """A fake chat model behind the real prompt; records what each call received."""

    def __init__(self, replies, make_chain):
        self.inputs = []
        model = GenericFakeChatModel(messages=iter(AIMessage(r) if isinstance(r, str) else r for r in replies))
        self.chain = RunnableLambda(self._record) | make_chain(model)

    def _record(self, value):
        self.inputs.append(value)
        return value


def make_graph(answers, rewrites=(), history_max_tokens=1500):
    retriever, saver = StubRetriever(queries=[]), InMemorySaver()
    answer = Recorder(answers, answer_chain)
    condense = Recorder(rewrites, condense_chain)
    graph = build_query_graph(retriever, StubReranker(), answer.chain, condense.chain, "hybrid", saver,
                              history_max_tokens)
    return graph, retriever, answer, condense, saver


async def ask(graph, thread_id, question):
    return await graph.ainvoke({"question": question, "timings": {}}, thread_config(USER, thread_id), durability="exit")


async def test_first_turn_uses_question_as_is():
    graph, retriever, answer, condense, _ = make_graph(["Employees get 10 days [1]."])
    state = await ask(graph, "t1", "how many leave days do employees get")
    assert condense.inputs == []  # no rewrite on the first turn
    assert retriever.queries == ["how many leave days do employees get"]
    assert state["search_query"] == "how many leave days do employees get"
    assert state["answer"].text == "Employees get 10 days." and state["answer"].cited == [1]
    assert answer.inputs[0]["history"] == []


async def test_follow_up_is_rewritten_and_searched():
    graph, retriever, answer, condense, _ = make_graph(
        ["Employees get 10 days [1].", "During probation they get 3 days [1]."],
        rewrites=["How many leave days do employees get during probation?"])
    await ask(graph, "t1", "how many leave days do employees get")
    state = await ask(graph, "t1", "and during probation?")
    assert [m.text for m in condense.inputs[0]["history"]] == ["how many leave days do employees get",
                                                               "Employees get 10 days [1]."]
    assert condense.inputs[0]["question"] == "and during probation?"
    assert retriever.queries[-1] == "How many leave days do employees get during probation?"
    sent = answer.inputs[-1]
    assert sent["question"] == "How many leave days do employees get during probation?"
    assert len(sent["history"]) == 2
    assert state["timings"]["rewrite"] >= 0


async def test_checkpoint_holds_only_the_conversation():
    graph, *_ = make_graph(["First answer [1].", "Second answer [1]."], rewrites=["Second question?"])
    await ask(graph, "t1", "first question")
    await ask(graph, "t1", "second")
    saved = (await graph.aget_state(thread_config(USER, "t1"))).values
    # Answers are saved with their markers (keeps the model citing); display_text shows them clean.
    assert [(m.type, m.text) for m in saved["messages"]] == [
        ("human", "first question"), ("ai", "First answer [1]."), ("human", "second"), ("ai", "Second answer [1].")]
    assert [display_text(m) for m in saved["messages"]] == ["first question", "First answer.", "second", "Second answer."]
    assert "documents" not in saved and "candidates" not in saved and "answer" not in saved
    assert saved["search_query"] == "Second question?"


async def test_history_is_trimmed_to_budget():
    long_answer = "word " * 400  # ~400+ tokens per turn
    graph, _, answer, condense, _ = make_graph([long_answer, long_answer, long_answer, "ok"],
                                               rewrites=["q2?", "q3?", "q4?"], history_max_tokens=600)
    for q in ("q1", "q2", "q3", "q4"):
        await ask(graph, "t1", q)
    history = answer.inputs[-1]["history"]
    assert len(history) == 2 and history[0].type == "human"  # only the latest whole turn fits
    assert len((await graph.aget_state(thread_config(USER, "t1"))).values["messages"]) == 8  # all kept


async def test_failed_turn_appends_nothing():
    graph, _, answer, _, _ = make_graph(["First answer [1]."], rewrites=["Second question?"])
    await ask(graph, "t1", "first question")
    with pytest.raises(Exception):
        await ask(graph, "t1", "second")  # the fake answer model has no reply left
    messages = (await graph.aget_state(thread_config(USER, "t1"))).values["messages"]
    assert [m.text for m in messages] == ["first question", "First answer [1]."]


async def test_threads_are_separate_and_deletable():
    graph, retriever, _, condense, saver = make_graph(["A [1].", "B [1]."])
    await ask(graph, "t1", "question one")
    await ask(graph, "t2", "question two")
    assert condense.inputs == []  # t2 starts fresh
    assert len((await graph.aget_state(thread_config(USER, "t2"))).values["messages"]) == 2
    await saver.adelete_thread(thread_config(USER, "t1")["configurable"]["thread_id"])
    assert (await graph.aget_state(thread_config(USER, "t1"))).values == {}
    assert len((await graph.aget_state(thread_config(USER, "t2"))).values["messages"]) == 2


async def test_stream_updates_carry_untracked_documents():
    graph, *_ = make_graph(["Streamed answer [1]."])
    seen = {}
    async for mode, payload in graph.astream({"question": "q", "timings": {}}, thread_config(USER, "t1"),
                                             stream_mode=["updates", "messages"], durability="exit"):
        if mode == "updates":
            seen.update(payload)
    assert len(seen["rerank"]["documents"]) == 1
    assert seen["generate"]["answer"].text == "Streamed answer."


async def test_streamed_answer_tokens_are_not_repeated():
    """The "messages" stream replays saved messages too; only AIMessageChunks are the answer."""
    graph, *_ = make_graph(["First answer [1].", "Second answer [1]."], rewrites=["Second question?"])
    await ask(graph, "t1", "first question")
    chunks, other = [], []
    async for mode, payload in graph.astream({"question": "second", "timings": {}}, thread_config(USER, "t1"),
                                             stream_mode=["updates", "messages"], durability="exit"):
        if mode != "messages":
            continue
        if payload[1].get("langgraph_node") == "generate" and isinstance(payload[0], AIMessageChunk):
            chunks.append(payload[0].text)
        elif not isinstance(payload[0], AIMessageChunk):
            other.append(payload[0].text)
    assert "".join(chunks) == "Second answer [1]."
    assert other  # saved messages are replayed (from `finish`), so /query/stream filters by node and type


# --- Spoken questions --------------------------------------------------------------------------

from app.core.transcriber import AudioInput, NoSpeechError, Transcript  # noqa: E402


class StubTranscriber:
    """Returns the audio bytes as text; b"" -> no speech."""

    model = "stub-transcribe"

    def __init__(self):
        self.calls = 0

    async def transcribe(self, audio: AudioInput) -> Transcript:
        self.calls += 1
        text = audio.data.decode().strip()
        if not text:
            raise NoSpeechError("No speech detected in the audio")
        return Transcript(text, self.model, {"type": "duration", "seconds": 2})


def make_voice_graph(answers, rewrites=()):
    graph, retriever, answer, condense, saver = make_graph(answers, rewrites)
    transcriber = StubTranscriber()
    # Rebuild the same graph with a transcriber.
    graph = build_query_graph(retriever, StubReranker(), answer.chain, condense.chain, "hybrid", saver, 1500,
                              transcriber)
    return graph, retriever, transcriber, saver


async def say(graph, thread_id, words: bytes):
    return await graph.ainvoke({"audio": AudioInput(words, "q.webm", "audio/webm"), "timings": {}},
                               thread_config(USER, thread_id), durability="exit")


async def test_spoken_question_is_transcribed_then_answered():
    graph, retriever, transcriber, _ = make_voice_graph(["Spoken answer [1]."])
    state = await say(graph, "v1", b"how many leave days do I get")
    assert transcriber.calls == 1
    assert retriever.queries == ["how many leave days do I get"]
    assert state["transcription"].text == "how many leave days do I get"
    assert state["answer"].text == "Spoken answer."
    assert state["timings"]["transcription"] >= 0
    saved = (await graph.aget_state(thread_config(USER, "v1"))).values
    assert [m.text for m in saved["messages"]] == ["how many leave days do I get", "Spoken answer [1]."]
    assert "audio" not in saved and "transcription" not in saved  # never written to the database


async def test_text_and_voice_share_a_conversation():
    graph, retriever, transcriber, _ = make_voice_graph(["Typed answer [1].", "Spoken answer [1]."],
                                                        rewrites=["Full spoken follow-up?"])
    await ask(graph, "v1", "typed question")
    assert transcriber.calls == 0  # text never goes to speech-to-text
    state = await say(graph, "v1", b"and the other one?")
    assert state["search_query"] == "Full spoken follow-up?"  # the spoken follow-up was rewritten
    assert retriever.queries[-1] == "Full spoken follow-up?"
    assert len((await graph.aget_state(thread_config(USER, "v1"))).values["messages"]) == 4


async def test_no_speech_saves_nothing():
    graph, retriever, _, _ = make_voice_graph(["unused"])
    with pytest.raises(NoSpeechError):
        await say(graph, "v1", b"   ")
    assert retriever.queries == []
    # LangGraph records the run's input, but no turn is saved.
    assert not (await graph.aget_state(thread_config(USER, "v1"))).values.get("messages")


async def test_audio_is_not_carried_into_the_next_turn():
    graph, _, transcriber, _ = make_voice_graph(["A [1].", "B [1]."], rewrites=["typed follow-up?"])
    await say(graph, "v1", b"spoken question")
    await ask(graph, "v1", "typed follow-up")
    assert transcriber.calls == 1
