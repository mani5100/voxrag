"""The second-chance search, offline: when the first answer is "couldn't find", the question is
searched again as several differently worded queries, and answered once more. Run: uv run pytest"""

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
from app.core.generator import NotFoundGate, answer_chain, condense_chain, is_not_found
from app.core.prompts import NOT_FOUND, WIDEN_SPOKEN, WIDEN_STATUS
from app.core.reranker import best_over_queries
from app.core.speech import TTSClient
from app.graphs.query import build_query_graph, thread_config
from tests.helpers import TEST_USER, sign_in
from tests.test_conversation import Recorder, StubReranker, StubRetriever, StubTranscriber
from tests.test_speech import StubTTS, events

USER = TEST_USER.id
VARIANTS = ["official term for it", "a more general wording"]


class StubWiden:
    """The multi-query chain: fixed variants, or a failure; records the questions it got."""

    def __init__(self, variants=VARIANTS, fail=False):
        self.variants, self.fail, self.inputs = variants, fail, []
        self.chain = RunnableLambda(self._write)

    async def _write(self, value: dict) -> list[str]:
        self.inputs.append(value["question"])
        if self.fail:
            raise RuntimeError("rewrite failed")
        return list(self.variants)


def make_graph(answers, widen: StubWiden | None = None, reranker=None):
    retriever, saver = StubRetriever(queries=[]), InMemorySaver()
    answer = Recorder(answers, answer_chain)
    graph = build_query_graph(retriever, reranker or StubReranker(), answer.chain,
                              Recorder([], condense_chain).chain, "hybrid", saver, 1500,
                              widen=widen.chain if widen else None)
    return graph, retriever, answer


async def ask(graph, question="casual question", thread_id="t1"):
    return await graph.ainvoke({"question": question, "timings": {}}, thread_config(USER, thread_id),
                               durability="exit")


async def saved(graph, thread_id="t1"):
    return (await graph.aget_state(thread_config(USER, thread_id))).values["messages"]


# ── The graph ──────────────────────────────────────────────────────────

async def test_a_found_answer_does_not_search_again():
    widen = StubWiden()
    graph, retriever, answer = make_graph(["Employees get 10 days [1]."], widen)
    state = await ask(graph)
    assert state["answer"].text == "Employees get 10 days."
    assert widen.inputs == [] and retriever.queries == ["casual question"] and len(answer.inputs) == 1
    assert not state.get("widened") and "widen" not in state["timings"]


async def test_couldnt_find_searches_the_variants_and_answers_again():
    widen = StubWiden()
    graph, retriever, answer = make_graph([NOT_FOUND, "It's called X [2]."], widen)
    state = await ask(graph)
    assert widen.inputs == ["casual question"]
    assert retriever.queries == ["casual question", *VARIANTS]  # the original isn't searched twice
    assert state["widened"] and state["answer"].text == "It's called X." and len(answer.inputs) == 2
    assert answer.inputs[1]["question"] == "casual question"  # answered for the user's own question
    assert "Passage about official term for it." in answer.inputs[1]["context"]
    messages = await saved(graph)  # saved once, with the second try's answer and passages
    assert [m.content for m in messages] == ["casual question", "It's called X [2]."]
    assert len(messages[1].additional_kwargs["sources"]) == 3
    assert "widen" in state["timings"]


async def test_nothing_found_twice_says_so_once():
    graph, _, answer = make_graph([NOT_FOUND, NOT_FOUND], StubWiden())
    state = await ask(graph)
    assert state["answer"].text == NOT_FOUND and state["widened"] and len(answer.inputs) == 2
    assert [m.content for m in await saved(graph)] == ["casual question", NOT_FOUND]


async def test_only_one_second_try_per_turn():
    graph, _, answer = make_graph([NOT_FOUND, NOT_FOUND, "never used"], StubWiden())
    await ask(graph)
    assert len(answer.inputs) == 2


async def test_without_widening_couldnt_find_is_final():
    graph, retriever, answer = make_graph([NOT_FOUND])
    state = await ask(graph)
    assert state["answer"].text == NOT_FOUND and len(answer.inputs) == 1 and len(retriever.queries) == 1


async def test_a_failing_rewrite_keeps_the_first_answer():
    graph, retriever, answer = make_graph([NOT_FOUND, "never used"], StubWiden(fail=True))
    state = await ask(graph)
    assert state["answer"].text == NOT_FOUND and not state["widened"]
    assert len(answer.inputs) == 1 and len(retriever.queries) == 1
    assert [m.content for m in await saved(graph)] == ["casual question", NOT_FOUND]


async def test_low_score_goes_to_the_second_try_when_widening_is_on():
    class Low(BaseDocumentCompressor):
        def compress_documents(self, documents, query, callbacks=None):
            for d in documents:
                d.metadata["rerank_score"] = -10.0
            return list(documents)

    retriever, saver = StubRetriever(queries=[]), InMemorySaver()
    answer = Recorder(["Found it [1]."], answer_chain)
    graph = build_query_graph(retriever, Low(), answer.chain, Recorder([], condense_chain).chain, "hybrid",
                              saver, widen=StubWiden().chain, min_rerank_score=0.0)
    state = await ask(graph)
    assert state["widened"] and state["answer"].text == "Found it." and len(answer.inputs) == 1


# ── Reranking against every query ──────────────────────────────────────

class WordReranker(BaseDocumentCompressor):
    """Scores a passage 1 if it contains the query's last word, else 0."""

    def compress_documents(self, documents: Sequence[Document], query: str,
                           callbacks: Callbacks | None = None) -> Sequence[Document]:
        for d in documents:
            d.metadata["rerank_score"] = float(query.split()[-1] in d.page_content)
        return sorted(documents, key=lambda d: -d.metadata["rerank_score"])


async def test_a_passage_matching_only_a_variant_is_kept():
    docs = [Document(page_content=t) for t in ["about lunch", "about weather", "about notice period", "about pets"]]
    best = await best_over_queries(WordReranker(), docs, ["leaving the job", "required notice period"], 2)
    assert best[0].page_content == "about notice period" and best[0].metadata["rerank_score"] == 1.0
    assert len(best) == 2


# ── Holding back "couldn't find" while streaming ───────────────────────

def test_the_gate_holds_back_only_the_whole_sentence():
    gate = NotFoundGate()
    assert [gate.feed(p) for p in ["I", " couldn't", " find that", " in the documents", "."]] == [""] * 5
    assert gate.flush() == NOT_FOUND
    gate = NotFoundGate()
    out = [gate.feed(p) for p in ["I", " couldn't find", " the gym policy", ", but"]]
    assert "".join(out) == "I couldn't find the gym policy, but" and out[-1] == ", but"
    gate = NotFoundGate()
    assert gate.feed("Employees") == "Employees"
    assert is_not_found("i couldn't find that in the documents") and not is_not_found("I couldn't find X.")


# ── Over the API ───────────────────────────────────────────────────────

def make_client(tts: StubTTS, answers, widen=None):
    saver = InMemorySaver()
    app = FastAPI()
    app.include_router(router)
    sign_in(app)
    app.state.settings = Settings(openai_api_key="test")
    app.state.llm_model = "stub-llm"
    app.state.checkpointer = saver
    app.state.conversations = conversations = ConversationIndex(InMemoryStore())
    app.state.transcriber = StubTranscriber()
    app.state.tts = TTSClient("http://tts", transport=httpx.MockTransport(tts.handler))
    app.state.query_graph = build_query_graph(
        StubRetriever(queries=[]), StubReranker(), Recorder(list(answers), answer_chain).chain,
        Recorder([], condense_chain).chain, "hybrid", saver, 1500, app.state.transcriber, conversations,
        widen=(widen or StubWiden()).chain)
    return TestClient(app)


def test_stream_hides_the_first_couldnt_find_and_streams_the_second_answer():
    tts = StubTTS()
    with make_client(tts, [NOT_FOUND, "It is called X [2]. Ask HR for more [3]."]) as c:
        evs = events(c.post("/query/stream", json={"query": "casual question", "speak": True,
                                                   "thread_id": "conv-1"}).text)
        stored = c.get("/conversations/conv-1").json()["messages"]
    names = [e for e, _ in evs]
    tokens = "".join(d for e, d in evs if e == "token")
    assert tokens == "It is called X. Ask HR for more." and "couldn't" not in tokens
    status = names.index("status")
    assert evs[status][1] == {"stage": "widening", "message": WIDEN_STATUS}
    sources = [i for i, n in enumerate(names) if n == "sources"]
    assert len(sources) == 2 and sources[0] < status < sources[1] < names.index("token")
    assert len(evs[sources[1]][1]) == 3
    assert names[-1] == "done" and evs[-1][1]["widened"] is True and evs[-1][1]["cited"] == [2, 3]
    assert tts.texts[0] == WIDEN_SPOKEN and not any("couldn't" in t for t in tts.texts)
    assert [m["content"] for m in stored] == ["casual question", "It is called X. Ask HR for more."]


def test_stream_says_couldnt_find_when_the_second_try_finds_nothing():
    with make_client(StubTTS(), [NOT_FOUND, NOT_FOUND]) as c:
        evs = events(c.post("/query/stream", json={"query": "casual question"}).text)
    assert "".join(d for e, d in evs if e == "token") == NOT_FOUND
    assert evs[-1][1]["widened"] is True


def test_stream_keeps_the_first_answer_when_the_rewrite_fails():
    with make_client(StubTTS(), [NOT_FOUND], StubWiden(fail=True)) as c:
        evs = events(c.post("/query/stream", json={"query": "casual question"}).text)
    assert "".join(d for e, d in evs if e == "token") == NOT_FOUND
    assert [e for e, _ in evs].count("sources") == 1 and evs[-1][1]["widened"] is False


def test_stream_of_a_found_answer_is_unchanged():
    with make_client(StubTTS(), ["Employees get 10 days [1]."]) as c:
        evs = events(c.post("/query/stream", json={"query": "how many leave days"}).text)
    names = [e for e, _ in evs]
    assert "status" not in names and names.count("sources") == 1
    assert "".join(d for e, d in evs if e == "token") == "Employees get 10 days."
    assert evs[-1][1]["widened"] is False


def test_query_reports_widened():
    with make_client(StubTTS(), [NOT_FOUND, "Found it [1]."]) as c:
        body = c.post("/query", json={"query": "casual question"}).json()
    assert body["widened"] is True and body["answer"] == "Found it." and "widen" in body["timings_ms"]


def test_rerank_best_skips_scores_it_already_has():
    from app.core.reranker import CrossEncoderCompressor

    class Model:
        def __init__(self):
            self.pairs = []

        def predict(self, pairs, show_progress_bar=False):
            self.pairs += pairs
            return [float(query == "variant") * 2 for query, _ in pairs]

    reranker = CrossEncoderCompressor.__new__(CrossEncoderCompressor)
    object.__setattr__(reranker, "__pydantic_private__", {"_model": Model()})
    docs = [Document(page_content=t, metadata={"section": "S"}) for t in ["a", "b"]]
    best = reranker.rerank_best(docs, ["question", "variant"], 2, known=[5.0, None])
    pairs = reranker._model.pairs
    assert len(pairs) == 3 and ("question", "S\n\na") not in [(q, t) for q, t in pairs]
    assert best[0].page_content == "a" and best[0].metadata["rerank_score"] == 5.0
    assert best[1].metadata["rerank_score"] == 2.0
