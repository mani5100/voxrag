"""Spoken answers, offline: sentence chunking, and /query/stream + /voice/query/stream with a
stub TTS service (httpx.MockTransport) behind the real TTSClient."""

import base64
import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.api.routes import router
from tests.helpers import sign_in
from app.config import Settings
from app.core.generator import answer_chain, condense_chain
from app.core.speech import SentenceBuffer, TTSClient
from app.core.conversations import ConversationIndex
from app.graphs.query import build_query_graph
from tests.test_conversation import Recorder, StubReranker, StubRetriever, StubTranscriber

SAMPLES_PER_SENTENCE = 24000  # the stub speaks every sentence as 1 s of audio


def feed_in_pieces(buffer: SentenceBuffer, text: str, size: int = 5) -> list[str]:
    out = []
    for i in range(0, len(text), size):
        out += buffer.feed(text[i:i + size])
    if rest := buffer.flush():
        out.append(rest)
    return out


def test_first_sentence_goes_out_alone():
    pieces = feed_in_pieces(SentenceBuffer(60), "Yes. The rest of this answer is long enough to be spoken in one piece. Done.")
    assert pieces[0] == "Yes."
    assert pieces[1:] == ["The rest of this answer is long enough to be spoken in one piece.", "Done."]


def test_later_sentences_gather_to_minimum_length():
    text = "First sentence here. Two short. Ones here. And then a much longer closing sentence that ends it."
    pieces = feed_in_pieces(SentenceBuffer(40), text)
    assert pieces[0] == "First sentence here."
    assert pieces[1] == "Two short. Ones here. And then a much longer closing sentence that ends it."


def test_decimals_and_abbreviations_dont_split():
    pieces = feed_in_pieces(SentenceBuffer(1), "It is 5.87% each, e.g. for both sides. Dr. Smith agrees. Version 1.5 applies.")
    assert pieces == ["It is 5.87% each, e.g. for both sides.", "Dr. Smith agrees.", "Version 1.5 applies."]


def test_flush_returns_the_unfinished_rest():
    buffer = SentenceBuffer(60)
    assert buffer.feed("No full stop at the end") == []
    assert buffer.flush() == "No full stop at the end"
    assert buffer.flush() is None


class StubTTS:
    """The TTS service: every sentence becomes 1 s of PCM, sent in two parts; can be broken."""

    def __init__(self, broken=False):
        self.broken, self.texts = broken, []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.broken:
            return httpx.Response(503, text="TTS is down")
        body = json.loads(request.content)
        self.texts.append(body["text"])
        pcm = b"\x01\x00" * SAMPLES_PER_SENTENCE
        header = b"RIFF\xff\xff\xff\xffWAVE" if body["format"] == "wav" else b""
        return httpx.Response(200, headers={"x-sample-rate": "24000"},
                              stream=httpx.ByteStream(header + pcm))


def make_client(tts: StubTTS, answers):
    settings = Settings(openai_api_key="test")
    saver, transcriber = InMemorySaver(), StubTranscriber()
    answer = Recorder(answers, answer_chain)
    condense = Recorder(["Rewritten?"] * 3, condense_chain)
    app = FastAPI()
    app.include_router(router)
    sign_in(app)
    app.state.settings = settings
    app.state.llm_model = "stub-llm"
    app.state.checkpointer = saver
    app.state.conversations = conversations = ConversationIndex(InMemoryStore())
    app.state.transcriber = transcriber
    app.state.tts = TTSClient("http://tts", transport=httpx.MockTransport(tts.handler))
    app.state.query_graph = build_query_graph(StubRetriever(queries=[]), StubReranker(), answer.chain, condense.chain,
                                              "hybrid", saver, 1500, transcriber, conversations)
    return TestClient(app)


def events(body: str) -> list[tuple[str, dict]]:
    out = []
    for block in body.split("\n\n"):
        if block.strip():
            event, data = block.split("\n")
            out.append((event[len("event: "):], json.loads(data[len("data: "):])))
    return out


ANSWER = "Yes [1]. Employees get ten days of annual leave every year, approved by the manager [1]."


def test_query_stream_speaks_the_answer():
    tts = StubTTS()
    with make_client(tts, [ANSWER]) as c:
        evs = events(c.post("/query/stream", json={"query": "q", "speak": True}).text)
    names = [e for e, _ in evs]
    assert names[0] == "sources" and names[-2:] == ["audio_done", "done"]
    text = "".join(d for e, d in evs if e == "token")
    assert text == "Yes. Employees get ten days of annual leave every year, approved by the manager."
    assert tts.texts == ["Yes.", "Employees get ten days of annual leave every year, approved by the manager."]
    audio = [d for e, d in evs if e == "audio"]
    assert [a["seq"] for a in audio] == list(range(len(audio)))
    assert sorted({a["sentence"] for a in audio}) == [0, 1]
    assert [a["text"] for a in audio if "text" in a] == tts.texts
    pcm = b"".join(base64.b64decode(a["pcm16_base64"]) for a in audio)
    assert len(pcm) == 2 * 2 * SAMPLES_PER_SENTENCE  # both sentences, no sample split
    assert all(len(base64.b64decode(a["pcm16_base64"])) % 2 == 0 for a in audio)
    assert names.index("audio") < names.index("done")


def test_speak_false_is_unchanged():
    tts = StubTTS()
    with make_client(tts, [ANSWER]) as c:
        evs = events(c.post("/query/stream", json={"query": "q"}).text)
    assert {e for e, _ in evs} == {"sources", "token", "done"} and tts.texts == []


def test_voice_stream_speaks_by_default():
    tts = StubTTS()
    with make_client(tts, [ANSWER]) as c:
        evs = events(c.post("/voice/query/stream", files={"audio": ("q.webm", b"a spoken question", "audio/webm")}).text)
    names = [e for e, _ in evs]
    assert names[:2] == ["transcript", "sources"] and "audio" in names and names[-1] == "done"


def test_tts_down_keeps_the_text_answer():
    tts = StubTTS(broken=True)
    with make_client(tts, [ANSWER]) as c:
        evs = events(c.post("/query/stream", json={"query": "q", "speak": True}).text)
    names = [e for e, _ in evs]
    assert "audio_error" in names and "audio" not in names
    assert names[-1] == "done"
    assert "".join(d for e, d in evs if e == "token").startswith("Yes.")


def test_speak_endpoint_returns_wav():
    with make_client(StubTTS(), []) as c:
        r = c.post("/speak", json={"text": "Hello there."})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"


def test_speak_endpoint_tts_down():
    with make_client(StubTTS(broken=True), []) as c:
        assert c.post("/speak", json={"text": "Hello."}).status_code == 503
