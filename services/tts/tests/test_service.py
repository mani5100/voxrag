"""TTS service, offline: the real app and engine with a fake speech model."""

import asyncio
import struct
import threading
import time

import pytest
import torch
from fastapi.testclient import TestClient

from app.engine import SpeechEngine, to_pcm16
from app.main import create_app, wav_header


class FakeModel:
    """Yields `chunks` chunks of 0.5 amplitude per request; records concurrency and stops."""

    sample_rate = 24000

    def __init__(self, chunks=3, delay=0.0):
        self.chunks, self.delay = chunks, delay
        self.active = self.max_active = 0
        self.stopped = threading.Event()
        self.produced = 0
        self.finished = threading.Event()
        self._guard = threading.Lock()

    def get_state_for_audio_prompt(self, source):
        return {"voice": source}

    def generate_audio_stream(self, state, text, stop=None):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            for _ in range(self.chunks):
                if stop is not None and stop.is_set():
                    self.stopped.set()
                    return
                time.sleep(self.delay)
                self.produced += 1
                yield torch.full((1920,), 0.5)
        finally:
            with self._guard:
                self.active -= 1
            self.finished.set()


def make_client(model):
    app = create_app(lambda: SpeechEngine(model, ["alba", "marius"]))
    return TestClient(app)


def test_pcm_stream():
    with make_client(FakeModel(chunks=3)) as c:
        r = c.post("/synthesize", json={"text": "Hello there."})
    assert r.status_code == 200 and r.headers["content-type"].startswith("audio/L16")
    assert r.headers["x-sample-rate"] == "24000"
    assert len(r.content) == 3 * 1920 * 2  # 16-bit samples
    assert struct.unpack("<h", r.content[:2])[0] == round(0.5 * 32767)


def test_wav_stream_has_header():
    with make_client(FakeModel(chunks=2)) as c:
        r = c.post("/synthesize", json={"text": "Hello.", "format": "wav", "voice": "marius"})
    assert r.content[:4] == b"RIFF" and r.content[8:12] == b"WAVE"
    assert r.content[:44] == wav_header(24000) and len(r.content) == 44 + 2 * 1920 * 2


@pytest.mark.parametrize("body,detail", [
    ({"text": "   "}, "empty"),
    ({"text": "x" * 2001}, "longer than"),
    ({"text": "Hi.", "voice": "nobody"}, "Unknown voice"),
])
def test_bad_requests(body, detail):
    with make_client(FakeModel()) as c:
        r = c.post("/synthesize", json=body)
    assert r.status_code == 400 and detail in r.json()["detail"]


def test_voices_and_health():
    with make_client(FakeModel()) as c:
        assert c.get("/voices").json() == {"voices": ["alba", "marius"], "default": "alba"}
        assert c.get("/health").json()["sample_rate"] == 24000


def test_generation_is_serialized():
    model = FakeModel(chunks=3, delay=0.02)
    engine = SpeechEngine(model, ["alba"])

    async def collect():
        return b"".join([c async for c in engine.stream("one", "alba")])

    async def main():
        return await asyncio.gather(collect(), collect(), collect())

    results = asyncio.run(main())
    assert all(len(r) == 3 * 1920 * 2 for r in results)
    assert model.max_active == 1  # never two generations on the model at once


def test_consumer_leaving_stops_generation():
    model = FakeModel(chunks=50, delay=0.01)
    engine = SpeechEngine(model, ["alba"])

    async def main():
        stream = engine.stream("a long text", "alba")
        await anext(stream)  # take one chunk, then go away (client disconnected)
        await stream.aclose()
        assert model.finished.is_set()  # the worker thread is done before the lock is released
        produced = model.produced
        # The model is usable again straight away.
        return produced, b"".join([c async for c in engine.stream("next", "alba")])

    produced, next_result = asyncio.run(main())
    assert produced < 10  # stopped early, not all 50 chunks
    assert len(next_result) == 50 * 1920 * 2


def test_pcm_conversion_clamps():
    pcm = to_pcm16(torch.tensor([2.0, -2.0, 0.0]))
    assert struct.unpack("<3h", pcm) == (32767, -32767, 0)
