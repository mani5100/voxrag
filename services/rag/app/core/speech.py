"""Spoken answers: cut the streamed answer into sentences and turn them into audio with the TTS
service (services/tts, Kyutai Pocket TTS), while the rest of the answer is still being written.
"""

import re
from collections.abc import AsyncIterator

import httpx

# A sentence ends at . ! ? (optionally followed by a closing quote or bracket) and whitespace.
# Requiring whitespace keeps decimals ("5.87") and numbered items ("1.5") together.
_BOUNDARY = re.compile(r"[.!?][\"')\]]?\s+")
# Generic English abbreviations that end with a full stop but don't end a sentence.
_ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|etc|vs|approx|Mr|Mrs|Ms|Dr|Prof|St|No|Nos|Inc|Ltd|Co|Jr|Sr)\.$", re.I)


class SentenceBuffer:
    """Collects streamed text and hands out pieces ready to be spoken.

    The first sentence goes out as soon as it is complete, so audio starts early. Later pieces
    gather whole sentences until they are at least `min_chars` long, so speech isn't choppy.
    """

    def __init__(self, min_chars: int = 60):
        self._min_chars = min_chars
        self._text = ""
        self._first = True

    def feed(self, text: str) -> list[str]:
        self._text += text
        ready = []
        while piece := self._take():
            ready.append(piece)
        return ready

    def flush(self) -> str | None:
        """Whatever is left once the answer is complete."""
        rest, self._text = self._text.strip(), ""
        return rest or None

    def _take(self) -> str | None:
        min_chars = 1 if self._first else self._min_chars
        for match in _BOUNDARY.finditer(self._text):
            end = match.end()
            candidate = self._text[:end].strip()
            if _ABBREVIATION.search(self._text[:match.start() + 1]):
                continue
            if len(candidate) >= min_chars:
                self._text = self._text[end:]
                self._first = False
                return candidate
        return None


class TTSClient:
    """The TTS service's /synthesize, as 16-bit mono PCM blocks."""

    def __init__(self, url: str, voice: str | None = None, timeout: float = 30.0, block_ms: int = 200,
                 transport: httpx.AsyncBaseTransport | None = None):
        self._client = httpx.AsyncClient(base_url=url, timeout=timeout, transport=transport)
        self.voice = voice or None  # None = the service's default voice
        self.sample_rate = 24000
        self._block_ms = block_ms

    def _body(self, text: str, fmt: str) -> dict:
        body = {"text": text, "format": fmt}
        if self.voice:
            body["voice"] = self.voice
        return body

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        """PCM16 audio for `text`, in blocks of about `block_ms` (whole samples), as generated."""
        async with self._client.stream("POST", "/synthesize", json=self._body(text, "pcm")) as response:
            response.raise_for_status()
            self.sample_rate = int(response.headers.get("x-sample-rate", self.sample_rate))
            block = self.sample_rate * 2 * self._block_ms // 1000
            pending = b""
            async for data in response.aiter_bytes():
                pending += data
                if len(pending) >= block:
                    cut = len(pending) - len(pending) % 2  # never split a 16-bit sample
                    yield pending[:cut]
                    pending = pending[cut:]
            if pending:
                yield pending

    async def wav(self, text: str) -> AsyncIterator[bytes]:
        """A streamed WAV file for `text`."""
        async with self._client.stream("POST", "/synthesize", json=self._body(text, "wav")) as response:
            response.raise_for_status()
            async for data in response.aiter_bytes():
                yield data

    async def close(self) -> None:
        await self._client.aclose()
