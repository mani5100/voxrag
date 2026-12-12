"""Pocket TTS behind an async interface: one model, generation serialized, audio streamed.

Pocket TTS's generate_audio_stream() is not thread-safe, so a lock lets one generation run at a
time; it runs in a worker thread and hands PCM chunks to the event loop through a queue. When the
consumer goes away (client disconnected), the stop event ends generation early, and the lock is
released only after the worker thread has finished.
"""

import asyncio
import logging
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Protocol

import torch

logger = logging.getLogger(__name__)

_END = object()


class SpeechModel(Protocol):
    sample_rate: int

    def get_state_for_audio_prompt(self, audio_conditioning: Any) -> Any: ...

    def generate_audio_stream(self, model_state: Any, text_to_generate: str, stop: threading.Event | None = None): ...


class UnknownVoiceError(ValueError):
    pass


def to_pcm16(chunk: torch.Tensor) -> bytes:
    """Float samples in [-1, 1] -> 16-bit little-endian PCM."""
    return (chunk.detach().cpu().float().clamp(-1, 1) * 32767).round().to(torch.int16).numpy().tobytes()


class SpeechEngine:
    def __init__(self, model: SpeechModel, builtin_voices: list[str], voices_dir: str | None = None):
        self.model = model
        self.sample_rate = model.sample_rate
        self._files = {p.stem: p for p in Path(voices_dir).glob("*.safetensors")} if voices_dir else {}
        self.voices = sorted(set(builtin_voices) | set(self._files))
        self._states: dict[str, Any] = {}
        self._lock = asyncio.Lock()

    async def load_voice(self, name: str) -> Any:
        """Voice state for a voice name, computed once (it is slow) and kept in memory."""
        if name not in self.voices:
            raise UnknownVoiceError(f"Unknown voice: {name}. Available: {', '.join(self.voices)}")
        if name not in self._states:
            source = str(self._files.get(name, name))
            async with self._lock:
                self._states[name] = await asyncio.to_thread(self.model.get_state_for_audio_prompt, source)
        return self._states[name]

    async def stream(self, text: str, voice: str) -> AsyncIterator[bytes]:
        """PCM16 chunks for `text`, as they are generated."""
        state = await self.load_voice(voice)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def produce() -> None:
            try:
                for chunk in self.model.generate_audio_stream(state, text, stop=stop):
                    if stop.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, to_pcm16(chunk))
            except Exception as e:  # handed to the consumer
                loop.call_soon_threadsafe(queue.put_nowait, e)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, _END)

        async with self._lock:
            worker = loop.run_in_executor(None, produce)
            try:
                while (item := await queue.get()) is not _END:
                    if isinstance(item, Exception):
                        raise item
                    yield item
            finally:
                stop.set()  # no-op when generation already finished
                await asyncio.shield(worker)  # the model is free again only once the thread is done
