"""VoxRAG text-to-speech service: Kyutai Pocket TTS on CPU, streamed over HTTP.

POST /synthesize {text, voice?, format?}: 16-bit mono PCM at the model's sample rate (24 kHz),
streamed while it is generated; format="wav" wraps the same stream in a WAV header.
"""

import logging
import struct
from contextlib import asynccontextmanager
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import get_settings
from app.engine import SpeechEngine, UnknownVoiceError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def load_engine() -> SpeechEngine:
    from pocket_tts import TTSModel  # importing it sets torch to 1 thread: set ours after
    from pocket_tts.utils.utils import _ORIGINS_OF_PREDEFINED_VOICES

    settings = get_settings()
    model = TTSModel.load_model(language=settings.tts_language, quantize=settings.tts_quantize)
    torch.set_num_threads(settings.tts_threads)
    logger.info("Pocket TTS loaded: %s, quantized=%s, %d threads, voice cloning=%s", settings.tts_language,
                settings.tts_quantize, settings.tts_threads, model.has_voice_cloning)
    return SpeechEngine(model, list(_ORIGINS_OF_PREDEFINED_VOICES), settings.tts_voices_dir)


def create_app(engine_factory=load_engine) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = engine_factory()
        await engine.load_voice(get_settings().tts_voice)  # first request shouldn't pay for it
        app.state.engine = engine
        yield

    app = FastAPI(title="VoxRAG TTS", lifespan=lifespan)

    class SynthesizeRequest(BaseModel):
        text: str
        voice: str | None = None
        format: Literal["pcm", "wav"] = "pcm"

    @app.get("/health")
    async def health(request: Request):
        engine: SpeechEngine = request.app.state.engine
        return {"status": "ok", "sample_rate": engine.sample_rate, "default_voice": get_settings().tts_voice}

    @app.get("/voices")
    async def voices(request: Request):
        return {"voices": request.app.state.engine.voices, "default": get_settings().tts_voice}

    @app.post("/synthesize")
    async def synthesize(request: Request, body: SynthesizeRequest):
        settings, engine = get_settings(), request.app.state.engine
        text = body.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        if len(text) > settings.tts_max_chars:
            raise HTTPException(status_code=400, detail=f"Text is longer than {settings.tts_max_chars} characters")
        voice = body.voice or settings.tts_voice
        try:
            await engine.load_voice(voice)
        except UnknownVoiceError as e:
            raise HTTPException(status_code=400, detail=str(e))

        async def audio():
            if body.format == "wav":
                yield wav_header(engine.sample_rate)
            async for chunk in engine.stream(text, voice):
                yield chunk

        media = "audio/wav" if body.format == "wav" else f"audio/L16; rate={engine.sample_rate}; channels=1"
        return StreamingResponse(audio(), media_type=media, headers={"X-Sample-Rate": str(engine.sample_rate)})

    return app


def wav_header(sample_rate: int) -> bytes:
    """WAV header for a stream of unknown length (sizes set to the maximum, as streaming servers do)."""
    unknown = 0xFFFFFFFF
    return (b"RIFF" + struct.pack("<I", unknown) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
            + b"data" + struct.pack("<I", unknown))


app = create_app()
