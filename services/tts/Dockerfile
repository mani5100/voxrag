# syntax=docker/dockerfile:1
# VoxRAG text-to-speech: Kyutai Pocket TTS on CPU.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/opt/hf-cache \
    PATH="/app/.venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

WORKDIR /app

# Built from the repo root (uv workspace: one lock for all services). Dependencies first, so
# code edits don't invalidate this layer; only this service's packages are installed.
COPY pyproject.toml uv.lock ./
COPY services/rag/pyproject.toml services/rag/
COPY services/tts/pyproject.toml services/tts/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package voxrag-tts --no-install-workspace

# Bake the model and the default voice into the image, so startup needs no download. Without a
# Hugging Face token, Pocket TTS falls back to the open weights without voice cloning; the
# built-in voices work with those.
ARG TTS_LANGUAGE=english
ARG TTS_VOICE=alba
RUN python -c "from pocket_tts import TTSModel; m = TTSModel.load_model(language='${TTS_LANGUAGE}'); m.get_state_for_audio_prompt('${TTS_VOICE}')"

ENV HF_HUB_OFFLINE=1 \
    TTS_LANGUAGE=${TTS_LANGUAGE} \
    TTS_VOICE=${TTS_VOICE}

COPY services/tts/app ./app

RUN useradd --system --uid 10002 tts && chown -R tts /opt/hf-cache
USER tts

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
