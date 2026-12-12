# syntax=docker/dockerfile:1
FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/opt/hf-cache \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache \
    PATH="/app/.venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

WORKDIR /app

# Built from the repo root (uv workspace: one lock for all services). Dependencies first, so
# code edits don't invalidate this layer; only this service's packages are installed.
COPY pyproject.toml uv.lock ./
COPY services/rag/pyproject.toml services/rag/
COPY services/tts/pyproject.toml services/tts/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package voxrag --no-install-workspace

# Bake the reranker model into the image so startup needs no download.
ARG RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('${RERANKER_MODEL}')"
# Bake the tokenizer used for chunk sizes (tiktoken otherwise downloads it on first use).
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

# The model is in the image now: don't reach out to the Hugging Face Hub at startup.
# To use a different reranker, rebuild with --build-arg RERANKER_MODEL=... and set RERANKER_MODEL to match.
ENV HF_HUB_OFFLINE=1 \
    RERANKER_MODEL=${RERANKER_MODEL}

COPY services/rag/app ./app
# Admin scripts (run with `docker compose exec rag python -m scripts.<name>`); the eval scripts stay out.
COPY services/rag/scripts/__init__.py services/rag/scripts/create_user.py \
     services/rag/scripts/delete_ownerless_conversations.py ./scripts/

RUN useradd --system --uid 10001 rag && chown -R rag /opt/hf-cache
USER rag

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
