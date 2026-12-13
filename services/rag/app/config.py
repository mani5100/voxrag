from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# services/rag/app/config.py -> repo root is three levels up. Inside the Docker image
# (/app/app/config.py) there is no such level; the file then simply doesn't exist.
_parents = Path(__file__).resolve().parents
_REPO_ROOT_ENV = _parents[3] / ".env" if len(_parents) > 3 else Path("/nonexistent/.env")


class Settings(BaseSettings):
    """RAG service settings, read from environment variables (or a local .env)."""

    # Repo-root .env (shared with docker compose), then an optional service-local .env.
    # Missing files are skipped; real environment variables always win (in Docker, compose sets them).
    model_config = SettingsConfigDict(
        env_file=(_REPO_ROOT_ENV, ".env"),
        extra="ignore",
    )

    # OpenAI (embeddings + generation)
    openai_api_key: str
    openai_max_retries: int = 5  # rate limits / transient errors, with exponential backoff
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    embedding_batch_size: int = 256  # texts per request (LangChain also caps each request at 300k tokens)
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 512

    # Conversation memory: questions and answers per thread_id, saved by LangGraph's Postgres
    # checkpointer ("memory" = in-process only, lost on restart; for local runs and tests).
    checkpoint_db_url: str = "postgresql://voxrag:voxrag@localhost:5432/voxrag"
    history_max_tokens: int = 1500  # earlier turns sent to the LLM (newest first)
    condense_max_tokens: int = 100  # the rewritten standalone question

    # Guardrail: before searching, sort each message into question / social / off_topic, at the
    # same time as the follow-up rewrite. Greetings get a short reply, requests that aren't looking
    # something up get a one-line scope reply; questions go on to search and answer. If the check
    # fails, the message is answered as a question.
    guardrail_enabled: bool = True
    guard_max_tokens: int = 80
    # Optional: when the best reranked passage scores below this, answer "couldn't find" without
    # calling the LLM. None = off. Pick it from scripts/eval_guardrail.py's measured scores.
    min_rerank_score: float | None = None

    # Second-chance search: when the answer is "couldn't find", the question is rewritten into
    # several search queries, their results fused, reranked against every query (each passage
    # keeps its best score) and answered once more. Off = answer "couldn't find" straight away.
    widen_enabled: bool = True
    widen_queries: int = 3  # extra queries written by the LLM (the original is kept too)
    widen_pool: int = 8  # fused candidates reranked (cost grows with pool x queries)
    widen_max_tokens: int = 150

    # Speech-to-text (OpenAI). gpt-4o-mini-transcribe shuts down on 26 Feb 2027: then use gpt-transcribe.
    transcribe_model: str = "gpt-4o-mini-transcribe"
    transcribe_language: str | None = "en"  # ISO-639-1; empty = detect from the audio
    transcribe_prompt: str | None = None  # optional hint: words or names to expect
    transcribe_max_mb: float = 10  # per recording (OpenAI's limit is 25)
    allowed_audio_extensions: list[str] = [".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".wav", ".webm"]

    # Text-to-speech: the TTS service (services/tts, Kyutai Pocket TTS on CPU).
    tts_url: str = "http://localhost:8001"
    tts_voice: str | None = None  # None = the TTS service's default voice
    tts_min_chars: int = 60  # spoken pieces after the first sentence are at least this long
    tts_timeout: float = 30.0  # seconds, per sentence

    # Vector store (Qdrant)
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "documents"

    # Chunking (Markdown-section-aware; sizes in tokens). Overlap applies only when a section or
    # paragraph is too big and has to be cut; chunks never overlap across sections.
    # A section smaller than chunk_min_tokens is merged with the next one.
    chunk_size: int = 400
    chunk_overlap: int = 40
    chunk_min_tokens: int = 100

    # Retrieval + reranking. hybrid = OpenAI embeddings + BM25, fused with RRF in Qdrant.
    retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    retrieval_prefetch: int = 30  # candidates from each side (dense, BM25) before fusion
    # Fused candidates the cross-encoder reranks. Rerank cost is ~40 ms per candidate on CPU
    # (10 -> ~0.4 s, 30 -> ~1.6-2 s); raise it for larger corpora if latency allows.
    retrieval_top_k: int = 10
    rerank_top_n: int = 3  # chunks handed to the LLM
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Uploads. Indexing runs in the background: `ingest_workers` files at a time; a file whose
    # indexing was interrupted (service stopped) this many times is marked failed.
    allowed_extensions: list[str] = [".pdf", ".docx", ".txt", ".md"]
    upload_max_mb: float = 25  # per file
    upload_max_pages: int = 1000  # per PDF
    upload_max_unzipped_mb: float = 200  # what a .docx (a zip archive) may unpack to
    max_documents_per_user: int = 200  # their own documents incl. uploads still queued; 0 = no limit
    ingest_timeout_seconds: float = 600  # per file
    ingest_workers: int = 2
    ingest_poll_seconds: float = 2.0
    ingest_max_attempts: int = 3

    # Accounts and access tokens. AUTH_SECRET signs the tokens: set it to a long random value
    # (e.g. `python -c "import secrets; print(secrets.token_urlsafe(48))"`). Unset, a random one is
    # made at startup, so everyone is signed out on every restart (fine for local runs only).
    auth_secret: str | None = None
    access_token_minutes: int = 12 * 60
    allow_registration: bool = True  # false: only accounts made with scripts/create_user.py

    # Rate limits (per service instance; 0 = off). Questions covers everything that calls the
    # models: typed and spoken questions, transcription, speech. Failed logins are counted per email,
    # registrations per client address.
    rate_questions_per_minute: int = 20
    rate_uploads_per_hour: int = 100  # files, per user
    rate_logins_per_15_minutes: int = 10  # failed attempts
    rate_registrations_per_hour: int = 20
    # Behind a reverse proxy that sets X-Forwarded-For, set true so the client's address is used
    # (otherwise every request seems to come from the proxy). Leave false when clients connect directly.
    trust_forwarded_for: bool = False

    # HTTP
    cors_origins: list[str] = ["*"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
