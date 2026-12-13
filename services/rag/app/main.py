import logging
import secrets
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_openai import OpenAIEmbeddings
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.api import auth
from app.api.limits import make_limiters
from app.api.routes import public, router
from app.chunking.splitter import MarkdownSectionSplitter
from app.config import get_settings
from app.core.auth import TokenIssuer
from app.core.conversations import ConversationIndex
from app.core.generator import answer_chain, chat_model, condense_chain, guard_chain, multi_query_chain
from app.core.reranker import CrossEncoderCompressor
from app.core.speech import TTSClient
from app.core.transcriber import OpenAITranscriber
from app.core.ingest_worker import IngestionWorker
from app.core.jobs import InMemoryJobQueue, JobQueue, PostgresJobQueue
from app.core.users import InMemoryUserStore, PostgresUserStore, UserStore
from app.core.vectorstore import HybridQdrantStore
from app.graphs.ingestion import build_ingestion_graph
from app.graphs.query import build_query_graph

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


async def open_memory(url: str, stack: AsyncExitStack) -> tuple[BaseCheckpointSaver, BaseStore, UserStore, JobQueue]:
    """Where conversations, accounts and ingestion jobs are saved: Postgres, or process memory when
    url == "memory". The checkpointer holds each conversation's messages; the store holds the
    conversation index."""
    if url == "memory":
        logger.warning("CHECKPOINT_DB_URL=memory: conversations, accounts and upload jobs are kept in memory "
                       "and lost on restart")
        return InMemorySaver(), InMemoryStore(), InMemoryUserStore(), InMemoryJobQueue()
    pool = AsyncConnectionPool(url, max_size=10, open=False,
                               kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
    await pool.open(wait=True, timeout=30)
    stack.push_async_callback(pool.close)
    saver = AsyncPostgresSaver(pool)
    await saver.setup()  # creates or migrates its tables
    store = AsyncPostgresStore(pool)
    await store.setup()
    users = PostgresUserStore(pool)
    await users.setup()
    jobs = PostgresJobQueue(pool)
    await jobs.setup()
    return saver, store, users, jobs


def auth_secret(configured: str | None) -> str:
    if configured is None:
        logger.warning("AUTH_SECRET is not set: using a random one, so everyone is signed out on restart")
        return secrets.token_urlsafe(48)
    if len(configured) < 32:
        raise RuntimeError("AUTH_SECRET must be at least 32 characters (use a long random value)")
    return configured


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    stack = AsyncExitStack()

    # OpenAI embeddings: batches of up to EMBEDDING_BATCH_SIZE texts and 300k tokens per request;
    # rate limits (429) and transient errors are retried with exponential backoff.
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        dimensions=settings.embedding_dim,
        chunk_size=settings.embedding_batch_size,
        max_retries=settings.openai_max_retries,
        api_key=settings.openai_api_key,
    )
    store = HybridQdrantStore(
        embedding=embeddings,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        collection=settings.qdrant_collection,
        dim=settings.embedding_dim,
        embedding_model=settings.embedding_model,
    )
    await store.ensure_collection()

    splitter = MarkdownSectionSplitter(settings.chunk_size, settings.chunk_overlap, settings.chunk_min_tokens)
    retriever = store.as_retriever(search_kwargs={
        "k": settings.retrieval_top_k, "mode": settings.retrieval_mode, "prefetch": settings.retrieval_prefetch,
    })
    reranker = CrossEncoderCompressor(model_name=settings.reranker_model, top_n=settings.rerank_top_n)
    llm = chat_model(settings.llm_model, settings.llm_temperature, settings.llm_max_tokens,
                     settings.openai_max_retries, settings.openai_api_key)
    # Rewrites follow-ups into standalone questions: same model, deterministic, short.
    condense_llm = chat_model(settings.llm_model, 0.0, settings.condense_max_tokens,
                              settings.openai_max_retries, settings.openai_api_key)
    # The guardrail: sorts each message (question / social / off_topic) while the rewrite runs.
    # One retry: it's on every question's path, and if it fails the message is a question anyway.
    guard = guard_chain(chat_model(settings.llm_model, 0.0, settings.guard_max_tokens, 1,
                                   settings.openai_api_key)) if settings.guardrail_enabled else None
    # The second-chance search: rewrites a question that found nothing into differently worded queries.
    widen = multi_query_chain(chat_model(settings.llm_model, 0.3, settings.widen_max_tokens, 1,
                                         settings.openai_api_key), settings.widen_queries) \
        if settings.widen_enabled else None
    checkpointer, memory_store, users, jobs = await open_memory(settings.checkpoint_db_url, stack)
    conversations = ConversationIndex(memory_store)
    transcriber = OpenAITranscriber(settings.openai_api_key, settings.transcribe_model, settings.transcribe_language,
                                    settings.transcribe_prompt, settings.openai_max_retries)
    stack.push_async_callback(transcriber.close)
    tts = TTSClient(settings.tts_url, settings.tts_voice, settings.tts_timeout)
    stack.push_async_callback(tts.close)

    app.state.settings = settings
    app.state.users = users
    app.state.limits = make_limiters(settings)
    app.state.tokens = TokenIssuer(auth_secret(settings.auth_secret), settings.access_token_minutes)
    app.state.store = store
    app.state.llm_model = settings.llm_model
    app.state.ingestion_graph = build_ingestion_graph(store, splitter, settings.embedding_model)
    app.state.jobs = jobs
    worker = IngestionWorker(jobs, app.state.ingestion_graph, settings.ingest_workers,
                             settings.ingest_poll_seconds, settings.ingest_max_attempts,
                             settings.ingest_timeout_seconds, store)
    await worker.start()
    stack.push_async_callback(worker.stop)
    app.state.ingest_worker = worker
    app.state.checkpointer = checkpointer
    app.state.conversations = conversations
    app.state.transcriber = transcriber
    app.state.tts = tts
    app.state.query_graph = build_query_graph(
        retriever, reranker, answer_chain(llm), condense_chain(condense_llm), settings.retrieval_mode,
        checkpointer, settings.history_max_tokens, transcriber, conversations,
        guard=guard, min_rerank_score=settings.min_rerank_score, widen=widen, widen_pool=settings.widen_pool,
    )
    try:
        yield
    finally:
        await stack.aclose()
        await store.close()


app = FastAPI(title="VoxRAG", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(public)
app.include_router(auth.router)
app.include_router(router)
