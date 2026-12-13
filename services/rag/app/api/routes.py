import asyncio
import base64
import json
import logging
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import httpx
import openai

from fastapi import APIRouter, Depends, File, Form, HTTPException, Path as PathParam, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk

from app.api.auth import CurrentUser, current_user
from app.api.limits import check_limit
from app.core.file_checks import UploadRejected, check_upload
from app.core.conversations import checkpoint_thread
from app.core.generator import CitationFilter, NotFoundGate, message_sources, source_list as _sources
from app.core.prompts import WIDEN_SPOKEN, WIDEN_STATUS
from app.core.speech import SentenceBuffer
from app.core.transcriber import AudioInput, NoSpeechError
from app.core.vectorstore import OWNER, SHARED
from app.graphs.query import (
    FINISH_NODE, GENERATE_NODE, REPLY_NODE, UNDERSTAND_NODE, WIDEN_NODE, display_text, thread_config,
)
from app.schemas import THREAD_ID_PATTERN, QueryRequest, SpeakRequest

logger = logging.getLogger(__name__)
async def limit_questions(request: Request, user: CurrentUser) -> None:
    """Rate limit for everything that calls the models (questions, voice, transcription, speech)."""
    check_limit(request, "questions", user.id)


public = APIRouter()  # no sign-in needed
router = APIRouter(dependencies=[Depends(current_user)])  # everything else: a signed-in user


@public.get("/health")
async def health(request: Request):
    qdrant_ok = await request.app.state.store.ping()
    return {"status": "ok" if qdrant_ok else "degraded", "qdrant": qdrant_ok}


@router.post("/upload_document", status_code=202)
async def upload_document(request: Request, user: CurrentUser, file: list[UploadFile] = File(...),
                          scope: Literal["mine", "shared"] = Form(
                              default="mine", description="mine: only you can search it; shared (admins): everyone")):
    """Add documents. Each accepted file becomes a job that is indexed in the background: follow it
    with GET /documents/jobs/{job_id} (queued -> processing -> ready / failed). Files of a type
    that can't be indexed are rejected at once. Your own documents are searched only for your
    questions; an admin's shared documents for everyone's."""
    if scope == "shared" and not user.is_admin:
        raise HTTPException(status_code=403, detail="Only an admin can add shared documents")
    owner = SHARED if scope == "shared" else user.id
    settings = request.app.state.settings
    check_limit(request, "uploads", user.id, cost=len(file))
    max_bytes = int(settings.upload_max_mb * 1024 * 1024)
    room = await _documents_left(request, owner)
    accepted, rejected = [], []
    for upload in file:
        name = upload.filename or "unnamed"
        suffix = Path(name).suffix.lower()
        try:
            if suffix not in settings.allowed_extensions:
                allowed = ", ".join(settings.allowed_extensions)
                raise UploadRejected(f"Unsupported file type: {suffix or '(none)'}. Allowed: {allowed}")
            data = await upload.read(max_bytes + 1)
            if not data:
                raise UploadRejected("The file is empty")
            if len(data) > max_bytes:
                raise UploadRejected(f"The file is larger than {settings.upload_max_mb:g} MB")
            await asyncio.to_thread(check_upload, name, data, settings.upload_max_pages,
                                    int(settings.upload_max_unzipped_mb * 1024 * 1024))
            if room is not None:
                # A new version of a file you already have replaces it, so it doesn't need room.
                if not await request.app.state.store.find_document("source", name, [owner]):
                    if room <= 0:
                        raise UploadRejected(f"You've reached the limit of {settings.max_documents_per_user} "
                                             "documents. Delete some to add more")
                    room -= 1
        except UploadRejected as e:
            rejected.append({"filename": name, "error": str(e)})
            continue
        job = await request.app.state.jobs.enqueue(owner, user.id, name, data)
        accepted.append(job.public())
    if accepted:
        request.app.state.ingest_worker.notify()
    return {"jobs": accepted, "rejected": rejected}


async def _documents_left(request: Request, owner: str) -> int | None:
    """How many more documents `owner` may add (their documents plus uploads not yet indexed);
    None when there's no limit (shared documents, or MAX_DOCUMENTS_PER_USER=0)."""
    limit = request.app.state.settings.max_documents_per_user
    if owner == SHARED or limit <= 0:
        return None
    stored = await request.app.state.store.count_documents(owner)
    pending = await request.app.state.jobs.count_active(owner)
    return limit - stored - pending


@router.get("/documents/jobs")
async def list_jobs(request: Request, user: CurrentUser, limit: int = Query(50, ge=1, le=200)):
    """Your uploads and how their indexing went, newest first."""
    return {"jobs": [job.public() for job in await request.app.state.jobs.list(user.id, limit)]}


@router.get("/documents/jobs/{job_id}")
async def get_job(request: Request, user: CurrentUser, job_id: str):
    """One of your uploads: status queued / processing / ready (with `result`) / failed (with `error`)."""
    job = await request.app.state.jobs.get(job_id, user.id)
    if job is None:
        raise HTTPException(status_code=404, detail="Upload not found")
    return job.public()


def _timings(timings: dict) -> dict:
    """ms per stage. Greetings and other replies skip search and the answer model (0 here); the
    guardrail runs at the same time as the follow-up rewrite, so it adds only its excess."""
    stage = lambda name: timings.get(name, 0.0)  # noqa: E731
    out = {
        "retrieval": round(stage("rewrite") + stage("search") + stage("rerank")),
        "generation": round(stage("generation")),
    }
    if "guard" in timings:
        out["guard"] = round(timings["guard"])
    if "widen" in timings:  # the second-chance search (generation then includes both answers)
        out["widen"] = round(timings["widen"])
    if "transcription" in timings:
        out["transcription"] = round(timings["transcription"])
    return out


@contextmanager
def _input_errors():
    """Speech-to-text problems are the caller's: no speech, or audio OpenAI can't read."""
    try:
        yield
    except NoSpeechError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except openai.BadRequestError as e:
        raise HTTPException(status_code=400, detail=f"Audio could not be transcribed: {e.message}")


async def _run_query(request: Request, user_id: str, inputs: dict, thread_id: str) -> dict:
    with _input_errors():
        state = await request.app.state.query_graph.ainvoke(
            {**inputs, "timings": {}}, thread_config(user_id, thread_id), durability="exit"
        )
    answer = state["answer"]
    response = {
        "thread_id": thread_id,
        # question (answered from the documents), social / off_topic (the guardrail replied),
        # not_found (no passage scored high enough)
        "kind": state.get("kind", "question"),
        "search_query": state["search_query"],
        "widened": bool(state.get("widened")),  # answered after the second-chance search
        "answer": answer.text,
        "cited": answer.cited,
        "sources": _sources(state.get("documents", []), answer.cited),
        "model": request.app.state.llm_model,
        "usage": answer.usage,
        "timings_ms": _timings(state["timings"]),
    }
    if transcription := state.get("transcription"):
        response = {"transcript": transcription.text, "transcription_model": transcription.model,
                    "transcription_usage": transcription.usage, **response}
    return response


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _stream_query(request: Request, user_id: str, inputs: dict, thread_id: str,
                        speak: bool = False) -> StreamingResponse:
    """Server-sent events: `transcript` (spoken questions only), one `sources` event, then `token`
    events (plain text, citation markers already removed), then `done` with
    {cited, usage, thread_id, search_query, kind, widened} (or `error`). Also an `X-Thread-Id` header.
    If the first answer is "couldn't find", it isn't sent: a `status` event
    {stage: "widening", message} says a wider search is running, a second `sources` event replaces
    the first, and the second answer's `token`s follow (`done.widened` is true).
    A greeting or other guardrail reply has no passages: `sources` is [] and the reply comes as
    `token`s like an answer (and is spoken with speak=True).

    With speak=True the answer is also spoken while it is written: `audio` events
    {seq, sentence, text?, pcm16_base64, sample_rate} (16-bit mono PCM, in playing order) arrive
    between the tokens, then `audio_done` before `done`. If speech fails, an `audio_error` event
    is sent and the text answer still completes."""
    stream = request.app.state.query_graph.astream(
        {**inputs, "timings": {}}, thread_config(user_id, thread_id),
        stream_mode=["updates", "messages"], durability="exit",
    )
    # Run transcription, rewriting, retrieval and reranking before the response starts, so a
    # failure there is an HTTP error.
    documents, search_query, transcript = None, inputs.get("question"), None
    with _input_errors():
        async for mode, payload in stream:
            if mode != "updates":
                continue
            if "transcribe" in payload:
                transcript = payload["transcribe"]["transcription"]
            if UNDERSTAND_NODE in payload:
                search_query = payload[UNDERSTAND_NODE]["search_query"]
                if payload[UNDERSTAND_NODE]["kind"] != "question":  # nothing to search: a reply follows
                    documents = []
                    break
            if "rerank" in payload:
                documents = payload["rerank"]["documents"]
                break

    out: asyncio.Queue = asyncio.Queue()  # SSE events, in sending order
    sentences: asyncio.Queue = asyncio.Queue()  # answer pieces to speak; None = no more

    async def speaker() -> None:
        seq = index = 0
        try:
            tts = request.app.state.tts
            while (sentence := await sentences.get()) is not None:
                first = True
                async for block in tts.synthesize(sentence):
                    event = {"seq": seq, "sentence": index, "pcm16_base64": base64.b64encode(block).decode(),
                             "sample_rate": tts.sample_rate}
                    if first:
                        event["text"], first = sentence, False
                    await out.put(_sse("audio", event))
                    seq += 1
                index += 1
            await out.put(_sse("audio_done", {"chunks": seq, "sentences": index}))
        except Exception as e:  # speech is optional: the text answer goes on
            logger.exception("Speech synthesis failed")
            await out.put(_sse("audio_error", {"error": f"Speech synthesis failed: {e}"}))

    async def writer() -> None:
        citations = CitationFilter(len(documents))
        # The first answer may be just "couldn't find", to be replaced by a wider search: hold it back.
        gate = NotFoundGate() if request.app.state.settings.widen_enabled else None
        buffer = SentenceBuffer(request.app.state.settings.tts_min_chars) if speak else None
        speaking = asyncio.create_task(speaker()) if speak else None
        retried = widened = False

        async def emit(piece: str) -> None:
            await out.put(_sse("token", piece))
            if buffer:
                for sentence in buffer.feed(piece):
                    await sentences.put(sentence)

        try:
            done = None
            async for mode, payload in stream:
                if mode == "messages":
                    chunk, meta = payload
                    # Only the answer model's streamed chunks: the "messages" stream also replays
                    # the question/answer messages saved to the conversation.
                    if (isinstance(chunk, AIMessageChunk) and meta.get("langgraph_node") == GENERATE_NODE
                            and chunk.text):
                        piece = citations.feed(chunk.text)
                        if piece and gate:
                            piece = gate.feed(piece)
                        if piece:
                            await emit(piece)
                elif GENERATE_NODE in payload:
                    tail = citations.flush()
                    if payload[GENERATE_NODE].get("retry"):  # "couldn't find": search more widely
                        if gate:
                            gate.discard()
                        retried = True
                        await out.put(_sse("status", {"stage": "widening", "message": WIDEN_STATUS}))
                        if speak:  # not silent while it searches (spoken only, not part of the answer)
                            await sentences.put(WIDEN_SPOKEN)
                    else:
                        if gate:
                            tail = gate.feed(tail) + gate.flush() if tail else gate.flush()
                        if tail:
                            await emit(tail)
                    gate = None  # a second answer streams freely
                elif WIDEN_NODE in payload:
                    update = payload[WIDEN_NODE]
                    if update.get("widened"):
                        widened = True
                        citations = CitationFilter(len(update["documents"]))
                        await out.put(_sse("sources", _sources(update["documents"])))
                elif FINISH_NODE in payload:
                    answer = payload[FINISH_NODE]["answer"]
                    if retried and not widened:  # the wider search couldn't run: the first answer stands
                        await emit(answer.text)
                    done = {"cited": answer.cited, "usage": answer.usage, "thread_id": thread_id,
                            "search_query": search_query, "kind": "question", "widened": widened}
                elif REPLY_NODE in payload:  # a greeting, off-topic or not-found reply: whole, at once
                    answer = payload[REPLY_NODE]["answer"]
                    await emit(answer.text)
                    done = {"cited": [], "usage": answer.usage, "thread_id": thread_id,
                            "search_query": search_query, "kind": payload[REPLY_NODE]["kind"],
                            "widened": False}
            if speaking:
                if buffer and (rest := buffer.flush()):
                    await sentences.put(rest)
                await sentences.put(None)
                await speaking  # audio_done (or audio_error) comes before done
            if done is not None:
                await out.put(_sse("done", done))
        except Exception as e:
            logger.exception("Streaming generation failed")
            if speaking:
                speaking.cancel()
            await out.put(_sse("error", {"error": str(e)}))
        finally:
            await out.put(None)

    async def events():
        if transcript is not None:
            yield _sse("transcript", {"text": transcript.text, "model": transcript.model, "usage": transcript.usage})
        yield _sse("sources", _sources(documents))
        task = asyncio.create_task(writer())
        try:
            while (event := await out.get()) is not None:
                yield event
        finally:
            if not task.done():  # client went away: stop generating and speaking
                task.cancel()

    return StreamingResponse(events(), media_type="text/event-stream", headers={"X-Thread-Id": thread_id})


@router.post("/query", dependencies=[Depends(limit_questions)])
async def query(request: Request, user: CurrentUser, body: QueryRequest):
    """Answer within a conversation: a follow-up is rewritten into a standalone question, then
    retrieve, rerank and answer with the LLM grounded in the retrieved chunks."""
    return await _run_query(request, user.id, {"question": body.query}, body.resolved_thread_id())


@router.post("/query/stream", dependencies=[Depends(limit_questions)])
async def query_stream(request: Request, user: CurrentUser, body: QueryRequest):
    """Same as /query, as server-sent events (see _stream_query); `speak: true` adds the
    spoken answer as `audio` events."""
    return await _stream_query(request, user.id, {"question": body.query}, body.resolved_thread_id(), body.speak)


async def _read_audio(request: Request, upload: UploadFile) -> AudioInput:
    """Checks the recording before anything is sent to OpenAI."""
    settings = request.app.state.settings
    name = upload.filename or "audio"
    suffix = Path(name).suffix.lower()
    if suffix not in settings.allowed_audio_extensions:
        allowed = ", ".join(settings.allowed_audio_extensions)
        raise HTTPException(status_code=400, detail=f"Unsupported audio type: {suffix or '(none)'}. Allowed: {allowed}")
    limit = int(settings.transcribe_max_mb * 1024 * 1024)
    data = await upload.read(limit + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The audio file is empty")
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"Audio is larger than {settings.transcribe_max_mb:g} MB")
    return AudioInput(data, name, upload.content_type)


ThreadIdForm = Form(default=None, pattern=THREAD_ID_PATTERN,
                    description="Conversation to continue; leave out to start a new one")


@router.post("/transcribe", dependencies=[Depends(limit_questions)])
async def transcribe(request: Request, audio: UploadFile = File(...)):
    """Speech-to-text only: the recording's text, without answering."""
    clip = await _read_audio(request, audio)
    start = time.perf_counter()
    with _input_errors():
        transcript = await request.app.state.transcriber.transcribe(clip)
    return {"text": transcript.text, "model": transcript.model, "usage": transcript.usage,
            "timings_ms": {"transcription": round((time.perf_counter() - start) * 1000)}}


@router.post("/voice/query", dependencies=[Depends(limit_questions)])
async def voice_query(request: Request, user: CurrentUser, audio: UploadFile = File(...), thread_id: str | None = ThreadIdForm):
    """A spoken question: transcribed, then answered like /query (same conversation memory).
    The response is /query's plus `transcript`."""
    clip = await _read_audio(request, audio)
    return await _run_query(request, user.id, {"audio": clip}, thread_id or str(uuid.uuid4()))


@router.post("/voice/query/stream", dependencies=[Depends(limit_questions)])
async def voice_query_stream(request: Request, user: CurrentUser, audio: UploadFile = File(...), thread_id: str | None = ThreadIdForm,
                             speak: bool = Form(default=True, description="Also speak the answer (audio events)")):
    """Same as /voice/query, as server-sent events: `transcript` first, then as /query/stream.
    The answer is spoken too (`audio` events) unless speak=false."""
    clip = await _read_audio(request, audio)
    return await _stream_query(request, user.id, {"audio": clip}, thread_id or str(uuid.uuid4()), speak)


@router.post("/speak", dependencies=[Depends(limit_questions)])
async def speak(request: Request, body: SpeakRequest):
    """Any text as speech: a WAV file, streamed while it is generated (TTS service)."""
    tts = request.app.state.tts
    stream = tts.wav(body.text)
    try:
        first = await anext(stream)  # surfaces an unavailable TTS service as an HTTP error
    except StopAsyncIteration:
        first = b""
    except Exception as e:
        logger.exception("Speech synthesis failed")
        detail = e.response.text if isinstance(e, httpx.HTTPStatusError) else str(e)
        status = 400 if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 400 else 503
        raise HTTPException(status_code=status, detail=f"Speech synthesis failed: {detail}")

    async def audio():
        yield first
        async for data in stream:
            yield data

    return StreamingResponse(audio(), media_type="audio/wav")


ThreadId = PathParam(pattern=THREAD_ID_PATTERN)


@router.get("/conversations")
async def list_conversations(request: Request, user: CurrentUser, limit: int = Query(50, ge=1, le=200),
                             offset: int = Query(0, ge=0)):
    """Your conversations, most recently active first: id, title (the first question), turns, times."""
    return {"conversations": await request.app.state.conversations.list(user.id, limit, offset)}


@router.get("/conversations/{thread_id}")
async def get_conversation(request: Request, user: CurrentUser, thread_id: str = ThreadId):
    """The conversation's questions and answers, oldest first."""
    state = await request.app.state.query_graph.aget_state(thread_config(user.id, thread_id))
    messages = state.values.get("messages") if state.values else None
    if not messages:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {
        "thread_id": thread_id,
        "messages": [
            {"role": "user", "content": display_text(m)} if m.type == "human"
            else {"role": "assistant", "content": display_text(m), "sources": message_sources(m)}
            for m in messages
        ],
    }


@router.delete("/conversations/{thread_id}")
async def delete_conversation(request: Request, user: CurrentUser, thread_id: str = ThreadId):
    """Deletes one of your conversations (deleting an id you don't have changes nothing)."""
    await request.app.state.checkpointer.adelete_thread(checkpoint_thread(user.id, thread_id))
    await request.app.state.conversations.delete(user.id, thread_id)
    return {"status": "deleted", "thread_id": thread_id}


def _document_entry(payload: dict) -> dict:
    """A stored document as the API lists it: `shared` instead of the raw owner."""
    entry = {k: v for k, v in payload.items() if k != OWNER}
    entry["shared"] = payload.get(OWNER) == SHARED
    return entry


@router.get("/documents")
async def list_documents(request: Request, user: CurrentUser,
                         scope: Literal["all", "mine", "shared"] = Query(
                             "all", description="all: yours and the shared ones (what your questions search)")):
    owners = {"all": [user.id, SHARED], "mine": [user.id], "shared": [SHARED]}[scope]
    documents = await request.app.state.store.list_documents(owners)
    return {"documents": [_document_entry(d) for d in documents]}


@router.delete("/documents/{document_id}")
async def delete_document(request: Request, user: CurrentUser, document_id: str):
    """Delete one of your documents; admins can also delete shared ones. Someone else's document
    is "not found", the same as one that doesn't exist."""
    store = request.app.state.store
    found = await store.find_document("document_id", document_id, [user.id, SHARED])
    if not found:
        raise HTTPException(status_code=404, detail="Document not found")
    owner = found[0][OWNER]
    if owner == SHARED and not user.is_admin:
        raise HTTPException(status_code=403, detail="Only an admin can delete shared documents")
    deleted = await store.delete_document(document_id, owner)
    return {"status": "deleted", "document_id": document_id, "chunks_deleted": deleted}
