"""Question answering as a LangGraph graph, with conversation memory. Text or audio in.

    START -(audio)-> transcribe -> understand -(question)-> rerank -> generate -> finish -> END
          -(text)-------------> understand    |                 |        |  ("couldn't find", 1st try)
                                             |                 |        +-> widen -> generate (2nd try)
                                             |                 +-(best score too low)-> widen, or reply
                                             +-(social / off_topic)---------------------> reply -> END

- transcribe (audio only): speech-to-text; the transcript becomes the question, and from then on
  a spoken turn is handled exactly like a typed one (it is saved as the user's message, and text
  and voice turns can share a conversation). No speech -> NoSpeechError, nothing saved.

- understand: the guardrail and the lookup run at the same time (two asyncio tasks), so a
  question waits only for whichever is slower:
  (1) the lookup: on a follow-up, the message is first rewritten into a standalone question using
  the earlier turns ("and during probation?" -> a full question; first turn: used as is, no LLM
  call), then searched: hybrid search through the store's LangChain retriever (OpenAI embedding +
  BM25, fused with RRF in Qdrant), `top_k` candidates, only from the asking user's own and the
  shared documents (`user_id` in the run config; required).
  (2) the guardrail: sorts the message into question / social / off_topic by its kind, never its
  topic (GUARD_PROMPT; `guard` None = off). Anything but a question cancels the lookup. If the
  check fails, it's a question: the guardrail can never stop an answer.
- reply: answers without searching or the answer model: social -> the guardrail's short reply,
  off_topic -> OFF_TOPIC, and (with `min_rerank_score` set and widening off) a question whose
  best passage scores below it -> NOT_FOUND. Saved and recorded like any turn, with no passages.
- widen (the second-chance search; `widen` None = off): when the first answer is "couldn't
  find", the question is rewritten into a few differently worded search queries (multi-query),
  all searched at once, the results fused with the first search's by reciprocal rank fusion, and
  the best `widen_pool` reranked against every query, each passage keeping its best score (a
  passage found by a better-worded query isn't dropped for not matching the user's words). Then
  `generate` answers once more, for the user's own question. Only one retry; if the rewrite
  fails, the first "couldn't find" stands.
- rerank: cross-encoder over section + text; the `top_n` best go to the LLM.
- generate: answer prompt (with the recent turns) | ChatOpenAI; citation markers stripped into
  `cited`, text tidied. Saves nothing itself, so a retried turn is saved once.
- finish: appends the question and the final reply to `messages` and records the turn. The
  reply is saved with its [n] markers: with marker-free answers in the history the model stops
  citing on later turns. Strip them for display (`display_text`).

Memory: compiled with a checkpointer, run with `thread_config(user_id, thread_id)`: the checkpoint
is saved under the user's own thread (see app/core/conversations.py), so a user only ever
continues or reads their own conversations, and searches only their own and shared documents.
After the answer, `finish` also records the turn in the conversation index (for listing
conversations; see app/core/conversations.py). A failed turn is not recorded.
Only messages, question, search_query and timings are saved; the answer message carries the
passages it was based on (additional_kwargs["sources"], with `cited` flags) so the conversation
can be shown again with them. Candidates and the answer object are per-turn (UntrackedValue),
returned by ainvoke but never written to the checkpoint. Run with
durability="exit": one write per turn, and a turn that fails writes nothing.

Streaming: run with `astream(stream_mode=["updates", "messages"])`; only the `generate` node's
tokens are the answer (the rewrite and guardrail LLMs' tokens come from `understand`, the
multi-query rewrite's from `widen`; see `/query/stream`); a `reply` arrives whole, in that node's
update. `generate`'s update says whether a second try follows (`retry`), so a stream can hold
back a first "couldn't find" instead of showing it.
"""

import asyncio
import logging
import operator
import time
from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.channels import UntrackedValue
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.core.conversations import ConversationIndex, checkpoint_thread
from app.core.generator import (  # noqa: F401
    Answer, GuardDecision, build_context, display_text, is_not_found, recent_history, source_list, to_answer,
)
from app.core.reranker import best_over_queries
from app.core.prompts import NOT_FOUND, OFF_TOPIC, SOCIAL_FALLBACK
from app.core.transcriber import AudioInput, OpenAITranscriber, Transcript
from app.core.vectorstore import visible_to

logger = logging.getLogger(__name__)

GENERATE_NODE = "generate"
REPLY_NODE = "reply"
UNDERSTAND_NODE = "understand"
WIDEN_NODE = "widen"
FINISH_NODE = "finish"
GUARD_TIMEOUT_SECONDS = 10  # past this the message is treated as a question
WIDEN_TIMEOUT_SECONDS = 15  # past this the multi-query rewrite is given up: "couldn't find" stands
RRF_K = 60


class QueryState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # the conversation: question/answer pairs
    question: str  # the user's latest message, as sent
    search_query: str  # standalone version of it: what is searched and answered
    # question / social / off_topic (the guardrail); not_found when the passages scored too low
    kind: Annotated[str, UntrackedValue(str)]
    reply: Annotated[str, UntrackedValue(str)]  # the guardrail's reply to a social message
    timings: Annotated[dict, operator.or_]  # ms per stage, merged across nodes
    # Per turn only, never checkpointed:
    audio: Annotated[AudioInput | None, UntrackedValue(AudioInput)]  # a spoken question
    transcription: Annotated[Transcript | None, UntrackedValue(Transcript)]
    candidates: Annotated[list[Document], UntrackedValue(list)]  # after hybrid search
    documents: Annotated[list[Document], UntrackedValue(list)]  # after reranking, in passage order
    answer: Annotated[Answer, UntrackedValue(Answer)]
    draft: Annotated[str, UntrackedValue(str)]  # the model's reply with its [n] markers, saved by finish
    attempt: Annotated[int, UntrackedValue(int)]  # 1, or 2 after the second-chance search
    retry: Annotated[bool, UntrackedValue(bool)]  # generate: "couldn't find" on the 1st try, widen next
    widened: Annotated[bool, UntrackedValue(bool)]  # the second-chance search ran
    variants: Annotated[list[str], UntrackedValue(list)]  # its extra queries (never logged)


def thread_config(user_id: str, thread_id: str) -> dict:
    """Run config for one user's conversation `thread_id` (the id the client uses). The user
    decides where the conversation is saved and which documents are searched."""
    return {"configurable": {"thread_id": checkpoint_thread(user_id, thread_id),
                             "user_id": user_id, "conversation_id": thread_id}}


def build_query_graph(retriever: BaseRetriever, reranker: BaseDocumentCompressor, chain: Runnable,
                      condense: Runnable, mode: str, checkpointer: BaseCheckpointSaver | None,
                      history_max_tokens: int = 1500, transcriber: OpenAITranscriber | None = None,
                      conversations: ConversationIndex | None = None, guard: Runnable | None = None,
                      min_rerank_score: float | None = None, widen: Runnable | None = None,
                      widen_pool: int = 8):
    """`guard`: the guardrail chain (generator.guard_chain), None = every message is a question.
    `min_rerank_score`: below it, the answer model isn't asked: second-chance search, or
    "couldn't find" (None = off).
    `widen`: the multi-query chain (generator.multi_query_chain) for the second-chance search,
    None = off; `widen_pool`: fused candidates it reranks."""
    top_n = getattr(reranker, "top_n", 3)

    async def record(config: RunnableConfig, question: str, is_question: bool) -> None:
        configurable = config.get("configurable", {})
        user_id, thread_id = configurable.get("user_id"), configurable.get("conversation_id")
        if conversations is not None and user_id and thread_id:
            try:
                await conversations.record_turn(user_id, thread_id, question, is_question)
            except Exception:  # the answer matters more than the history sidebar
                logger.exception("Could not record the turn in the conversation index")

    async def transcribe(state: QueryState) -> dict:
        if transcriber is None:
            raise RuntimeError("Audio given but no transcriber configured")
        start = time.perf_counter()
        transcript = await transcriber.transcribe(state["audio"])
        ms = (time.perf_counter() - start) * 1000
        # Logs never hold what people asked or said: sizes and timings only.
        logger.info("Transcribed %d bytes in %.0f ms (%d characters)", len(state["audio"].data), ms,
                    len(transcript.text))
        return {"question": transcript.text, "transcription": transcript, "timings": {"transcription": ms}}

    def route_input(state: QueryState) -> str:
        return "transcribe" if state.get("audio") is not None else UNDERSTAND_NODE

    async def understand(state: QueryState, config: RunnableConfig) -> dict:
        user_id = config.get("configurable", {}).get("user_id")
        if not user_id:  # never search without the owner filter
            raise RuntimeError("No user in the run config: refusing to search everyone's documents")
        question = state["question"]
        history = recent_history(state.get("messages", []), history_max_tokens)

        async def lookup() -> dict:
            """The follow-up rewrite (if any), then the search."""
            search_query, rewrite_ms = question, 0.0
            if history:
                start = time.perf_counter()
                rewritten = (await condense.ainvoke({"history": history, "question": question})).strip()
                rewrite_ms = (time.perf_counter() - start) * 1000
                logger.info("Follow-up rewritten in %.0f ms", rewrite_ms)
                search_query = rewritten or question
            start = time.perf_counter()
            candidates = await retriever.ainvoke(search_query, filter=visible_to(user_id))
            return {"search_query": search_query, "candidates": candidates,
                    "timings": {"rewrite": rewrite_ms, "search": (time.perf_counter() - start) * 1000}}

        async def check() -> tuple[GuardDecision, float]:
            if guard is None:
                return GuardDecision(kind="question"), 0.0
            start = time.perf_counter()
            try:
                decision = await asyncio.wait_for(guard.ainvoke({"history": history, "question": question}),
                                                  GUARD_TIMEOUT_SECONDS)
                if isinstance(decision, dict):
                    decision = GuardDecision(**decision)
            except Exception:
                logger.exception("Guardrail check failed: answering the message as a question")
                decision = GuardDecision(kind="question")
            ms = (time.perf_counter() - start) * 1000
            logger.info("Message sorted as %s in %.0f ms", decision.kind, ms)
            return decision, ms

        searching = asyncio.create_task(lookup())
        # A lookup that's cancelled or not needed may still fail: don't leave its error unread.
        searching.add_done_callback(lambda task: task.cancelled() or task.exception())
        try:
            decision, guard_ms = await check()
            if decision.kind != "question":  # nothing to look up
                return {"search_query": question, "kind": decision.kind, "reply": decision.reply.strip(),
                        "timings": {"guard": guard_ms}}
            found = await searching
        finally:
            searching.cancel()  # no-op once it's done
        found["timings"]["guard"] = guard_ms
        return {**found, "kind": "question"}

    def route_message(state: QueryState) -> str:
        return "rerank" if state.get("kind", "question") == "question" else REPLY_NODE

    async def rerank(state: QueryState) -> dict:
        start = time.perf_counter()
        documents = list(await reranker.acompress_documents(state["candidates"], state["search_query"]))
        ms = (time.perf_counter() - start) * 1000
        logger.info("Retrieval (%s): search %.0f ms for %d candidates, rerank %.0f ms",
                    mode, state["timings"]["search"], len(state["candidates"]), ms)
        return {"documents": documents, "timings": {"rerank": ms}}

    def route_passages(state: QueryState) -> str:
        if min_rerank_score is None:
            return GENERATE_NODE
        scores = [d.metadata.get("rerank_score") for d in state["documents"]]
        best = max((s for s in scores if s is not None), default=None)
        if best is None or best >= min_rerank_score:
            return GENERATE_NODE
        logger.info("Best passage scored %.2f, below %.2f", best, min_rerank_score)
        return WIDEN_NODE if widen is not None else REPLY_NODE

    async def generate(state: QueryState) -> dict:
        start = time.perf_counter()
        docs = state["documents"]
        attempt = state.get("attempt") or 1
        message = await chain.ainvoke({
            "history": recent_history(state.get("messages", []), history_max_tokens),
            "context": build_context(docs),
            "question": state["search_query"],
        })
        answer = to_answer(message, len(docs))
        retry = widen is not None and attempt == 1 and is_not_found(answer.text)
        ms = (time.perf_counter() - start) * 1000
        return {"answer": answer, "draft": message.text or answer.text, "attempt": attempt, "retry": retry,
                "timings": {"generation": state["timings"].get("generation", 0.0) + ms}}

    def route_answer(state: QueryState) -> str:
        return WIDEN_NODE if state.get("retry") else FINISH_NODE

    async def widen_search(state: QueryState, config: RunnableConfig) -> dict:
        user_id = config.get("configurable", {}).get("user_id")
        if not user_id:
            raise RuntimeError("No user in the run config: refusing to search everyone's documents")
        start = time.perf_counter()
        query = state["search_query"]
        try:
            variants = await asyncio.wait_for(widen.ainvoke({"question": query}), WIDEN_TIMEOUT_SECONDS)
            variants = [v for v in variants if v.strip().lower() != query.strip().lower()]
        except Exception:
            logger.exception("Second-chance search: the query rewrite failed")
            variants = []
        rewritten = time.perf_counter()
        if not variants:
            return {"widened": False, "attempt": 2, "timings": {"widen": (rewritten - start) * 1000}}
        found = await asyncio.gather(*(retriever.ainvoke(v, filter=visible_to(user_id)) for v in variants))
        searched = time.perf_counter()
        # Reciprocal rank fusion over the first search and the new ones, one entry per passage.
        scores: dict[tuple, float] = {}
        passages: dict[tuple, Document] = {}
        for ranked in [state.get("candidates", []), *found]:
            for rank, doc in enumerate(ranked, start=1):
                key = (doc.metadata.get("document_id"), doc.metadata.get("chunk_index"), doc.page_content[:64])
                scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
                passages.setdefault(key, doc)
        pool = [passages[k] for k in sorted(scores, key=scores.get, reverse=True)[:widen_pool]]
        # The first search's passages were already scored against the question: don't score them again.
        first = {id(d) for d in state.get("candidates", [])}
        known = [d.metadata.get("rerank_score") if id(d) in first else None for d in pool]
        documents = await best_over_queries(reranker, pool, [query, *variants], top_n, known)
        ms = (time.perf_counter() - start) * 1000
        stages = {"widen_rewrite": (rewritten - start) * 1000, "widen_search": (searched - rewritten) * 1000,
                  "widen_rerank": (time.perf_counter() - searched) * 1000}
        logger.info("Second-chance search: %d queries, %d passages, pool %d, rewrite %.0f ms, search %.0f ms, "
                    "rerank %.0f ms", len(variants), len(passages), len(pool), *stages.values())
        return {"documents": documents, "attempt": 2, "widened": True, "variants": variants,
                "timings": {"widen": ms, **stages}}

    def route_widened(state: QueryState) -> str:
        if state.get("widened"):
            return GENERATE_NODE
        # The rewrite failed: the first "couldn't find" stands (or, after the score cutoff, a reply).
        return FINISH_NODE if state.get("draft") else REPLY_NODE

    async def finish(state: QueryState, config: RunnableConfig) -> dict:
        docs, answer = state["documents"], state["answer"]
        await record(config, state["question"], is_question=True)
        return {
            "answer": answer,
            # The passages ride along with the answer so a reopened conversation can show them.
            # additional_kwargs under this key is never sent back to the model.
            "messages": [HumanMessage(state["question"]),
                         AIMessage(state["draft"], additional_kwargs={"sources": source_list(docs, answer.cited)})],
        }

    async def reply(state: QueryState, config: RunnableConfig) -> dict:
        kind = state.get("kind", "question")
        if kind == "social":
            text = state.get("reply") or SOCIAL_FALLBACK
        elif kind == "off_topic":
            text = OFF_TOPIC
        else:  # a question whose passages scored too low
            kind, text = "not_found", NOT_FOUND
        await record(config, state["question"], is_question=kind == "not_found")
        return {
            "kind": kind,
            "answer": Answer(text, []),
            "documents": [],
            "messages": [HumanMessage(state["question"]),
                         AIMessage(text, additional_kwargs={"sources": [], "kind": kind})],
            "timings": {"generation": 0.0},
        }

    graph = StateGraph(QueryState)
    graph.add_node("transcribe", transcribe)
    graph.add_node(UNDERSTAND_NODE, understand)
    graph.add_node("rerank", rerank)
    graph.add_node(GENERATE_NODE, generate)
    graph.add_node(WIDEN_NODE, widen_search)
    graph.add_node(FINISH_NODE, finish)
    graph.add_node(REPLY_NODE, reply)
    graph.add_conditional_edges(START, route_input, ["transcribe", UNDERSTAND_NODE])
    graph.add_edge("transcribe", UNDERSTAND_NODE)
    graph.add_conditional_edges(UNDERSTAND_NODE, route_message, ["rerank", REPLY_NODE])
    graph.add_conditional_edges("rerank", route_passages, [GENERATE_NODE, WIDEN_NODE, REPLY_NODE])
    graph.add_conditional_edges(GENERATE_NODE, route_answer, [WIDEN_NODE, FINISH_NODE])
    graph.add_conditional_edges(WIDEN_NODE, route_widened, [GENERATE_NODE, FINISH_NODE, REPLY_NODE])
    graph.add_edge(FINISH_NODE, END)
    graph.add_edge(REPLY_NODE, END)
    return graph.compile(checkpointer=checkpointer)
