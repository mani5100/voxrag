"""Question answering as a LangGraph graph, with conversation memory. Text or audio in.

    START -(audio)-> transcribe -> condense_question -> retrieve -> rerank -> generate -> END
          -(text)-------------> condense_question ...

- transcribe (audio only): speech-to-text; the transcript becomes the question, and from then on
  a spoken turn is handled exactly like a typed one (it is saved as the user's message, and text
  and voice turns can share a conversation). No speech -> NoSpeechError, nothing saved.

- condense_question: on a follow-up, rewrites the message into a standalone question using the
  earlier turns ("and during probation?" -> a full question). First turn: used as is, no LLM call.
- retrieve: hybrid search through the store's LangChain retriever (OpenAI embedding + BM25,
  fused with RRF in Qdrant) for the standalone question; `top_k` candidates, only from the
  asking user's own and the shared documents (`user_id` in the run config; required).
- rerank: cross-encoder over section + text; the `top_n` best go to the LLM.
- generate: answer prompt (with the recent turns) | ChatOpenAI; citation markers stripped into
  `cited`, text tidied; the question and the model's reply are appended to `messages`. The
  reply is saved with its [n] markers: with marker-free answers in the history the model stops
  citing on later turns. Strip them for display (`display_text`).

Memory: compiled with a checkpointer, run with `thread_config(user_id, thread_id)`: the checkpoint
is saved under the user's own thread (see app/core/conversations.py), so a user only ever
continues or reads their own conversations, and searches only their own and shared documents.
After the answer, `generate` also records the turn in the conversation index (for listing
conversations; see app/core/conversations.py). A failed turn is not recorded.
Only messages, question, search_query and timings are saved; the answer message carries the
passages it was based on (additional_kwargs["sources"], with `cited` flags) so the conversation
can be shown again with them. Candidates and the answer object are per-turn (UntrackedValue),
returned by ainvoke but never written to the checkpoint. Run with
durability="exit": one write per turn, and a turn that fails writes nothing.

Streaming: run with `astream(stream_mode=["updates", "messages"])`; only the `generate` node's
tokens are the answer (the condense LLM's tokens come from another node, see `/query/stream`).
"""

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
from app.core.generator import Answer, build_context, display_text, recent_history, source_list, to_answer  # noqa: F401
from app.core.transcriber import AudioInput, OpenAITranscriber, Transcript
from app.core.vectorstore import visible_to

logger = logging.getLogger(__name__)

GENERATE_NODE = "generate"


class QueryState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # the conversation: question/answer pairs
    question: str  # the user's latest message, as sent
    search_query: str  # standalone version of it: what is searched and answered
    timings: Annotated[dict, operator.or_]  # ms per stage, merged across nodes
    # Per turn only, never checkpointed:
    audio: Annotated[AudioInput | None, UntrackedValue(AudioInput)]  # a spoken question
    transcription: Annotated[Transcript | None, UntrackedValue(Transcript)]
    candidates: Annotated[list[Document], UntrackedValue(list)]  # after hybrid search
    documents: Annotated[list[Document], UntrackedValue(list)]  # after reranking, in passage order
    answer: Annotated[Answer, UntrackedValue(Answer)]


def thread_config(user_id: str, thread_id: str) -> dict:
    """Run config for one user's conversation `thread_id` (the id the client uses). The user
    decides where the conversation is saved and which documents are searched."""
    return {"configurable": {"thread_id": checkpoint_thread(user_id, thread_id),
                             "user_id": user_id, "conversation_id": thread_id}}


def build_query_graph(retriever: BaseRetriever, reranker: BaseDocumentCompressor, chain: Runnable,
                      condense: Runnable, mode: str, checkpointer: BaseCheckpointSaver | None,
                      history_max_tokens: int = 1500, transcriber: OpenAITranscriber | None = None,
                      conversations: ConversationIndex | None = None):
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
        return "transcribe" if state.get("audio") is not None else "condense_question"

    async def condense_question(state: QueryState) -> dict:
        history = recent_history(state.get("messages", []), history_max_tokens)
        if not history:
            return {"search_query": state["question"], "timings": {"rewrite": 0.0}}
        start = time.perf_counter()
        rewritten = (await condense.ainvoke({"history": history, "question": state["question"]})).strip()
        ms = (time.perf_counter() - start) * 1000
        logger.info("Follow-up rewritten in %.0f ms", ms)
        return {"search_query": rewritten or state["question"], "timings": {"rewrite": ms}}

    async def retrieve(state: QueryState, config: RunnableConfig) -> dict:
        user_id = config.get("configurable", {}).get("user_id")
        if not user_id:  # never search without the owner filter
            raise RuntimeError("No user in the run config: refusing to search everyone's documents")
        start = time.perf_counter()
        candidates = await retriever.ainvoke(state["search_query"], filter=visible_to(user_id))
        return {"candidates": candidates, "timings": {"search": (time.perf_counter() - start) * 1000}}

    async def rerank(state: QueryState) -> dict:
        start = time.perf_counter()
        documents = list(await reranker.acompress_documents(state["candidates"], state["search_query"]))
        ms = (time.perf_counter() - start) * 1000
        logger.info("Retrieval (%s): search %.0f ms for %d candidates, rerank %.0f ms",
                    mode, state["timings"]["search"], len(state["candidates"]), ms)
        return {"documents": documents, "timings": {"rerank": ms}}

    async def generate(state: QueryState, config: RunnableConfig) -> dict:
        start = time.perf_counter()
        docs = state["documents"]
        message = await chain.ainvoke({
            "history": recent_history(state.get("messages", []), history_max_tokens),
            "context": build_context(docs),
            "question": state["search_query"],
        })
        answer = to_answer(message, len(docs))
        configurable = config.get("configurable", {})
        user_id, thread_id = configurable.get("user_id"), configurable.get("conversation_id")
        if conversations is not None and user_id and thread_id:
            try:
                await conversations.record_turn(user_id, thread_id, state["question"])
            except Exception:  # the answer matters more than the history sidebar
                logger.exception("Could not record the turn in the conversation index")
        return {
            "answer": answer,
            # The passages ride along with the answer so a reopened conversation can show them.
            # additional_kwargs under this key is never sent back to the model.
            "messages": [HumanMessage(state["question"]),
                         AIMessage(message.text or answer.text,
                                   additional_kwargs={"sources": source_list(docs, answer.cited)})],
            "timings": {"generation": (time.perf_counter() - start) * 1000},
        }

    graph = StateGraph(QueryState)
    graph.add_node("transcribe", transcribe)
    graph.add_node("condense_question", condense_question)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rerank", rerank)
    graph.add_node(GENERATE_NODE, generate)
    graph.add_conditional_edges(START, route_input, ["transcribe", "condense_question"])
    graph.add_edge("transcribe", "condense_question")
    graph.add_edge("condense_question", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", GENERATE_NODE)
    graph.add_edge(GENERATE_NODE, END)
    return graph.compile(checkpointer=checkpointer)
