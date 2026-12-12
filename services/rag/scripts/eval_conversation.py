"""Evaluate conversation memory: do follow-ups find the right passages once rewritten?

Indexes the test document into a throwaway Qdrant collection, then plays each conversation in
eval_conversations.json through the query graph (in-memory checkpointer, one thread each). For
every follow-up it compares retrieval with the rewritten standalone question against retrieval
with the raw follow-up text (what happened before memory), and checks the answer.

Run from services/rag:  uv run python -m scripts.eval_conversation
Costs: one embedding call for the document plus a few gpt-4o-mini calls per turn (cents).
"""

import argparse
import asyncio
import json
import statistics
import uuid
from pathlib import Path

from langchain_openai import OpenAIEmbeddings
from langgraph.checkpoint.memory import InMemorySaver

from app.chunking.splitter import MarkdownSectionSplitter
from app.config import get_settings
from app.core.generator import answer_chain, chat_model, condense_chain
from app.core.reranker import CrossEncoderCompressor
from app.core.vectorstore import HybridQdrantStore
from app.graphs.ingestion import build_ingestion_graph
from app.graphs.query import build_query_graph, thread_config
from scripts.eval_generation import checks
from scripts.eval_retrieval import first_hit

HERE = Path(__file__).resolve().parent


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conversations", type=Path, default=HERE / "eval_conversations.json")
    args = parser.parse_args()
    s = get_settings()
    spec = json.loads(args.conversations.read_text())
    document = (args.conversations.parent / spec["document"]).resolve()

    embeddings = OpenAIEmbeddings(model=s.embedding_model, dimensions=s.embedding_dim, chunk_size=s.embedding_batch_size,
                                  max_retries=s.openai_max_retries, api_key=s.openai_api_key)
    collection = f"evalconv_{uuid.uuid4().hex[:8]}"
    store = HybridQdrantStore(embeddings, s.qdrant_url, s.qdrant_api_key, collection, s.embedding_dim, s.embedding_model)
    try:
        await store.ensure_collection()
        splitter = MarkdownSectionSplitter(s.chunk_size, s.chunk_overlap, s.chunk_min_tokens)
        await build_ingestion_graph(store, splitter, s.embedding_model).ainvoke(
            {"filename": document.name, "data": document.read_bytes(), "owner": "shared"})
        retriever = store.as_retriever(search_kwargs={"k": s.retrieval_top_k, "mode": s.retrieval_mode,
                                                      "prefetch": s.retrieval_prefetch})
        reranker = CrossEncoderCompressor(model_name=s.reranker_model, top_n=s.rerank_top_n)
        llm = chat_model(s.llm_model, s.llm_temperature, s.llm_max_tokens, s.openai_max_retries, s.openai_api_key)
        condense_llm = chat_model(s.llm_model, 0.0, s.condense_max_tokens, s.openai_max_retries, s.openai_api_key)
        graph = build_query_graph(retriever, reranker, answer_chain(llm), condense_chain(condense_llm),
                                  s.retrieval_mode, InMemorySaver(), s.history_max_tokens)

        rewritten_hits, raw_hits, rewrite_ms, totals = [], [], [], {}
        for conversation in spec["conversations"]:
            thread = thread_config("eval", uuid.uuid4().hex)
            for turn_no, turn in enumerate(conversation):
                pages = set(turn["pages"])
                state = await graph.ainvoke({"question": turn["q"], "timings": {}}, thread, durability="exit")
                answer = state["answer"]
                line = f"{'  ' if turn_no else ''}Q: {turn['q']}"
                if turn_no:
                    # Retrieval for the raw follow-up text, as without memory.
                    raw = list(await reranker.acompress_documents(await retriever.ainvoke(turn["q"]), turn["q"]))
                    hit, raw_hit = first_hit(state["documents"], pages) is not None, first_hit(raw, pages) is not None
                    rewritten_hits.append(hit)
                    raw_hits.append(raw_hit)
                    rewrite_ms.append(state["timings"]["rewrite"])
                    line += (f"\n     -> {state['search_query']}\n     top-3 hit: rewritten {'yes' if hit else 'NO'},"
                             f" raw {'yes' if raw_hit else 'no'}")
                result = checks(answer.text, None, answer.cited)
                for name, ok in result.items():
                    passed, seen = totals.get(name, (0, 0))
                    totals[name] = (passed + ok, seen + 1)
                failed = [k for k, ok in result.items() if not ok]
                print(f"{line}\n{'  ' if turn_no else ''}A: {answer.text}" + (f"  [FAILED: {', '.join(failed)}]" if failed else ""))
            print()

        n = len(rewritten_hits)
        print(f"Follow-ups: {n}")
        print(f"| retrieval for follow-ups | top-3 hit |\n|---|---|")
        print(f"| raw follow-up text (no memory) | {sum(raw_hits)}/{n} |")
        print(f"| rewritten standalone question | {sum(rewritten_hits)}/{n} |")
        print(f"\nRewrite latency: median {statistics.median(rewrite_ms):.0f} ms, max {max(rewrite_ms):.0f} ms")
        print("Answer checks, all turns: " + ", ".join(f"{k} {p}/{t}" for k, (p, t) in totals.items()))
    finally:
        await store.client.delete_collection(collection)
        await store.close()
        print(f"\nDeleted {collection}")


if __name__ == "__main__":
    asyncio.run(main())
