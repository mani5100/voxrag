"""Compare retrieval modes on a labeled question set, before and after reranking.

    cd services/rag
    uv run python -m scripts.eval_retrieval
    uv run python -m scripts.eval_retrieval --questions scripts/eval_questions.json --top-k 30

Ingests the set's document into a throwaway Qdrant collection (deleted at the end, the real
collection is never touched), then for each mode (dense, sparse, hybrid) reports:
    hit@k   share of questions with a correct chunk in the first k candidates (before reranking)
    MRR     mean of 1/rank of the first correct candidate (before reranking)
    rr@n    hit@n after the cross-encoder reranks the candidates: what the LLM actually gets
plus median search and rerank latency. A chunk is correct when its pages overlap the labeled pages.
Costs: one embedding call for the document plus one per question (fractions of a cent).
"""

import argparse
import asyncio
import json
import statistics
import time
import uuid
from pathlib import Path

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.chunking.splitter import MarkdownSectionSplitter
from app.config import get_settings
from app.core.reranker import CrossEncoderCompressor
from app.core.vectorstore import SEARCH_MODES, HybridQdrantStore
from app.graphs.ingestion import build_ingestion_graph

HERE = Path(__file__).resolve().parent


def is_hit(chunk: Document, pages: set[int]) -> bool:
    start, end = chunk.metadata.get("page_start"), chunk.metadata.get("page_end")
    return start is not None and any(start <= p <= end for p in pages)


def first_hit(chunks: list[Document], pages: set[int]) -> int | None:
    return next((i for i, c in enumerate(chunks, 1) if is_hit(c, pages)), None)


async def main() -> None:
    settings = get_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=HERE / "eval_questions.json")
    ap.add_argument("--top-k", type=int, default=settings.retrieval_top_k, help="candidates per query")
    ap.add_argument("--top-n", type=int, default=settings.rerank_top_n, help="kept after reranking")
    ap.add_argument("--prefetch", type=int, default=settings.retrieval_prefetch)
    args = ap.parse_args()

    spec = json.loads(args.questions.read_text())
    document = (args.questions.parent / spec["document"]).resolve()
    questions = spec["questions"]
    ks = sorted({k for k in (1, 3, 5, 10, args.top_k) if k <= args.top_k})

    embeddings = OpenAIEmbeddings(model=settings.embedding_model, dimensions=settings.embedding_dim,
                                  chunk_size=settings.embedding_batch_size, max_retries=settings.openai_max_retries,
                                  api_key=settings.openai_api_key)
    collection = f"eval_{uuid.uuid4().hex[:8]}"
    store = HybridQdrantStore(embeddings, settings.qdrant_url, settings.qdrant_api_key, collection,
                              settings.embedding_dim, settings.embedding_model)
    reranker = CrossEncoderCompressor(model_name=settings.reranker_model, top_n=args.top_n)
    try:
        await store.ensure_collection()
        splitter = MarkdownSectionSplitter(settings.chunk_size, settings.chunk_overlap, settings.chunk_min_tokens)
        ingest = build_ingestion_graph(store, splitter, settings.embedding_model)
        result = await ingest.ainvoke({"filename": document.name, "data": document.read_bytes(), "owner": "shared"})
        print(f"{document.name}: {len(result['chunks'])} chunks in throwaway collection {collection}")
        print(f"{len(questions)} questions; {args.top_k} candidates, top {args.top_n} kept after reranking\n")

        rows, misses = [], {}
        for mode in SEARCH_MODES:
            ranks, reranked_hits, search_ms, rerank_ms = [], [], [], []
            for q in questions:
                pages = set(q["pages"])
                t0 = time.perf_counter()
                candidates = await store.asimilarity_search(q["q"], k=args.top_k, mode=mode, prefetch=args.prefetch)
                t1 = time.perf_counter()
                reranked = await reranker.acompress_documents(candidates, q["q"])
                t2 = time.perf_counter()
                ranks.append(first_hit(candidates, pages))
                reranked_hits.append(first_hit(reranked[: args.top_n], pages) is not None)
                search_ms.append((t1 - t0) * 1000)
                rerank_ms.append((t2 - t1) * 1000)
                if not reranked_hits[-1]:
                    misses.setdefault(mode, []).append(q["q"])
            n = len(questions)
            rows.append({
                "mode": mode,
                **{f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n for k in ks},
                "MRR": sum(1 / r for r in ranks if r) / n,
                f"rr@{args.top_n}": sum(reranked_hits) / n,
                "search ms": statistics.median(search_ms),
                "rerank ms": statistics.median(rerank_ms),
            })

        headers = list(rows[0])
        print("| " + " | ".join(headers) + " |")
        print("|" + "---|" * len(headers))
        for row in rows:
            cells = [row["mode"]] + [f"{v:.0f}" if "ms" in h else f"{v:.2f}" for h, v in list(row.items())[1:]]
            print("| " + " | ".join(cells) + " |")
        print("\n(search ms includes the query embedding call, except in sparse mode; rerank ms is for all candidates on CPU)")
        for mode, qs in misses.items():
            print(f"\nMissed after reranking ({mode}): " + "; ".join(qs))
    finally:
        await store.client.delete_collection(collection)
        await store.close()
        print(f"\nDeleted {collection}")


if __name__ == "__main__":
    asyncio.run(main())
