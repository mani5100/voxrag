"""Measure the second-chance search with the real models, through the real query graph.

    cd services/rag
    uv run python -m scripts.eval_widen

Three sets, each question asked once in a fresh conversation (guardrail off, shared documents
only, the existing collection read only; nothing is saved):
- eval_questions.json: the handbook questions as written (the first search should find them);
- eval_casual_questions.json: the same questions as people casually say them, without the
  document's words (where the first search misses);
- eval_guardrail.json "unanswerable": questions the documents can't answer (must stay
  "couldn't find": the second try must not make answers up).

For each: right passage in the top passages and answered, after the first try and in the end;
rescued (first "couldn't find" -> answered with the right passage) and made worse; and how long
the second try takes, stage by stage. Costs about a cent.
"""

import asyncio
import json
import statistics
import time
from pathlib import Path

from langchain_openai import OpenAIEmbeddings
from langgraph.checkpoint.memory import InMemorySaver

from app.config import get_settings
from app.core.generator import answer_chain, chat_model, condense_chain, is_not_found, multi_query_chain
from app.core.reranker import CrossEncoderCompressor
from app.core.vectorstore import HybridQdrantStore
from app.graphs.query import FINISH_NODE, GENERATE_NODE, WIDEN_NODE, build_query_graph, thread_config

HERE = Path(__file__).resolve().parent
USER = "eval-widen"  # owns nothing: sees only the shared documents


def build_graph():
    s = get_settings()
    embeddings = OpenAIEmbeddings(model=s.embedding_model, dimensions=s.embedding_dim, api_key=s.openai_api_key)
    store = HybridQdrantStore(embeddings, s.qdrant_url, s.qdrant_api_key, s.qdrant_collection, s.embedding_dim,
                              s.embedding_model)
    retriever = store.as_retriever(search_kwargs={"k": s.retrieval_top_k, "mode": s.retrieval_mode,
                                                  "prefetch": s.retrieval_prefetch})
    llm = chat_model(s.llm_model, s.llm_temperature, s.llm_max_tokens, s.openai_max_retries, s.openai_api_key)
    condense = chat_model(s.llm_model, 0.0, s.condense_max_tokens, s.openai_max_retries, s.openai_api_key)
    widen = multi_query_chain(chat_model(s.llm_model, 0.3, s.widen_max_tokens, 1, s.openai_api_key), s.widen_queries)
    reranker = CrossEncoderCompressor(model_name=s.reranker_model, top_n=s.rerank_top_n)
    return build_query_graph(retriever, reranker, answer_chain(llm), condense_chain(condense), s.retrieval_mode,
                             InMemorySaver(), s.history_max_tokens, widen=widen, widen_pool=s.widen_pool)


def hit(documents, pages) -> bool:
    for d in documents:
        start = d.metadata.get("page_start")
        if start is not None and any(start <= p <= (d.metadata.get("page_end") or start) for p in pages):
            return True
    return False


async def run(graph, n: int, question: str) -> dict:
    """One question; the first try and the end result, from the graph's updates."""
    row = {"q": question, "widened": False}
    start = time.perf_counter()
    async for update in graph.astream({"question": question, "timings": {}}, thread_config(USER, f"q{n}"),
                                      stream_mode="updates", durability="exit"):
        if "rerank" in update:
            row["docs1"] = update["rerank"]["documents"]
        if GENERATE_NODE in update and "answer1" not in row:
            row["answer1"] = update[GENERATE_NODE]["answer"].text
            row["first_s"] = time.perf_counter() - start
        if WIDEN_NODE in update:
            row["widened"] = update[WIDEN_NODE].get("widened", False)
            row["variants"] = update[WIDEN_NODE].get("variants", [])
            row["docs2"] = update[WIDEN_NODE].get("documents")
            row["stages"] = update[WIDEN_NODE]["timings"]
        if FINISH_NODE in update:
            row["answer"] = update[FINISH_NODE]["answer"].text
    row["total_s"] = time.perf_counter() - start
    row["docs"] = row.get("docs2") or row["docs1"]
    return row


def report_answerable(name: str, items: list[dict], rows: list[dict]) -> None:
    n = len(rows)
    print(f"\n{name} ({n})")
    hit1 = sum(hit(r["docs1"], i["pages"]) for i, r in zip(items, rows))
    ans1 = sum(not is_not_found(r["answer1"]) for r in rows)
    hit2 = sum(hit(r["docs"], i["pages"]) for i, r in zip(items, rows))
    ans2 = sum(not is_not_found(r["answer"]) for r in rows)
    print(f"  first try: right passage {hit1}/{n}, answered {ans1}/{n}")
    print(f"  in the end: right passage {hit2}/{n}, answered {ans2}/{n}  (second try ran {sum(r['widened'] for r in rows)}x)")
    rescued = worse = 0
    for i, r in zip(items, rows):
        if not r["widened"]:
            continue
        good = hit(r["docs"], i["pages"]) and not is_not_found(r["answer"])
        rescued += good
        worse += hit(r["docs1"], i["pages"]) and not hit(r["docs"], i["pages"])
        print(f"   {'rescued' if good else 'missed '}: {r['q']}\n            queries: {r['variants']}"
              f"\n            answer: {r['answer'][:120]}")
    print(f"  rescued {rescued}, made worse {worse}")


async def main() -> None:
    graph = build_graph()
    answerable = json.loads((HERE / "eval_questions.json").read_text())["questions"]
    casual = json.loads((HERE / "eval_casual_questions.json").read_text())["questions"]
    unanswerable = json.loads((HERE / "eval_guardrail.json").read_text())["unanswerable"]
    sets = {"original": [i["q"] for i in answerable], "casual": [i["q"] for i in casual], "unanswerable": unanswerable}
    results, n = {}, 0
    await run(graph, -1, "warm up")  # load the reranker and open connections before timing
    for name, questions in sets.items():
        results[name] = []
        for q in questions:  # one at a time, so the timings are what one user would wait
            results[name].append(await run(graph, n, q))
            n += 1

    report_answerable("AS WRITTEN (eval_questions.json)", answerable, results["original"])
    report_answerable("CASUAL WORDING (eval_casual_questions.json)", casual, results["casual"])
    bad = results["unanswerable"]
    print(f"\nUNANSWERABLE ({len(bad)})\n  still \"couldn't find\" in the end: "
          f"{sum(is_not_found(r['answer']) for r in bad)}/{len(bad)}")
    for r in bad:
        if not is_not_found(r["answer"]):
            print(f"   ! answered: {r['q']} -> {r['answer'][:140]}")

    rows = [r for rs in results.values() for r in rs]
    widened = [r for r in rows if r["widened"]]
    plain = [r["total_s"] for r in rows if "variants" not in r]

    def stat(xs):
        xs = sorted(xs)
        return f"median {statistics.median(xs):.2f}s, p90 {xs[int(0.9 * (len(xs) - 1))]:.2f}s" if xs else "-"

    print(f"\nTIME  answered on the first try: {stat(plain)} (n={len(plain)})")
    print(f"      with the second try: {stat([r['total_s'] for r in widened])} (n={len(widened)}), "
          f"of which the second try {stat([r['total_s'] - r['first_s'] for r in widened])}")
    for stage in ("widen_rewrite", "widen_search", "widen_rerank"):
        print(f"        {stage[6:]:8} {stat([r['stages'][stage] / 1000 for r in widened])}")


if __name__ == "__main__":
    asyncio.run(main())
