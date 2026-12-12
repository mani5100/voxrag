"""Check the guardrail with the real model, and measure rerank scores for the optional
"couldn't find" threshold.

    cd services/rag
    uv run python -m scripts.eval_guardrail            # both parts
    uv run python -m scripts.eval_guardrail --guard    # only the guardrail
    uv run python -m scripts.eval_guardrail --scores   # only the rerank scores

Guardrail: every message in eval_guardrail.json, plus the questions of eval_questions.json (all
expected "question"), goes through the guard chain as the app builds it. Reports accuracy per
kind, every mistake, and the guard's speed. The number that matters most is questions wrongly
blocked: a blocked question is worse than a greeting answered stiffly. Costs well under a cent.

Rerank scores: the best reranked score for each answerable question (eval_questions.json)
against questions the handbook can't answer (eval_guardrail.json "unanswerable"), searched in
the existing documents collection (read only; shared documents). Suggests MIN_RERANK_SCORE when
the two groups don't overlap.
"""

import argparse
import asyncio
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import OpenAIEmbeddings

from app.config import get_settings
from app.core.generator import chat_model, guard_chain
from app.core.reranker import CrossEncoderCompressor
from app.core.vectorstore import HybridQdrantStore, visible_to

HERE = Path(__file__).resolve().parent
KINDS = ("question", "social", "off_topic")


def load() -> tuple[list[dict], list[str], list[str]]:
    data = json.loads((HERE / "eval_guardrail.json").read_text())
    answerable = [q["q"] for q in json.loads((HERE / "eval_questions.json").read_text())["questions"]]
    messages = data["messages"] + [{"text": q, "kind": "question"} for q in answerable]
    return messages, answerable, data["unanswerable"]


def history(pairs: list[list[str]]) -> list:
    out = []
    for user, assistant in pairs:
        out += [HumanMessage(user), AIMessage(assistant)]
    return out


async def eval_guard(messages: list[dict]) -> None:
    s = get_settings()
    guard = guard_chain(chat_model(s.llm_model, 0.0, s.guard_max_tokens, s.openai_max_retries, s.openai_api_key))
    limit = asyncio.Semaphore(8)

    async def run(message: dict) -> tuple[dict, str, str, float]:
        async with limit:
            start = time.perf_counter()
            decision = await guard.ainvoke({"history": history(message.get("history", [])), "question": message["text"]})
            return message, decision.kind, decision.reply, (time.perf_counter() - start) * 1000

    results = await asyncio.gather(*(run(m) for m in messages))
    print(f"Guardrail ({s.llm_model}), {len(results)} messages\n")
    for kind in KINDS:
        rows = [r for r in results if r[0]["kind"] == kind]
        right = sum(r[1] == kind for r in rows)
        print(f"  {kind:<10} {right}/{len(rows)} right")
    blocked = [r for r in results if r[0]["kind"] == "question" and r[1] != "question"]
    print(f"\n  Questions wrongly blocked: {len(blocked)} (target 0)")
    confusion = Counter((r[0]["kind"], r[1]) for r in results)
    print("  Expected -> got: " + ", ".join(f"{e}->{g} {n}" for (e, g), n in sorted(confusion.items()) if e != g))

    mistakes = [r for r in results if r[0]["kind"] != r[1]]
    if mistakes:
        print("\n  Mistakes:")
        for message, got, _, _ in mistakes:
            context = " (with history)" if message.get("history") else ""
            print(f"    expected {message['kind']:<9} got {got:<9} {message['text']!r}{context}")
    print("\n  Social replies:")
    for message, got, reply, _ in results:
        if got == "social":
            print(f"    {message['text']!r} -> {reply!r}")

    ms = sorted(r[3] for r in results)
    print(f"\n  Speed: median {statistics.median(ms):.0f} ms, p90 {ms[int(len(ms) * 0.9) - 1]:.0f} ms, "
          f"max {ms[-1]:.0f} ms (8 at a time)\n")


async def eval_scores(answerable: list[str], unanswerable: list[str]) -> None:
    s = get_settings()
    embeddings = OpenAIEmbeddings(model=s.embedding_model, dimensions=s.embedding_dim, chunk_size=s.embedding_batch_size,
                                  max_retries=s.openai_max_retries, api_key=s.openai_api_key)
    store = HybridQdrantStore(embeddings, s.qdrant_url, s.qdrant_api_key, s.qdrant_collection, s.embedding_dim,
                              s.embedding_model)
    retriever = store.as_retriever(search_kwargs={"k": s.retrieval_top_k, "mode": s.retrieval_mode,
                                                  "prefetch": s.retrieval_prefetch})
    reranker = CrossEncoderCompressor(model_name=s.reranker_model, top_n=s.rerank_top_n)
    # An account that owns nothing: it sees exactly the shared documents.
    shared_only = visible_to("eval-guardrail")

    async def best(question: str) -> float:
        candidates = await retriever.ainvoke(question, filter=shared_only)
        ranked = await reranker.acompress_documents(candidates, question)
        return max((d.metadata["rerank_score"] for d in ranked), default=float("-inf"))

    good = [(await best(q), q) for q in answerable]
    bad = [(await best(q), q) for q in unanswerable]
    print(f"Best rerank score per question ({s.reranker_model}), shared documents in '{s.qdrant_collection}'\n")
    print("  Answerable (lowest first):")
    for score, q in sorted(good)[:8]:
        print(f"    {score:7.2f}  {q}")
    print(f"    ... {len(good)} in all, highest {max(good)[0]:.2f}")
    print("\n  Unanswerable (highest first):")
    for score, q in sorted(bad, reverse=True)[:8]:
        print(f"    {score:7.2f}  {q}")
    print(f"    ... {len(bad)} in all, lowest {min(bad)[0]:.2f}")

    low_good, high_bad = min(good)[0], max(bad)[0]
    if high_bad < low_good:
        print(f"\n  No overlap: a threshold between {high_bad:.2f} and {low_good:.2f} separates them; "
              f"MIN_RERANK_SCORE={(high_bad + low_good) / 2:.1f} would be the midpoint.")
    else:
        lost = sum(score <= high_bad for score, _ in good)
        caught = sum(score < low_good for score, _ in bad)
        print(f"\n  Overlap: {lost} answerable question(s) score at or below the highest unanswerable one "
              f"({high_bad:.2f}). A threshold at the lowest answerable score ({low_good:.2f}) would catch "
              f"{caught}/{len(bad)} unanswerable questions without losing an answerable one.")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard", action="store_true", help="only the guardrail")
    parser.add_argument("--scores", action="store_true", help="only the rerank scores")
    args = parser.parse_args()
    messages, answerable, unanswerable = load()
    if not args.scores:
        await eval_guard(messages)
    if not args.guard:
        await eval_scores(answerable, unanswerable)


if __name__ == "__main__":
    asyncio.run(main())
