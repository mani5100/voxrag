"""Cross-encoder reranking as a LangChain document compressor.

LangChain's CrossEncoderReranker scores only `page_content` and discards the scores; this one
scores the section path + text (what was embedded) and keeps each score in
`metadata["rerank_score"]`, which the API returns with the sources.

`rerank_best` scores passages against several queries at once (the second-chance search): each
passage keeps its best score over the queries, so a passage found by a better-worded query isn't
thrown away for not matching the user's own wording.
"""

import asyncio
from collections.abc import Sequence

from langchain_core.callbacks import Callbacks
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from pydantic import ConfigDict, PrivateAttr
from sentence_transformers import CrossEncoder

from app.chunking.splitter import embed_text


class CrossEncoderCompressor(BaseDocumentCompressor):
    """Scores (query, chunk) pairs with a local cross-encoder; keeps the `top_n` best, best first."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str
    top_n: int = 3
    _model: CrossEncoder = PrivateAttr()

    def __init__(self, **data):
        super().__init__(**data)
        self._model = CrossEncoder(self.model_name)

    def compress_documents(self, documents: Sequence[Document], query: str,
                           callbacks: Callbacks | None = None) -> Sequence[Document]:
        if not documents:
            return []
        scores = self._model.predict([(query, embed_text(d)) for d in documents], show_progress_bar=False)
        for doc, score in zip(documents, scores):
            doc.metadata["rerank_score"] = float(score)
        ranked = sorted(documents, key=lambda d: d.metadata["rerank_score"], reverse=True)
        return ranked[: self.top_n]

    async def acompress_documents(self, documents: Sequence[Document], query: str,
                                  callbacks: Callbacks | None = None) -> Sequence[Document]:
        # predict() is CPU-bound; keep it off the event loop.
        return await asyncio.to_thread(self.compress_documents, documents, query, callbacks)

    def rerank_best(self, documents: Sequence[Document], queries: Sequence[str], top_n: int,
                    known: Sequence[float | None] | None = None) -> list[Document]:
        """Every (query, passage) pair in one batch; each passage keeps its best score.
        `known[i]`: passage i's score for queries[0] if already computed (not scored again)."""
        if not documents or not queries:
            return []
        known = list(known) if known is not None else [None] * len(documents)
        pairs, owners = [], []
        for i, doc in enumerate(documents):
            text = embed_text(doc)
            for j, query in enumerate(queries):
                if j == 0 and known[i] is not None:
                    continue
                pairs.append((query, text))
                owners.append(i)
        best = [k if k is not None else float("-inf") for k in known]
        if pairs:
            for i, score in zip(owners, self._model.predict(pairs, show_progress_bar=False)):
                best[i] = max(best[i], float(score))
        for doc, score in zip(documents, best):
            doc.metadata["rerank_score"] = score
        return sorted(documents, key=lambda d: d.metadata["rerank_score"], reverse=True)[:top_n]

    async def arerank_best(self, documents: Sequence[Document], queries: Sequence[str], top_n: int,
                           known: Sequence[float | None] | None = None) -> list[Document]:
        return await asyncio.to_thread(self.rerank_best, documents, queries, top_n, known)


async def best_over_queries(reranker: BaseDocumentCompressor, documents: Sequence[Document],
                            queries: Sequence[str], top_n: int,
                            known: Sequence[float | None] | None = None) -> list[Document]:
    """The `top_n` passages by their best rerank score over `queries`. Uses one batch with the
    cross-encoder (skipping the scores for queries[0] given in `known`); other compressors (e.g.
    test stubs) are asked once per query."""
    if isinstance(reranker, CrossEncoderCompressor):
        return await reranker.arerank_best(documents, queries, top_n, known)
    best: dict[int, float] = {}
    order: dict[int, int] = {}
    for q in queries:
        for rank, doc in enumerate(await reranker.acompress_documents(list(documents), q)):
            score = doc.metadata.get("rerank_score", -float(rank))
            if id(doc) not in best or score > best[id(doc)]:
                best[id(doc)] = score
            order.setdefault(id(doc), len(order))
    ranked = sorted((d for d in documents if id(d) in best), key=lambda d: (-best[id(d)], order[id(d)]))
    for doc in ranked:
        doc.metadata["rerank_score"] = best[id(doc)]
    return ranked[:top_n]
