"""Cross-encoder reranking as a LangChain document compressor.

LangChain's CrossEncoderReranker scores only `page_content` and discards the scores; this one
scores the section path + text (what was embedded) and keeps each score in
`metadata["rerank_score"]`, which the API returns with the sources.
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
