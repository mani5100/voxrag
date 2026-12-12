"""Hybrid Qdrant store as a LangChain VectorStore.

LangChain's own QdrantVectorStore can't do what this service needs (separate candidate counts per
side before fusion, BM25 computed by Qdrant, a flat payload), so this is our own VectorStore.
It plugs into LangChain like any store (`aadd_documents`, `asimilarity_search(_with_score)`,
`as_retriever()`), and adds the collection management the service needs (layout and
embedding-model checks, lookups by hash / filename, deletes, listing).

Async only: Qdrant is reached with AsyncQdrantClient, so use the `a*` methods (LangChain
retrievers and LangGraph call those under `ainvoke`).
"""

import logging
import uuid
from collections.abc import Iterable
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from qdrant_client import AsyncQdrantClient, models

from app.chunking.splitter import embed_text

logger = logging.getLogger(__name__)

# Point ids are derived from (document_id, chunk_index), so writing a chunk twice overwrites it.
_POINT_NAMESPACE = uuid.UUID("6f1c2d4e-8a7b-4c3d-9e5f-0a1b2c3d4e5f")
UPSERT_BATCH = 128  # points per request: stays far below Qdrant's 32 MB request limit
KEYWORD_INDEXES = ("document_id", "source", "sha256")

# Named vectors: OpenAI embeddings for meaning, BM25 for exact words. Qdrant computes the BM25
# sparse vectors itself from text (server-side inference) and keeps IDF up to date.
DENSE = "dense"
SPARSE = "bm25"
BM25_MODEL = "qdrant/bm25"
SEARCH_MODES = ("hybrid", "dense", "sparse")
CONTENT_KEY = "content"  # payload key of the chunk text; every other key is flat metadata

# Who a document belongs to: the uploading user's id, or SHARED for documents an admin added for
# everyone. A search only ever sees the asking user's own documents plus the shared ones.
OWNER = "owner"
SHARED = "shared"

# Per-chunk payload keys; everything else in a payload is document-level metadata.
_CHUNK_FIELDS = [CONTENT_KEY, "chunk_index", "tokens", "page_start", "page_end", "section", "section_path"]


def bm25(text: str) -> models.Document:
    return models.Document(text=text, model=BM25_MODEL)


def visible_to(user_id: str) -> models.Filter:
    """The passages `user_id` may search and see: their own and the shared ones."""
    return models.Filter(must=[models.FieldCondition(key=OWNER, match=models.MatchAny(any=[user_id, SHARED]))])


def _owned_by(owner: str) -> models.FieldCondition:
    return models.FieldCondition(key=OWNER, match=models.MatchValue(value=owner))


def point_id(document_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{document_id}:{chunk_index}"))


def cite(doc: Document) -> str:
    """'file.pdf, p. 3' / 'file.pdf, pp. 3-4' / 'file.docx'."""
    source = doc.metadata.get("source", "unknown")
    start, end = doc.metadata.get("page_start"), doc.metadata.get("page_end")
    if start is None:
        return source
    return f"{source}, p. {start}" if start == end else f"{source}, pp. {start}-{end}"


class HybridQdrantStore(VectorStore):
    """Chunks on one Qdrant collection, each with a dense OpenAI vector and a BM25 sparse vector.

    Payload: `content` (chunk text) plus flat metadata: chunk_index, tokens, section/section_path
    (when the chunk sits under a heading), page_start/page_end (PDF), and the document's metadata
    (document_id, owner, source, file_type, sha256, ingested_at, embedding_model and whatever the
    file stores: title, author, created, total_pages, ...).

    Every lookup is scoped by owner: searches take a `filter` (use `visible_to(user_id)`), and the
    document methods take the owner(s) they may touch.
    """

    def __init__(self, embedding: Embeddings, url: str, api_key: str | None, collection: str,
                 dim: int, embedding_model: str):
        self._embedding = embedding
        self._client = AsyncQdrantClient(url=url, api_key=api_key)
        self._collection = collection
        self._dim = dim
        self._embedding_model = embedding_model

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client

    # -- LangChain VectorStore interface ----------------------------------------------------------

    async def aadd_documents(self, documents: list[Document], **kwargs: Any) -> list[str]:
        """Store chunk Documents. Each needs metadata `document_id` and `chunk_index` (they make the
        point id) and `owner`. The section path + text (`embed_text`) is embedded and BM25-indexed."""
        if any(not d.metadata.get(OWNER) for d in documents):
            raise ValueError("Every chunk needs an owner (a user id or 'shared')")
        texts = [embed_text(d) for d in documents]
        vectors = await self._embedding.aembed_documents(texts)
        ids = [point_id(d.metadata["document_id"], d.metadata["chunk_index"]) for d in documents]
        points = [
            models.PointStruct(id=pid, vector={DENSE: vector, SPARSE: bm25(text)},
                               payload={**d.metadata, CONTENT_KEY: d.page_content})
            for pid, d, vector, text in zip(ids, documents, vectors, texts, strict=True)
        ]
        for start in range(0, len(points), UPSERT_BATCH):
            await self._client.upsert(self._collection, points=points[start : start + UPSERT_BATCH], wait=True)
        return ids

    async def aadd_texts(self, texts: Iterable[str], metadatas: list[dict] | None = None,
                         **kwargs: Any) -> list[str]:
        texts = list(texts)
        metadatas = metadatas or [{} for _ in texts]
        return await self.aadd_documents(
            [Document(page_content=t, metadata=m) for t, m in zip(texts, metadatas, strict=True)], **kwargs
        )

    async def asimilarity_search_with_score(self, query: str, k: int = 10, mode: str = "hybrid",
                                            prefetch: int = 30, filter: models.Filter | None = None,
                                            **kwargs: Any) -> list[tuple[Document, float]]:
        """hybrid: `prefetch` best by meaning + `prefetch` best by BM25, fused with Reciprocal Rank
        Fusion (ranks only, so the two score scales don't matter), `k` results. dense / sparse: one
        side only. The score is the RRF score in hybrid mode, else cosine similarity or BM25 score.
        `filter` (e.g. `visible_to(user_id)`) applies to both sides before fusion."""
        prefetch = max(prefetch, k)
        if mode == "hybrid":
            vector = await self._embedding.aembed_query(query)
            search = dict(
                prefetch=[models.Prefetch(query=vector, using=DENSE, limit=prefetch, filter=filter),
                          models.Prefetch(query=bm25(query), using=SPARSE, limit=prefetch, filter=filter)],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
            )
        elif mode == "dense":
            search = dict(query=await self._embedding.aembed_query(query), using=DENSE)
        elif mode == "sparse":
            search = dict(query=bm25(query), using=SPARSE)
        else:
            raise ValueError(f"Unknown search mode {mode!r}; use one of {SEARCH_MODES}")
        response = await self._client.query_points(self._collection, limit=k, with_payload=True,
                                                   query_filter=filter, **search)
        results = []
        for point in response.points:
            payload = dict(point.payload or {})
            content = payload.pop(CONTENT_KEY, "")
            results.append((Document(page_content=content, metadata=payload, id=str(point.id)), point.score))
        return results

    async def asimilarity_search(self, query: str, k: int = 10, **kwargs: Any) -> list[Document]:
        """Like asimilarity_search_with_score, with the score kept in `metadata["similarity"]`."""
        results = await self.asimilarity_search_with_score(query, k=k, **kwargs)
        for doc, score in results:
            doc.metadata["similarity"] = score
        return [doc for doc, _ in results]

    def similarity_search(self, query: str, k: int = 4, **kwargs: Any) -> list[Document]:
        raise NotImplementedError("HybridQdrantStore is async-only: use asimilarity_search")

    def add_texts(self, texts: Iterable[str], metadatas: list[dict] | None = None, **kwargs: Any) -> list[str]:
        raise NotImplementedError("HybridQdrantStore is async-only: use aadd_documents")

    @classmethod
    def from_texts(cls, texts: list[str], embedding: Embeddings, metadatas: list[dict] | None = None,
                   **kwargs: Any) -> "HybridQdrantStore":
        raise NotImplementedError("Create HybridQdrantStore directly, then await aadd_documents")

    # -- Collection management -------------------------------------------------------------------

    async def ensure_collection(self) -> None:
        if await self._client.collection_exists(self._collection):
            params = (await self._client.get_collection(self._collection)).config.params
            dense = params.vectors.get(DENSE) if isinstance(params.vectors, dict) else None
            if dense is None or SPARSE not in (params.sparse_vectors or {}):
                raise RuntimeError(
                    f"Qdrant collection '{self._collection}' has the old dense-only layout; hybrid search "
                    f"needs named vectors '{DENSE}' + '{SPARSE}'. Delete the collection (or set a new "
                    "QDRANT_COLLECTION) and re-upload the documents."
                )
            size = dense.size
            if size != self._dim:
                raise RuntimeError(
                    f"Qdrant collection '{self._collection}' has vectors of size {size}, "
                    f"but the embedding model produces {self._dim}. Use a new QDRANT_COLLECTION "
                    "or re-ingest after deleting the old collection."
                )
            await self._check_embedding_model()
        else:
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config={DENSE: models.VectorParams(size=self._dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
        # Creating an index that already exists is a no-op, so this also upgrades older collections.
        for key in KEYWORD_INDEXES:
            await self._client.create_payload_index(self._collection, key, models.PayloadSchemaType.KEYWORD)
        await self._client.create_payload_index(self._collection, "chunk_index", models.PayloadSchemaType.INTEGER)
        # Owner is a tenant index: Qdrant keeps each owner's points together, so filtered searches stay fast.
        await self._client.create_payload_index(
            self._collection, OWNER, models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True)
        )
        await self._share_ownerless()

    async def _share_ownerless(self) -> None:
        """Passages stored before documents had owners become shared (they were everyone's before)."""
        ownerless = models.Filter(must=[models.IsEmptyCondition(is_empty=models.PayloadField(key=OWNER))])
        count = (await self._client.count(self._collection, count_filter=ownerless, exact=True)).count
        if count:
            await self._client.set_payload(self._collection, payload={OWNER: SHARED}, points=ownerless, wait=True)
            logger.info("Marked %d passages stored without an owner as shared", count)

    async def _check_embedding_model(self) -> None:
        """Vectors from different models aren't comparable, even at the same size: refuse to mix."""
        points, _ = await self._client.scroll(
            self._collection, limit=1, with_payload=models.PayloadSelectorInclude(include=["embedding_model"])
        )
        if not points:
            return
        stored = points[0].payload.get("embedding_model")
        if stored is None:
            logger.warning("Collection '%s' has points without embedding_model (stored before it was "
                           "recorded); assuming %s. Re-upload those documents to record it.",
                           self._collection, self._embedding_model)
        elif stored != self._embedding_model:
            raise RuntimeError(
                f"Qdrant collection '{self._collection}' holds vectors from '{stored}', but EMBEDDING_MODEL "
                f"is '{self._embedding_model}'. Use a new QDRANT_COLLECTION or re-ingest everything."
            )

    async def find_document(self, key: str, value: str, owners: list[str]) -> list[dict[str, Any]]:
        """Document-level payloads (first chunk of each document) whose `key` equals `value`,
        among the documents of `owners`."""
        points, _ = await self._client.scroll(
            self._collection,
            scroll_filter=models.Filter(must=[
                models.FieldCondition(key=key, match=models.MatchValue(value=value)),
                models.FieldCondition(key="chunk_index", match=models.MatchValue(value=0)),
                models.FieldCondition(key=OWNER, match=models.MatchAny(any=owners)),
            ]),
            limit=256,
            with_payload=models.PayloadSelectorExclude(exclude=_CHUNK_FIELDS),
        )
        return [p.payload for p in points]

    async def list_documents(self, owners: list[str]) -> list[dict[str, Any]]:
        """One entry per document of `owners` (taken from each document's first chunk)."""
        documents: list[dict[str, Any]] = []
        offset = None
        first_chunks = models.Filter(must=[
            models.FieldCondition(key="chunk_index", match=models.MatchValue(value=0)),
            models.FieldCondition(key=OWNER, match=models.MatchAny(any=owners)),
        ])
        while True:
            points, offset = await self._client.scroll(
                self._collection,
                scroll_filter=first_chunks,
                limit=256,
                offset=offset,
                with_payload=models.PayloadSelectorExclude(exclude=_CHUNK_FIELDS),
            )
            documents.extend(p.payload for p in points)
            if offset is None:
                return documents

    async def count_documents(self, owner: str) -> int:
        """How many documents `owner` has (one first chunk each)."""
        first_chunks = models.Filter(must=[
            models.FieldCondition(key="chunk_index", match=models.MatchValue(value=0)), _owned_by(owner),
        ])
        return (await self._client.count(self._collection, count_filter=first_chunks, exact=True)).count

    async def delete_document(self, document_id: str, owner: str) -> int:
        """Delete a document's passages if it belongs to `owner`; the number deleted (0: none)."""
        doc_filter = models.Filter(must=[
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
            _owned_by(owner),
        ])
        count = (await self._client.count(self._collection, count_filter=doc_filter, exact=True)).count
        if count:
            await self._client.delete(
                self._collection, points_selector=models.FilterSelector(filter=doc_filter), wait=True
            )
        return count

    async def delete_owner(self, owner: str) -> int:
        """Delete every passage `owner` has (account deletion); the number deleted. Never "shared"."""
        if not owner or owner == SHARED:
            raise ValueError("Refusing to delete everyone's shared documents")
        owned = models.Filter(must=[_owned_by(owner)])
        count = (await self._client.count(self._collection, count_filter=owned, exact=True)).count
        if count:
            await self._client.delete(self._collection, points_selector=models.FilterSelector(filter=owned), wait=True)
        return count

    async def ping(self) -> bool:
        try:
            await self._client.get_collections()
            return True
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.close()
