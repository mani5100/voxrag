"""Ingestion as a LangGraph graph.

    check_duplicate --(same content already stored)--> END (status "skipped")
          |
         load -> split -> store -> replace_old_versions -> END (status "created" / "replaced")

Every document belongs to an `owner` (the uploading user's id, or "shared" for an admin's shared
documents); duplicates and old versions are only looked for among that owner's documents.

- check_duplicate: a file whose content (sha256) the owner already stored is skipped without re-embedding.
- load: DocumentFileLoader, one Document per PDF page (Markdown, lightly cleaned).
- split: MarkdownSectionSplitter, section-aware token chunks; no text at all is an error.
- store: embed (OpenAI) + BM25 (Qdrant) + upsert; if writing fails midway, whatever was written is
  deleted again, so there are no half-stored documents.
- replace_old_versions: a file with the same name (same owner) but new content replaces the old version, which
  is deleted only now, after the new one is fully stored.
"""

import hashlib
import logging
import uuid
from datetime import datetime, timezone
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from app.chunking.splitter import MarkdownSectionSplitter
from app.core.loaders import DocumentFileLoader
from app.core.vectorstore import OWNER, HybridQdrantStore

logger = logging.getLogger(__name__)


class IngestionState(TypedDict, total=False):
    filename: str
    owner: str  # user id, or "shared"
    data: bytes
    sha256: str
    existing: dict | None  # stored document with the same content, if any
    pages: list[Document]
    chunks: list[Document]
    document_id: str
    metadata: dict  # document-level metadata as stored
    replaced: list[str]
    status: str  # "skipped" | "created" | "replaced"


def build_ingestion_graph(store: HybridQdrantStore, splitter: MarkdownSectionSplitter, embedding_model: str):
    async def check_duplicate(state: IngestionState) -> dict:
        if not state.get("owner"):
            raise ValueError("A document needs an owner (a user id or 'shared')")
        sha256 = hashlib.sha256(state["data"]).hexdigest()
        existing = await store.find_document("sha256", sha256, [state["owner"]])
        return {"sha256": sha256, "existing": existing[0] if existing else None}

    def after_check(state: IngestionState) -> str:
        return "skip" if state.get("existing") else "load"

    async def skip(state: IngestionState) -> dict:
        return {"status": "skipped", "document_id": state["existing"]["document_id"]}

    async def load(state: IngestionState) -> dict:
        # aload() runs the blocking PDF/DOCX parsing in a worker thread.
        return {"pages": await DocumentFileLoader(state["filename"], state["data"]).aload()}

    def split(state: IngestionState) -> dict:
        chunks = splitter.transform_documents(state["pages"])
        if not chunks:
            raise ValueError("No text could be extracted (the file may be scanned images)")
        return {"chunks": chunks}

    async def store_chunks(state: IngestionState) -> dict:
        document_meta = {
            "document_id": str(uuid.uuid4()),
            OWNER: state["owner"],
            "ingested_at": datetime.now(timezone.utc).isoformat(),
            "embedding_model": embedding_model,
        }
        docs = [Document(page_content=c.page_content, metadata={**document_meta, **c.metadata})
                for c in state["chunks"]]
        try:
            await store.aadd_documents(docs)
        except Exception:
            await store.delete_document(document_meta["document_id"], state["owner"])  # no half-stored documents
            raise
        file_meta = {k: v for k, v in docs[0].metadata.items()
                     if k not in ("chunk_index", "tokens", "section", "section_path", "page_start", "page_end")}
        return {"document_id": document_meta["document_id"], "metadata": file_meta}

    async def replace_old_versions(state: IngestionState) -> dict:
        replaced = [d["document_id"] for d in await store.find_document("source", state["filename"], [state["owner"]])
                    if d["document_id"] != state["document_id"]]
        for old_id in replaced:
            await store.delete_document(old_id, state["owner"])
            logger.info("Document %s replaces %s (same file name): deleted the old version", state["document_id"], old_id)
        return {"replaced": replaced, "status": "replaced" if replaced else "created"}

    graph = StateGraph(IngestionState)
    graph.add_node("check_duplicate", check_duplicate)
    graph.add_node("skip", skip)
    graph.add_node("load", load)
    graph.add_node("split", split)
    graph.add_node("store", store_chunks)
    graph.add_node("replace_old_versions", replace_old_versions)
    graph.add_edge(START, "check_duplicate")
    graph.add_conditional_edges("check_duplicate", after_check, {"skip": "skip", "load": "load"})
    graph.add_edge("skip", END)
    graph.add_edge("load", "split")
    graph.add_edge("split", "store")
    graph.add_edge("store", "replace_old_versions")
    graph.add_edge("replace_old_versions", END)
    return graph.compile()


def ingestion_result(state: IngestionState) -> dict:
    """The upload response for one file, in the shape the API has always returned."""
    if state["status"] == "skipped":
        return {"status": "skipped", "reason": "identical content already stored",
                "document_id": state["document_id"], "source": state["filename"],
                "stored_as": state["existing"].get("source")}
    return {
        "status": state["status"],
        "document_id": state["document_id"],
        "source": state["filename"],
        "chunks": len(state["chunks"]),
        "replaced_document_ids": state["replaced"],
        "shared": state["owner"] == "shared",
        "metadata": {k: v for k, v in state["metadata"].items() if k not in ("document_id", "source", OWNER)},
    }
