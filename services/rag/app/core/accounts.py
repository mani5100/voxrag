"""Deleting an account and everything it owns.

Removed, in this order:
1. upload jobs the user made or that would become their documents (queued files included);
2. their documents (every passage owned by them in Qdrant). Shared documents an admin added stay:
   they belong to everyone;
3. their conversations: every checkpoint saved for them (found by the `user_id` LangGraph keeps in
   each checkpoint's metadata, so conversations missing from the list, such as a cancelled first
   question, go too) and their conversation list;
4. the account itself, last. If a step fails the account still exists, so deleting it again
   finishes the job; once it's gone its tokens stop working at once.

A file being indexed at that moment is cleaned up by the worker: its job is gone, so it deletes
the document it just stored (see IngestionWorker).
"""

import logging
from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver

from app.core.conversations import ConversationIndex
from app.core.jobs import JobQueue
from app.core.users import User, UserStore
from app.core.vectorstore import HybridQdrantStore

logger = logging.getLogger(__name__)


@dataclass
class Deleted:
    documents: int  # documents, not passages
    passages: int
    conversations: int
    uploads: int

    def public(self) -> dict:
        return {"documents": self.documents, "passages": self.passages,
                "conversations": self.conversations, "uploads": self.uploads}


async def delete_conversations(user_id: str, checkpointer: BaseCheckpointSaver, index: ConversationIndex) -> int:
    threads = {c.config["configurable"]["thread_id"] async for c in checkpointer.alist(None, filter={"user_id": user_id})}
    for thread in threads:
        await checkpointer.adelete_thread(thread)
    await index.delete_all(user_id)
    return len(threads)


async def delete_account(user: User, *, users: UserStore, store: HybridQdrantStore, jobs: JobQueue,
                         checkpointer: BaseCheckpointSaver, conversations: ConversationIndex) -> Deleted:
    uploads = await jobs.delete_for_user(user.id)
    documents = await store.count_documents(user.id)
    passages = await store.delete_owner(user.id)
    threads = await delete_conversations(user.id, checkpointer, conversations)
    await users.delete(user.id)
    logger.info("Deleted account %s: %d documents, %d conversations, %d uploads", user.id, documents, threads, uploads)
    return Deleted(documents, passages, threads, uploads)
