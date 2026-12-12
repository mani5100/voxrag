"""Whose conversation is whose, and an index of each user's conversations for listing them.

Each conversation belongs to the user who started it. Clients name conversations with their own
thread ids; internally the checkpoint is saved under `checkpoint_thread(user_id, thread_id)`
("<user id>:<thread id>"; thread ids can't contain ":"). So a user only ever reaches their own
conversations: another user's thread id simply doesn't exist for them, and two users can even
use the same thread id without meeting.

Checkpoints can't be listed cheaply, so after every successful turn the query graph records a
small summary in a LangGraph Store (Postgres, next to the checkpoints; in memory with
CHECKPOINT_DB_URL=memory):

    namespace ("conversations", user_id), key thread_id -> {"title", "turns"}  (+ created_at, updated_at)

The title is the conversation's first question; turns counts question/answer pairs. A
conversation that opens with small talk ("hi") gets that as a provisional title ("provisional":
true), which its first real question replaces.
"""

import logging
from datetime import datetime

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

logger = logging.getLogger(__name__)

ROOT = "conversations"
TITLE_MAX_CHARS = 80
_SEPARATOR = ":"


def checkpoint_thread(user_id: str, thread_id: str) -> str:
    """The checkpointer's thread id for one user's conversation."""
    if not user_id or _SEPARATOR in thread_id:
        raise ValueError("A conversation needs a user, and thread ids can't contain ':'")
    return f"{user_id}{_SEPARATOR}{thread_id}"


def make_title(question: str) -> str:
    text = " ".join(question.split())
    if len(text) <= TITLE_MAX_CHARS:
        return text
    cut = text[:TITLE_MAX_CHARS].rsplit(" ", 1)[0] or text[:TITLE_MAX_CHARS]
    return cut.rstrip(" ,.;:") + "…"


class ConversationIndex:
    def __init__(self, store: BaseStore):
        self.store = store

    @staticmethod
    def _namespace(user_id: str) -> tuple[str, str]:
        if not user_id:
            raise ValueError("A conversation needs a user")
        return (ROOT, user_id)

    async def record_turn(self, user_id: str, thread_id: str, question: str, is_question: bool = True) -> None:
        """Called after a turn is answered: creates the entry on the first turn, then counts turns.
        `is_question` False (a greeting, small talk): the title is only provisional until the first
        real question."""
        namespace = self._namespace(user_id)
        item = await self.store.aget(namespace, thread_id)
        if item is None:
            value = {"title": make_title(question), "turns": 1}
            if not is_question:
                value["provisional"] = True
        else:
            value = {**item.value, "turns": item.value.get("turns", 0) + 1}
            if is_question and value.pop("provisional", False):
                value["title"] = make_title(question)
        await self.store.aput(namespace, thread_id, value, index=False)

    async def list(self, user_id: str, limit: int = 50, offset: int = 0) -> list[dict]:
        """The user's conversations, most recently active first."""
        namespace = self._namespace(user_id)
        if isinstance(self.store, InMemoryStore):
            # The in-memory store returns insertion order; Postgres orders by updated_at.
            items = await self.store.asearch(namespace, limit=1_000_000)
            items = sorted(items, key=lambda i: i.updated_at, reverse=True)[offset:offset + limit]
        else:
            items = await self.store.asearch(namespace, limit=limit, offset=offset)
        return [{
            "thread_id": item.key,
            "title": item.value.get("title", ""),
            "turns": item.value.get("turns", 0),
            "created_at": _iso(item.created_at),
            "updated_at": _iso(item.updated_at),
        } for item in items if item.namespace == namespace]

    async def delete(self, user_id: str, thread_id: str) -> None:
        await self.store.adelete(self._namespace(user_id), thread_id)

    async def delete_all(self, user_id: str) -> int:
        namespace = self._namespace(user_id)
        items = [i for i in await self.store.asearch(namespace, limit=1_000_000) if i.namespace == namespace]
        for item in items:
            await self.store.adelete(namespace, item.key)
        return len(items)


async def delete_ownerless(checkpointer: BaseCheckpointSaver, store: BaseStore) -> tuple[int, int]:
    """Delete conversations saved before they had owners: checkpoints whose thread id has no user
    part, and index entries in the old shared namespace ("conversations",). Returns
    (conversations, index entries) deleted. Safe to run again."""
    threads = set()
    async for checkpoint in checkpointer.alist(None):
        thread = checkpoint.config["configurable"]["thread_id"]
        if _SEPARATOR not in thread:
            threads.add(thread)
    for thread in threads:
        await checkpointer.adelete_thread(thread)

    old = [item for item in await store.asearch((ROOT,), limit=1_000_000) if item.namespace == (ROOT,)]
    for item in old:
        await store.adelete(item.namespace, item.key)
    if threads or old:
        logger.info("Deleted %d conversations and %d index entries without an owner", len(threads), len(old))
    return len(threads), len(old)


def _iso(value: datetime | str) -> str:
    return value.isoformat() if isinstance(value, datetime) else str(value)
