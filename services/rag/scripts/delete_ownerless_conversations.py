"""Delete conversations saved before conversations had owners (one-time, after upgrading).

    cd services/rag
    uv run python -m scripts.delete_ownerless_conversations

Removes checkpoints whose thread id has no user part and the old shared conversation-index
entries. Conversations made since accounts were added are untouched. Safe to run again.
Uses CHECKPOINT_DB_URL from the environment / .env.
"""

import asyncio
import sys

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings
from app.core.conversations import delete_ownerless


async def main() -> int:
    url = get_settings().checkpoint_db_url
    if url == "memory":
        print("CHECKPOINT_DB_URL=memory: nothing is stored between runs.", file=sys.stderr)
        return 1
    kwargs = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    async with AsyncConnectionPool(url, open=False, kwargs=kwargs) as pool:
        conversations, entries = await delete_ownerless(AsyncPostgresSaver(pool), AsyncPostgresStore(pool))
    print(f"Deleted {conversations} conversations and {entries} list entries without an owner.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
