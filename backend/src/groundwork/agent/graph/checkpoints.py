"""Where paused runs are saved: LangGraph's own Postgres tables, which its `setup()` creates."""

import asyncio
from typing import Any, cast

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from groundwork.db.pool import Pool

Checkpointer = BaseCheckpointSaver[Any]

# Any number, the same in every API worker: workers that start together take turns.
_SETUP_LOCK = 7_302_209


async def open_checkpointer(pool: Pool, database_url: str) -> Checkpointer:
    """Create or migrate the tables, then use the app's pool."""
    # On its own connection: `setup()` builds indexes concurrently, which needs autocommit.
    async with AsyncPostgresSaver.from_conn_string(database_url) as saver:
        connection = cast(Any, saver.conn)
        # Asked again rather than waited for: a statement waiting for the lock would hold a
        # snapshot, and building an index concurrently waits for every older snapshot to end.
        while True:
            cursor = await connection.execute(
                "SELECT pg_try_advisory_lock(%s) AS taken", (_SETUP_LOCK,)
            )
            if (await cursor.fetchone())["taken"]:
                break
            await asyncio.sleep(0.1)
        # The lock ends with the connection.
        await saver.setup()
    # The state is plain JSON (state.py), so no saved bytes may name a class to import.
    return AsyncPostgresSaver(
        cast(Any, pool), serde=JsonPlusSerializer(allowed_msgpack_modules=None)
    )
