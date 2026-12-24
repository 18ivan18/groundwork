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
    """Create or migrate the tables, then use the app's pool. Runs that were cut off while they
    resumed are deleted: their approval is decided, so nothing can continue them."""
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
    checkpointer = AsyncPostgresSaver(
        cast(Any, pool), serde=JsonPlusSerializer(allowed_msgpack_modules=None)
    )
    for thread_id in await _cut_off(pool):
        await checkpointer.adelete_thread(thread_id)
    return checkpointer


async def _cut_off(pool: Pool) -> list[str]:
    """An hour is far longer than a run may take, so none of these is resuming in another
    worker."""
    async with pool.connection() as connection:
        cursor = await connection.execute(
            "SELECT a.thread_id FROM approvals a "
            "WHERE EXISTS (SELECT 1 FROM checkpoints c WHERE c.thread_id = a.thread_id) "
            "GROUP BY a.thread_id HAVING bool_and(a.status <> 'pending') "
            "AND max(a.decided_at) < now() - interval '1 hour'"
        )
        return [row[0] for row in await cursor.fetchall()]
