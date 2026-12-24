"""Long-term memories: what a user asked the agent to remember, on Postgres.

Each was approved by its user (agent/approvals.py writes them), names the conversation it came
from, and can be listed and deleted. An agent run is given the few nearest to its question, read
when the run starts or resumes, so a deleted memory is gone from the next answer. Plain RAG never
sees them: its answers are cached for everyone in the same groups.
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from groundwork.db.pool import Pool
from groundwork.retrieval.embedder import Embedder

RECALLED = 3


@dataclass(frozen=True)
class UserMemory:
    id: int
    content: str
    source: str
    conversation_title: str | None
    created_at: datetime


UserMemories = list[UserMemory]


class UserMemoryStore:
    def __init__(self, pool: Pool, embedder: Embedder, embedder_model: str) -> None:
        self._pool = pool
        self._embedder = embedder
        self._model = embedder_model

    async def recall(self, user_id: str, question: str, limit: int = RECALLED) -> list[str]:
        """The user's memories nearest to the question, nearest first. There is no threshold: a
        memory that has nothing to do with the question is told apart by the model. One embedded
        with another model than the configured one is not comparable, so it is not found."""
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT EXISTS (SELECT 1 FROM user_memories WHERE user_id = %s)", (user_id,)
            )
            if await cursor.fetchone() != (True,):
                return []
        embedding = await asyncio.to_thread(self._embedder.embed_query, question)
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT content FROM user_memories WHERE user_id = %s AND embedder_model = %s "
                "ORDER BY embedding <=> %s, id LIMIT %s",
                (user_id, self._model, np.asarray(embedding, dtype=np.float32), limit),
            )
            return [row[0] for row in await cursor.fetchall()]

    async def list(self, user_id: str) -> UserMemories:
        """Newest first."""
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT m.id, m.content, m.source, c.title, m.created_at FROM user_memories m "
                "JOIN approvals a ON a.id = m.approval_id "
                "LEFT JOIN conversations c ON c.id = a.conversation_id "
                "WHERE m.user_id = %s ORDER BY m.id DESC",
                (user_id,),
            )
            return [UserMemory(*row) for row in await cursor.fetchall()]

    async def delete(self, user_id: str, memory_id: int) -> bool:
        """False when the user has no such memory, whether or not someone else does. The approval
        it came from keeps when it was decided, and loses the words."""
        async with self._pool.connection() as connection, connection.transaction():
            cursor = await connection.execute(
                "DELETE FROM user_memories WHERE id = %s AND user_id = %s RETURNING approval_id",
                (memory_id, user_id),
            )
            row = await cursor.fetchone()
            if row is None:
                return False
            await connection.execute(
                'UPDATE approvals SET draft = \'{"content": "(deleted)"}\' WHERE id = %s', row
            )
            return True
