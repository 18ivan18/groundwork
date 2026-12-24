"""Conversations and their messages, on Postgres.

A user reaches only their own conversations: `get` and `messages` answer None for another
user's, exactly as for one that does not exist, so a caller cannot tell the two apart.
`add_message` and `set_title_if_empty` take no user: call them only with a conversation `get`
has returned for the user.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from groundwork.db.pool import Pool

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class Conversation:
    id: uuid.UUID
    user_id: str
    title: str | None
    created_at: datetime


@dataclass(frozen=True)
class StoredMessage:
    id: int
    conversation_id: uuid.UUID
    role: Role
    content: str
    # The standalone question a follow-up was rewritten to; None when it was not rewritten.
    rewrite: str | None
    # A snapshot of each cited passage, so a deleted document cannot break an old answer.
    sources: list[dict[str, Any]] | None
    refusal: str | None
    usage: dict[str, Any] | None
    trace_id: str | None
    created_at: datetime


# In the class body `list` is the method, not the builtin, so these types are spelled out here.
Conversations = list[Conversation]
Messages = list[StoredMessage]
Sources = list[dict[str, Any]]

_CONVERSATION = "c.id, c.user_id, c.title, c.created_at"
_MESSAGE = (
    "id, conversation_id, role, content, rewrite, sources, refusal, usage, trace_id, created_at"
)


def _conversation(row: TupleRow) -> Conversation:
    return Conversation(*row)


def _message(row: TupleRow) -> StoredMessage:
    return StoredMessage(*row)


def _json(value: Any) -> Jsonb | None:
    return None if value is None else Jsonb(value)


class ConversationStore:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def create(self, user_id: str, title: str | None = None) -> Conversation:
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"INSERT INTO conversations AS c (id, user_id, title) VALUES (%s, %s, %s) "
                f"RETURNING {_CONVERSATION}",
                (uuid.uuid4(), user_id, title),
            )
            row = await cursor.fetchone()
        assert row is not None
        return _conversation(row)

    async def list(self, user_id: str) -> Conversations:
        """The user's conversations, the one with the latest message (or creation) first."""
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {_CONVERSATION} FROM conversations c "
                "LEFT JOIN LATERAL (SELECT max(created_at) AS at "
                "FROM messages m WHERE m.conversation_id = c.id) last ON true "
                "WHERE c.user_id = %s "
                "ORDER BY greatest(c.created_at, last.at) DESC, c.id",
                (user_id,),
            )
            return [_conversation(row) for row in await cursor.fetchall()]

    async def get(self, user_id: str, conversation_id: uuid.UUID) -> Conversation | None:
        """None when there is no such conversation, or it is another user's."""
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {_CONVERSATION} FROM conversations c WHERE c.id = %s AND c.user_id = %s",
                (conversation_id, user_id),
            )
            row = await cursor.fetchone()
        return _conversation(row) if row else None

    async def messages(self, user_id: str, conversation_id: uuid.UUID) -> Messages | None:
        """Oldest first. None when there is no such conversation, or it is another user's."""
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT 1 FROM conversations WHERE id = %s AND user_id = %s",
                (conversation_id, user_id),
            )
            if await cursor.fetchone() is None:
                return None
            cursor = await connection.execute(
                f"SELECT {_MESSAGE} FROM messages WHERE conversation_id = %s ORDER BY id",
                (conversation_id,),
            )
            return [_message(row) for row in await cursor.fetchall()]

    async def message(self, message_id: int) -> StoredMessage | None:
        """Takes no user, like `add_message`."""
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {_MESSAGE} FROM messages WHERE id = %s", (message_id,)
            )
            row = await cursor.fetchone()
        return _message(row) if row else None

    async def add_message(
        self,
        conversation_id: uuid.UUID,
        role: Role,
        content: str,
        *,
        rewrite: str | None = None,
        sources: Sources | None = None,
        refusal: str | None = None,
        usage: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> StoredMessage:
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "INSERT INTO messages (conversation_id, role, content, rewrite, sources, refusal, "
                f"usage, trace_id) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING {_MESSAGE}",
                (
                    conversation_id,
                    role,
                    content,
                    rewrite,
                    _json(sources),
                    refusal,
                    _json(usage),
                    trace_id,
                ),
            )
            row = await cursor.fetchone()
        assert row is not None
        return _message(row)

    async def finish_message(
        self,
        message_id: int,
        content: str,
        *,
        sources: Sources | None,
        refusal: str | None,
        usage: dict[str, Any] | None,
    ) -> None:
        """Fill in the answer of a run that had paused. Its place and time stay. Takes no user,
        like `add_message`."""
        async with self._pool.connection() as connection:
            await connection.execute(
                "UPDATE messages SET content = %s, sources = %s, refusal = %s, usage = %s "
                "WHERE id = %s",
                (content, _json(sources), refusal, _json(usage), message_id),
            )

    async def set_title_if_empty(self, conversation_id: uuid.UUID, title: str) -> None:
        async with self._pool.connection() as connection:
            await connection.execute(
                "UPDATE conversations SET title = %s WHERE id = %s AND title IS NULL",
                (title, conversation_id),
            )
