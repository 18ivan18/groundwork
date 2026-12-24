"""What a paused run asked to do, and what became of it, on Postgres.

This is the only code that writes a ticket or a memory. `approve` records the decision and writes
in one transaction, so nothing is created without an approval, and an approval creates one thing
once however often it is sent. The same transaction writes the outcome into the run's answer, which
the resumed run then replaces: if the API stops first, the answer still says what was created. A
rejected draft stays here with its reason and is never written.

Who may decide: the user the run belongs to, and an admin for tickets. A memory is personal, so
only its user decides. For anyone else the approval does not exist (None), as a missing one.
"""

import asyncio
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import numpy as np
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from groundwork.agent.tools import RequestKind
from groundwork.db.pool import Pool
from groundwork.domain.users import User
from groundwork.retrieval.embedder import Embedder

ApprovalStatus = Literal["pending", "approved", "rejected"]


class AlreadyDecidedError(Exception):
    """Someone approved or rejected it first."""


@dataclass(frozen=True)
class Approval:
    id: int
    thread_id: str
    kind: RequestKind
    user_id: str
    conversation_id: uuid.UUID | None
    message_id: int | None
    draft: dict[str, str]
    status: ApprovalStatus
    reason: str | None
    decided_by: str | None
    decided_at: datetime | None
    created_at: datetime
    # The ticket's number: only a created ticket has one.
    ticket_id: int | None


Approvals = list[Approval]

_COLUMNS = (
    "a.id, a.thread_id, a.kind, a.user_id, a.conversation_id, a.message_id, a.draft, a.status, "
    "a.reason, a.decided_by, a.decided_at, a.created_at, t.id"
)
_FROM = "FROM approvals a LEFT JOIN tickets t ON t.approval_id = a.id"


def _approval(row: TupleRow) -> Approval:
    return Approval(*row)


def may_decide(user: User, approval: Approval) -> bool:
    return user.user_id == approval.user_id or (user.is_admin and approval.kind == "ticket")


class ApprovalStore:
    def __init__(self, pool: Pool, embedder: Embedder, embedder_model: str) -> None:
        self._pool = pool
        self._embedder = embedder
        self._model = embedder_model

    async def create(
        self,
        thread_id: str,
        kind: RequestKind,
        draft: dict[str, str],
        *,
        user_id: str,
        conversation_id: uuid.UUID,
        message_id: int,
    ) -> Approval:
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "INSERT INTO approvals (thread_id, kind, user_id, conversation_id, message_id, "
                "draft) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                (thread_id, kind, user_id, conversation_id, message_id, Jsonb(draft)),
            )
            created = await cursor.fetchone()
            assert created is not None
            return await _read(connection, created[0])

    async def latest(self, thread_id: str, *, user: User) -> Approval | None:
        """The run's newest approval. None when there is none that `user` may decide."""
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {_COLUMNS} {_FROM} WHERE a.thread_id = %s ORDER BY a.id DESC LIMIT 1",
                (thread_id,),
            )
            row = await cursor.fetchone()
        approval = _approval(row) if row else None
        return approval if approval is not None and may_decide(user, approval) else None

    async def approve(self, approval: Approval, *, by: User, draft: dict[str, str]) -> Approval:
        """Record the decision and write what was approved, `draft` as `by` left it. Raises
        AlreadyDecidedError. `draft` must have passed REQUEST_MODELS."""
        _check(by, approval)
        embedding = None
        if approval.kind == "memory":
            # Before the transaction: the model takes milliseconds and may block.
            [embedding] = await asyncio.to_thread(
                self._embedder.embed_documents, [draft["content"]]
            )
        async with self._pool.connection() as connection, connection.transaction():
            await _decide(connection, approval.id, "approved", by.user_id, draft=draft)
            if approval.kind == "ticket":
                await connection.execute(
                    "INSERT INTO tickets (title, body, priority, status, created_by, approved_by, "
                    "thread_id, approval_id) VALUES (%s, %s, %s, 'created', %s, %s, %s, %s)",
                    (
                        draft["title"],
                        draft["body"],
                        draft["priority"],
                        approval.user_id,
                        by.user_id,
                        approval.thread_id,
                        approval.id,
                    ),
                )
            else:
                source = f"conversation:{approval.conversation_id}"
                await connection.execute(
                    "INSERT INTO user_memories (user_id, content, source, approval_id, embedding, "
                    "embedder_model) VALUES (%s, %s, %s, %s, %s, %s)",
                    (
                        approval.user_id,
                        draft["content"],
                        source,
                        approval.id,
                        np.asarray(embedding, dtype=np.float32),
                        self._model,
                    ),
                )
            return await _decided(connection, approval)

    async def reject(self, approval: Approval, *, by: User, reason: str | None) -> Approval:
        """Raises AlreadyDecidedError."""
        _check(by, approval)
        async with self._pool.connection() as connection, connection.transaction():
            await _decide(connection, approval.id, "rejected", by.user_id, reason=reason)
            return await _decided(connection, approval)

    async def tickets(self, user: User) -> Approvals:
        """Every ticket drafted for `user`, whatever became of it, newest first; an admin's list
        holds everyone's."""
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {_COLUMNS} {_FROM} WHERE a.kind = 'ticket' AND (%s OR a.user_id = %s) "
                "ORDER BY a.id DESC LIMIT 500",
                (user.is_admin, user.user_id),
            )
            return [_approval(row) for row in await cursor.fetchall()]

    async def in_conversation(self, conversation_id: uuid.UUID) -> Approvals:
        """Oldest first. Takes no user: call it only for a conversation of the user's."""
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {_COLUMNS} {_FROM} WHERE a.conversation_id = %s ORDER BY a.id",
                (conversation_id,),
            )
            return [_approval(row) for row in await cursor.fetchall()]

    async def waiting(self, user_id: str) -> set[uuid.UUID]:
        """The user's conversations that wait for a decision."""
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT DISTINCT conversation_id FROM approvals WHERE user_id = %s "
                "AND status = 'pending' AND conversation_id IS NOT NULL",
                (user_id,),
            )
            return {row[0] for row in await cursor.fetchall()}


def _check(by: User, approval: Approval) -> None:
    """The routes ask `latest`, which already checked this. A caller that did not must not write."""
    if not may_decide(by, approval):
        raise PermissionError("Only the user it was drafted for, or an admin, may decide.")


async def _decide(
    connection: Any,
    approval_id: int,
    status: ApprovalStatus,
    by: str,
    *,
    draft: dict[str, str] | None = None,
    reason: str | None = None,
) -> None:
    """Only one of two decisions sent at once finds the row still pending."""
    cursor = await connection.execute(
        "UPDATE approvals SET status = %s, decided_by = %s, decided_at = now(), reason = %s, "
        "draft = coalesce(%s, draft) WHERE id = %s AND status = 'pending'",
        (status, by, reason, None if draft is None else Jsonb(draft), approval_id),
    )
    if cursor.rowcount == 0:
        raise AlreadyDecidedError("This was already approved or rejected.")


async def _decided(connection: Any, approval: Approval) -> Approval:
    """The approval as decided, once its run's answer says what came of it."""
    cursor = await connection.execute(
        f"SELECT {_COLUMNS} {_FROM} WHERE a.thread_id = %s ORDER BY a.id", (approval.thread_id,)
    )
    every = [_approval(row) for row in await cursor.fetchall()]
    await connection.execute(
        "UPDATE messages SET content = %s WHERE id = %s",
        (outcome_text(every), approval.message_id),
    )
    return next(each for each in every if each.id == approval.id)


async def _read(connection: Any, approval_id: int) -> Approval:
    cursor = await connection.execute(f"SELECT {_COLUMNS} {_FROM} WHERE a.id = %s", (approval_id,))
    row = await cursor.fetchone()
    assert row is not None
    return _approval(row)


def approved_result(approval: Approval, asked: dict[str, str]) -> dict[str, Any]:
    """What the paused run is told of its approved request (GraphAgent.resume)."""
    edited = " The user changed the draft first." if approval.draft != asked else ""
    if approval.kind == "ticket":
        summary = f"Ticket #{approval.ticket_id} created"
        text = (
            f"Approved. Ticket #{approval.ticket_id} was created: {approval.draft['title']} "
            f"(priority {approval.draft['priority']}).{edited}"
        )
    else:
        summary = "Remembered"
        text = f"Approved and remembered: {approval.draft['content']}{edited}"
    return {"content": text, "summary": summary, "draft": approval.draft}


def outcome_text(approvals: Sequence[Approval]) -> str:
    """The answer's words when no model writes them: the run was rejected, or it could not finish
    after an approval. One that still waits is left out: nothing came of it yet."""
    lines = []
    for approval in approvals:
        if approval.status == "pending":
            continue
        if approval.status == "rejected":
            what = "ticket was created" if approval.kind == "ticket" else "memory was saved"
            lines.append(f"The draft was rejected, so no {what}.")
        elif approval.kind == "ticket":
            lines.append(f"Ticket #{approval.ticket_id} was created: {approval.draft['title']}")
        else:
            lines.append(f"Remembered: {approval.draft['content']}")
    return "\n".join(lines)
