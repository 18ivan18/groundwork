"""Pausing for approval, end to end on Postgres (M9): a paused run survives an API restart, only
an approved ticket or memory is ever written, and only the right people decide."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest
from conftest import recreate
from db_stack import api_worker, stack_settings

from groundwork import main
from groundwork.config import Settings
from groundwork.db.pool import Pool
from groundwork.llm.base import LLMError
from groundwork.llm.fake import FakeLLM, as_task, tool_call
from groundwork.llm.routing import LLMRouter

pytestmark = pytest.mark.db

TICKET = {"title": "Raise the hotel limit", "body": "To 150 euros.", "priority": "normal"}
JSON = dict[str, Any]
Worker = Callable[..., AbstractAsyncContextManager["Api"]]


class Api:
    """One API worker, with what its agent's model will say."""

    def __init__(self, client: httpx.AsyncClient, llm: FakeLLM) -> None:
        self.client, self.llm = client, llm

    async def call(self, method: str, path: str, user: str, body: Any = None) -> httpx.Response:
        headers = {"X-User": user}
        return await self.client.request(method, f"/api{path}", json=body, headers=headers)

    async def get(self, path: str, user: str = "hana") -> Any:
        response = await self.call("GET", path, user)
        assert response.status_code == 200, response.text
        return response.json()

    async def ask(self, question: str, user: str = "hana", conversation: str = "") -> JSON:
        """Ask the agent; the events by name, with the conversation."""
        if not conversation:
            created = await self.call("POST", "/conversations", user, {})
            conversation = created.json()["id"]
        path = f"/conversations/{conversation}/ask/stream"
        response = await self.call("POST", path, user, {"question": question, "mode": "agent"})
        assert response.status_code == 200, response.text
        return {**events(response), "conversation": conversation}

    async def pause(self, user: str = "hana") -> tuple[str, str]:
        """A run waiting for a ticket: its conversation and thread."""
        self.llm.replies.append(tool_call("create_ticket", **TICKET))
        asked = await self.ask("Create a ticket", user)
        return asked["conversation"], asked["approval"]["approval"]["thread_id"]

    async def approve(self, thread: str, user: str = "hana", body: Any = None) -> httpx.Response:
        return await self.call("POST", f"/agent/{thread}/approve", user, body)


def events(response: httpx.Response) -> JSON:
    """The last event of each name."""
    found: JSON = {}
    for block in response.text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        found[name.removeprefix("event: ")] = json.loads(data.removeprefix("data: "))
    return found


@pytest.fixture
async def worker(
    pool: Pool, tmp_path: Path, database_url: str, monkeypatch: pytest.MonkeyPatch
) -> Worker:
    # Ticket numbers start at 1 in every test.
    await recreate(pool)
    settings = stack_settings(tmp_path, database_url, monkeypatch)

    @asynccontextmanager
    async def start(replies: Sequence[Any] = ()) -> AsyncIterator[Api]:
        llm = FakeLLM(list(replies))

        def router(settings: Settings) -> LLMRouter:
            other = as_task(FakeLLM([]))
            tasks = {"answer": other, "rewrite": other, "route": other}
            return LLMRouter({**tasks, "agent": as_task(llm)}, request_token_budget=10_000)

        monkeypatch.setattr(main, "build_router", router)
        async with api_worker(settings) as client:
            yield Api(client, llm)

    return start


async def rows(pool: Pool, query: str) -> list[Any]:
    async with pool.connection() as connection:
        return await (await connection.execute(query)).fetchall()  # type: ignore[arg-type]


async def test_a_paused_run_survives_an_api_restart(worker: Worker, pool: Pool) -> None:
    async with worker() as api:
        conversation, thread = await api.pause()
        assert await rows(pool, "SELECT * FROM tickets") == []

    # Another process: nothing is shared but the database.
    async with worker(["Ticket #1 was created for you."]) as api:
        [question, waiting] = await api.get(f"/conversations/{conversation}/messages")
        assert question["content"] == "Create a ticket" and waiting["content"] == ""
        [approval] = waiting["approvals"]
        assert (approval["status"], approval["ticket"]) == ("pending", TICKET)
        assert approval["ticket_id"] is None
        [listed] = await api.get("/conversations")
        assert listed["awaiting_approval"] is True

        response = await api.approve(thread)

        resumed = events(response)
        assert resumed["approved"]["ticket_id"] == 1
        assert list(resumed) == ["approved", "tool_result", "step", "token", "answer", "done"]
        assert resumed["tool_result"]["summary"] == "Ticket #1 created"
        assert resumed["answer"]["message_id"] == waiting["id"]
        assert "Ticket #1 was created" in str(api.llm.calls[0].messages)
        [_, final] = await api.get(f"/conversations/{conversation}/messages")
        assert final["content"] == "Ticket #1 was created for you."
        assert final["steps"][0]["calls"][0]["summary"] == "Ticket #1 created"
        assert final["approvals"][0]["decided_by"] == "hana"
        assert (await api.get("/conversations"))[0]["awaiting_approval"] is False

    created = "SELECT id, title, status, created_by, approved_by, thread_id FROM tickets"
    assert await rows(pool, created) == [(1, TICKET["title"], "created", "hana", "hana", thread)]
    for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
        assert await rows(pool, f"SELECT 1 FROM {table} WHERE thread_id = '{thread}'") == []


async def test_a_rejected_ticket_is_never_written(worker: Worker, pool: Pool) -> None:
    async with worker() as api:
        conversation, thread = await api.pause()

        rejected = await api.call(
            "POST", f"/agent/{thread}/reject", "hana", {"reason": "Not my call"}
        )

        assert rejected.status_code == 200
        assert (await api.approve(thread)).status_code == 409
        [listed] = await api.get("/tickets")
        assert (listed["status"], listed["reason"]) == ("rejected", "Not my call")
        assert listed["ticket_id"] is None
        [_, answer] = await api.get(f"/conversations/{conversation}/messages")
        assert answer["content"] == "The draft was rejected, so no ticket was created."
        # The run ended: no model was called again, and nothing of it is saved.
        assert len(api.llm.calls) == 1
        # The conversation takes questions again.
        assert (await api.get("/conversations"))[0]["awaiting_approval"] is False
    assert await rows(pool, "SELECT 1 FROM tickets") == []
    assert await rows(pool, f"SELECT 1 FROM checkpoints WHERE thread_id = '{thread}'") == []


@pytest.mark.parametrize("action", ["approve", "reject"])
async def test_another_user_cannot_decide_or_learn_that_the_run_exists(
    worker: Worker, pool: Pool, action: str
) -> None:
    async with worker() as api:
        _, thread = await api.pause("hana")

        refused = await api.call("POST", f"/agent/{thread}/{action}", "alice")
        missing = await api.call("POST", f"/agent/{'0' * 32}/{action}", "alice")

        assert refused.status_code == missing.status_code == 404
        assert refused.json() == missing.json()
        assert await api.get("/tickets", "alice") == []
        assert (await api.get("/tickets", "hana"))[0]["status"] == "pending"
    assert await rows(pool, "SELECT 1 FROM tickets") == []


async def test_an_admin_may_approve_and_the_run_stays_its_user_s(
    worker: Worker, pool: Pool
) -> None:
    async with worker() as api:
        conversation, thread = await api.pause("alice")
        api.llm.replies += [tool_call("list_documents"), "INSUFFICIENT_EVIDENCE"]
        [seen] = await api.get("/tickets", "admin")
        assert seen["drafted_for"] == "alice" and seen["conversation_id"] is None

        response = await api.approve(thread, "admin")

        assert "answer" in events(response)
        # Stored in alice's conversation, and still not readable by the admin.
        assert len(await api.get(f"/conversations/{conversation}/messages", "alice")) == 2
        path = f"/conversations/{conversation}/messages"
        assert (await api.call("GET", path, "admin")).status_code == 404
    decided = await rows(pool, "SELECT created_by, approved_by FROM tickets")
    assert decided == [("alice", "admin")]


async def test_a_draft_can_be_edited_and_a_bad_edit_decides_nothing(worker: Worker) -> None:
    async with worker() as api:
        _, thread = await api.pause()

        bad = await api.approve(thread, body={"draft": {**TICKET, "priority": "huge"}})
        assert bad.status_code == 422 and "priority" in bad.json()["detail"]
        assert (await api.get("/tickets"))[0]["status"] == "pending"

        api.llm.replies.append("Done.")
        edited = {**TICKET, "title": "Raise both limits", "priority": "high"}
        assert (await api.approve(thread, body={"draft": edited})).status_code == 200
        [listed] = await api.get("/tickets")
        assert listed["ticket"] == edited and listed["ticket_id"] == 1
        # The model hears what was created, not what it had drafted.
        told = str(api.llm.calls[-1].messages)
        assert "Raise both limits" in told and "The user changed the draft" in told


async def test_two_approvals_at_once_create_one_ticket(worker: Worker, pool: Pool) -> None:
    async with worker() as api:
        _, thread = await api.pause()
        api.llm.replies.append("Done.")

        both = await asyncio.gather(api.approve(thread), api.approve(thread))

        assert sorted(response.status_code for response in both) == [200, 409]
    assert await rows(pool, "SELECT count(*) FROM tickets") == [(1,)]


async def test_a_run_that_fails_after_approval_still_says_what_was_created(
    worker: Worker,
) -> None:
    async with worker() as api:
        conversation, thread = await api.pause()
        api.llm.replies.append(LLMError("Down."))

        answer = events(await api.approve(thread))["answer"]

        assert answer["answer"] == f"Ticket #1 was created: {TICKET['title']}"
        [_, stored] = await api.get(f"/conversations/{conversation}/messages")
        assert stored["content"] == answer["answer"]


async def test_a_waiting_conversation_takes_no_other_question(worker: Worker) -> None:
    async with worker() as api:
        conversation, _ = await api.pause()

        path = f"/conversations/{conversation}/ask/stream"
        response = await api.call("POST", path, "hana", {"question": "And now?"})

        assert response.status_code == 409


async def test_a_run_can_ask_twice(worker: Worker, pool: Pool) -> None:
    async with worker() as api:
        conversation, thread = await api.pause()
        api.llm.replies.append(tool_call("remember", "m", content="Tickets go to finance."))

        second = events(await api.approve(thread))["approval"]
        assert second["approval"]["memory"] == "Tickets go to finance."
        assert second["approval"]["thread_id"] == thread
        api.llm.replies.append("Both done.")
        assert events(await api.approve(thread))["answer"]["answer"] == "Both done."

        [_, answer] = await api.get(f"/conversations/{conversation}/messages")
        assert [a["kind"] for a in answer["approvals"]] == ["ticket", "memory"]


async def test_the_database_refuses_a_ticket_without_an_approval(pool: Pool) -> None:
    with pytest.raises(psycopg.errors.NotNullViolation):
        await rows(
            pool,
            "INSERT INTO tickets (title, body, status, created_by, approved_by) "
            "VALUES ('t', 'b', 'created', 'hana', 'hana') RETURNING id",
        )


# Long-term memory


async def remember(api: Api, content: str, user: str = "hana") -> None:
    api.llm.replies += [tool_call("remember", content=content), "I will."]
    asked = await api.ask(f"Remember: {content}", user)
    await api.approve(asked["approval"]["approval"]["thread_id"], user)


async def shown(api: Api, question: str, user: str = "hana") -> str:
    """What the model is shown when the user asks in a new conversation."""
    api.llm.replies.append("INSUFFICIENT_EVIDENCE")
    await api.ask(question, user)
    return str(api.llm.calls[-1].messages)


async def test_a_memory_is_used_until_it_is_deleted(worker: Worker, pool: Pool) -> None:
    async with worker() as api:
        await remember(api, "Amounts in euros, please.")
        [memory] = await api.get("/memories")
        assert memory["content"] == "Amounts in euros, please."
        assert memory["source"].startswith("conversation:")
        assert memory["conversation_title"] == "Remember: Amounts in euros, please."
        assert "<memory>Amounts in euros, please.</memory>" in await shown(api, "Hotel limit?")

        # It is hana's alone: not another user's to see, use or delete, nor the admin's.
        path = f"/memories/{memory['id']}"
        for other in ("alice", "admin"):
            assert await api.get("/memories", other) == []
            assert (await api.call("DELETE", path, other)).status_code == 404
            assert "euros" not in await shown(api, "Hotel limit?", other)

        assert (await api.call("DELETE", path, "hana")).status_code == 204

        assert await api.get("/memories") == []
        assert "euros" not in await shown(api, "Hotel limit?")
        assert (await api.call("DELETE", path, "hana")).status_code == 404
    assert await rows(pool, "SELECT 1 FROM user_memories") == []
    assert await rows(pool, "SELECT 1 FROM approvals WHERE draft::text LIKE '%euros%'") == []


async def test_a_memory_deleted_during_a_pause_is_gone_when_the_run_resumes(
    worker: Worker,
) -> None:
    async with worker() as api:
        await remember(api, "Amounts in euros, please.")
        _, thread = await api.pause()
        assert "in euros, please" in str(api.llm.calls[-1].messages)
        [memory] = await api.get("/memories")
        await api.call("DELETE", f"/memories/{memory['id']}", "hana")

        api.llm.replies.append("Done.")
        await api.approve(thread)

        assert "in euros, please" not in str(api.llm.calls[-1].messages)


async def test_a_rejected_memory_is_not_saved_and_an_admin_cannot_approve_one(
    worker: Worker,
) -> None:
    async with worker() as api:
        api.llm.replies.append(tool_call("remember", content="Amounts in euros."))
        asked = await api.ask("Remember it")
        thread = asked["approval"]["approval"]["thread_id"]

        assert (await api.approve(thread, "admin")).status_code == 404
        assert (await api.call("POST", f"/agent/{thread}/reject", "hana")).status_code == 200

        assert await api.get("/memories") == []


async def test_the_nearest_memories_are_recalled(worker: Worker) -> None:
    async with worker() as api:
        for content in ("cats like fish", "hotel limit euros", "dogs like bones", "sofia office"):
            await remember(api, content)

        recalled = await shown(api, "hotel limit euros")

        assert "<memory>hotel limit euros</memory>" in recalled
        assert recalled.count("<memory>") == 3
