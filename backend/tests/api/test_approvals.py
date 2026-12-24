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
from groundwork.agent.service import AgentService
from groundwork.config import Settings
from groundwork.db.pool import Pool
from groundwork.llm.base import LLMError
from groundwork.llm.fake import FakeLLM, as_task, tool_call
from groundwork.llm.routing import LLMRouter
from groundwork.qa.conversations import ConversationStore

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

    async def pause(self, user: str = "hana") -> tuple[str, JSON]:
        """A run waiting for a ticket: its conversation and approval."""
        self.llm.replies.append(tool_call("create_ticket", **TICKET))
        asked = await self.ask("Create a ticket", user)
        return asked["conversation"], asked["approval"]["approval"]

    async def decide(
        self, action: str, approval: JSON, user: str = "hana", **body: Any
    ) -> httpx.Response:
        path = f"/agent/{approval['thread_id']}/{action}"
        return await self.call("POST", path, user, {"approval_id": approval["id"], **body})

    async def approve(self, approval: JSON, user: str = "hana", **body: Any) -> httpx.Response:
        return await self.decide("approve", approval, user, **body)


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
        conversation, _ = await api.pause()
        assert await rows(pool, "SELECT * FROM tickets") == []

    # Another process: nothing is shared but the database.
    async with worker(["Ticket #1 was created for you."]) as api:
        [question, waiting] = await api.get(f"/conversations/{conversation}/messages")
        assert question["content"] == "Create a ticket" and waiting["content"] == ""
        [approval] = waiting["approvals"]
        thread = approval["thread_id"]
        assert (approval["status"], approval["ticket"]) == ("pending", TICKET)
        assert approval["ticket_id"] is None
        [listed] = await api.get("/conversations")
        assert listed["awaiting_approval"] is True

        response = await api.approve(approval)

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
        conversation, waiting = await api.pause()

        rejected = await api.decide("reject", waiting, reason="Not my call")

        assert rejected.status_code == 200
        assert (await api.approve(waiting)).status_code == 409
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
    assert (
        await rows(pool, f"SELECT 1 FROM checkpoints WHERE thread_id = '{waiting['thread_id']}'")
        == []
    )


@pytest.mark.parametrize("action", ["approve", "reject"])
async def test_another_user_cannot_decide_or_learn_that_the_run_exists(
    worker: Worker, pool: Pool, action: str
) -> None:
    async with worker() as api:
        _, waiting = await api.pause("hana")

        refused = await api.decide(action, waiting, "alice")
        missing = await api.decide(action, {"id": 1, "thread_id": "0" * 32}, "alice")

        assert refused.status_code == missing.status_code == 404
        assert refused.json() == missing.json()
        assert await api.get("/tickets", "alice") == []
        assert (await api.get("/tickets", "hana"))[0]["status"] == "pending"
    assert await rows(pool, "SELECT 1 FROM tickets") == []


async def test_an_admin_may_approve_and_the_run_stays_its_user_s(
    worker: Worker, pool: Pool
) -> None:
    async with worker() as api:
        conversation, waiting = await api.pause("alice")
        api.llm.replies.append(tool_call("remember", "m", content="Alice's own preference."))
        [seen] = await api.get("/tickets", "admin")
        assert seen["drafted_for"] == "alice" and seen["conversation_id"] is None

        response = await api.approve(waiting, "admin")

        # The rest of the run is alice's: the admin is not shown what it goes on to do.
        assert list(events(response)) == ["approved", "done"]
        assert "preference" not in response.text
        path = f"/conversations/{conversation}/messages"
        async with asyncio.timeout(10):
            while len((await api.get(path, "alice"))[1]["approvals"]) < 2:
                await asyncio.sleep(0.01)
        [_, answer] = await api.get(path, "alice")
        assert answer["approvals"][1]["memory"] == "Alice's own preference."
        assert (await api.call("GET", path, "admin")).status_code == 404
    decided = await rows(pool, "SELECT created_by, approved_by FROM tickets")
    assert decided == [("alice", "admin")]


async def test_a_draft_can_be_edited_and_a_bad_edit_decides_nothing(worker: Worker) -> None:
    async with worker() as api:
        _, waiting = await api.pause()

        bad = await api.approve(waiting, draft={**TICKET, "priority": "huge"})
        assert bad.status_code == 422 and "priority" in bad.json()["detail"]
        assert (await api.get("/tickets"))[0]["status"] == "pending"

        api.llm.replies.append("Done.")
        edited = {**TICKET, "title": "Raise both limits", "priority": "high"}
        assert (await api.approve(waiting, draft=edited)).status_code == 200
        [listed] = await api.get("/tickets")
        assert listed["ticket"] == edited and listed["ticket_id"] == 1
        # The model hears what was created, not what it had drafted.
        told = str(api.llm.calls[-1].messages)
        assert "Raise both limits" in told and "The user changed the draft" in told


async def test_two_approvals_at_once_create_one_ticket(worker: Worker, pool: Pool) -> None:
    async with worker() as api:
        _, waiting = await api.pause()
        api.llm.replies.append("Done.")

        both = await asyncio.gather(api.approve(waiting), api.approve(waiting))

        assert sorted(response.status_code for response in both) == [200, 409]
    assert await rows(pool, "SELECT count(*) FROM tickets") == [(1,)]


async def test_a_run_that_fails_after_approval_still_says_what_was_created(
    worker: Worker,
) -> None:
    async with worker() as api:
        conversation, waiting = await api.pause()
        api.llm.replies.append(LLMError("Down."))

        answer = events(await api.approve(waiting))["answer"]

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
        conversation, first = await api.pause()
        api.llm.replies.append(tool_call("remember", "m", content="Tickets go to finance."))

        second = events(await api.approve(first))["approval"]["approval"]
        assert second["memory"] == "Tickets go to finance."
        assert second["thread_id"] == first["thread_id"]
        api.llm.replies.append("Both done.")
        assert events(await api.approve(second))["answer"]["answer"] == "Both done."

        [_, answer] = await api.get(f"/conversations/{conversation}/messages")
        assert [a["kind"] for a in answer["approvals"]] == ["ticket", "memory"]


@pytest.mark.parametrize("action", ["approve", "reject"])
async def test_a_repeated_decision_never_decides_the_next_request(
    worker: Worker, pool: Pool, action: str
) -> None:
    async with worker() as api:
        _, first = await api.pause()
        unseen = {**TICKET, "title": "Nobody saw this"}
        api.llm.replies.append(tool_call("create_ticket", "b", **unseen))
        await api.approve(first)

        # A second click, and an old tab that sends the first draft again.
        assert (await api.decide(action, first)).status_code == 409
        if action == "approve":
            assert (await api.approve(first, draft=TICKET)).status_code == 409

        statuses = [t["status"] for t in await api.get("/tickets")]
        assert statuses == ["pending", "approved"]
    assert await rows(pool, "SELECT title FROM tickets") == [(TICKET["title"],)]


async def test_an_api_stop_while_a_run_resumes_leaves_an_answer_and_nothing_saved(
    worker: Worker, pool: Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stopped(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        raise asyncio.CancelledError
        yield

    async with worker() as api:
        conversation, waiting = await api.pause()
        with monkeypatch.context() as patch:
            patch.setattr(AgentService, "resume", stopped)
            assert (await api.approve(waiting)).status_code == 200

        [_, answer] = await api.get(f"/conversations/{conversation}/messages")
        assert answer["content"] == f"Ticket #1 was created: {TICKET['title']}"

    saved = f"SELECT 1 FROM checkpoints WHERE thread_id = '{waiting['thread_id']}'"
    # Just decided: another worker might still be resuming it.
    async with worker():
        assert await rows(pool, saved) != []
    await rows(pool, "UPDATE approvals SET decided_at = now() - interval '2 hours' RETURNING id")
    async with worker():
        assert await rows(pool, saved) == []


async def test_a_draft_that_still_waits_is_never_reported_as_created(
    worker: Worker, pool: Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run asks for a second ticket, and storing its answer then fails once."""
    finish = ConversationStore.finish_message
    failures = [RuntimeError("The database went away.")]

    async def fails_once(*args: Any, **kwargs: Any) -> None:
        if failures:
            raise failures.pop()
        await finish(*args, **kwargs)

    async with worker() as api:
        conversation, first = await api.pause()
        api.llm.replies.append(tool_call("create_ticket", "b", **{**TICKET, "title": "Second"}))
        monkeypatch.setattr(ConversationStore, "finish_message", fails_once)

        await api.approve(first)

        assert not failures
        [_, answer] = await api.get(f"/conversations/{conversation}/messages")
        assert [a["status"] for a in answer["approvals"]] == ["approved", "pending"]
        assert answer["content"] == f"Ticket #1 was created: {TICKET['title']}"
    assert await rows(pool, "SELECT title FROM tickets") == [(TICKET["title"],)]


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
    await api.approve(asked["approval"]["approval"], user)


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
        _, waiting = await api.pause()
        assert "in euros, please" in str(api.llm.calls[-1].messages)
        [memory] = await api.get("/memories")
        await api.call("DELETE", f"/memories/{memory['id']}", "hana")

        api.llm.replies.append("Done.")
        await api.approve(waiting)

        assert "in euros, please" not in str(api.llm.calls[-1].messages)


async def test_a_rejected_memory_is_not_saved_and_an_admin_cannot_approve_one(
    worker: Worker,
) -> None:
    async with worker() as api:
        api.llm.replies.append(tool_call("remember", content="Amounts in euros."))
        asked = await api.ask("Remember it")
        waiting = asked["approval"]["approval"]

        assert (await api.approve(waiting, "admin")).status_code == 404
        assert (await api.decide("reject", waiting)).status_code == 200

        assert await api.get("/memories") == []


async def test_the_nearest_memories_are_recalled(worker: Worker) -> None:
    async with worker() as api:
        for content in ("cats like fish", "hotel limit euros", "dogs like bones", "sofia office"):
            await remember(api, content)

        recalled = await shown(api, "hotel limit euros")

        assert "<memory>hotel limit euros</memory>" in recalled
        assert recalled.count("<memory>") == 3
