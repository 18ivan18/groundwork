"""ConversationStore on Postgres (#65): a user reaches only their own conversations."""

import uuid

import pytest

from groundwork.db import databases
from groundwork.db.pool import Pool
from groundwork.qa.conversations import ConversationStore

pytestmark = pytest.mark.db


async def test_a_created_conversation_is_listed_for_its_user_only(pool: Pool) -> None:
    store = ConversationStore(pool)

    created = await store.create("alice", "Expenses")
    await store.create("hana", "Salaries")

    assert created.user_id == "alice"
    assert created.title == "Expenses"
    assert await store.list("alice") == [created]
    assert await store.get("alice", created.id) == created


async def test_another_users_conversation_is_none_like_a_missing_one(pool: Pool) -> None:
    store = ConversationStore(pool)
    hanas = await store.create("hana")
    await store.add_message(hanas.id, "user", "What is my salary?")

    assert await store.get("alice", hanas.id) is None
    assert await store.messages("alice", hanas.id) is None
    assert await store.get("alice", uuid.uuid4()) is None
    assert await store.messages("alice", uuid.uuid4()) is None


async def test_messages_come_back_oldest_first_with_every_field(pool: Pool) -> None:
    store = ConversationStore(pool)
    conversation = await store.create("alice")
    sources = [{"id": 1, "title": "Expense policy", "excerpt": "Up to 50 EUR."}]

    question = await store.add_message(conversation.id, "user", "And for taxis?")
    answer = await store.add_message(
        conversation.id,
        "assistant",
        "Up to 50 EUR [1].",
        rewrite="What is the taxi expense limit?",
        sources=sources,
        usage={"input_tokens": 10, "output_tokens": 5},
        trace_id="abc",
    )

    messages = await store.messages("alice", conversation.id)
    assert messages == [question, answer]
    assert answer.conversation_id == conversation.id
    assert answer.role == "assistant"
    assert answer.rewrite == "What is the taxi expense limit?"
    assert answer.sources == sources
    assert answer.usage == {"input_tokens": 10, "output_tokens": 5}
    assert answer.trace_id == "abc"
    assert answer.refusal is None
    assert question.rewrite is None and question.sources is None


async def test_the_list_puts_the_latest_activity_first(pool: Pool) -> None:
    store = ConversationStore(pool)
    older = await store.create("alice", "older")
    newer = await store.create("alice", "newer")
    assert [c.id for c in await store.list("alice")] == [newer.id, older.id]

    await store.add_message(older.id, "user", "Back to this one.")

    assert [c.id for c in await store.list("alice")] == [older.id, newer.id]


async def test_the_title_is_set_only_when_empty(pool: Pool) -> None:
    store = ConversationStore(pool)
    untitled = await store.create("alice")
    titled = await store.create("alice", "Kept")

    await store.set_title_if_empty(untitled.id, "First question")
    await store.set_title_if_empty(titled.id, "Ignored")
    await store.set_title_if_empty(untitled.id, "Second question")

    assert (await store.get("alice", untitled.id)).title == "First question"  # type: ignore[union-attr]
    assert (await store.get("alice", titled.id)).title == "Kept"  # type: ignore[union-attr]


async def test_emptying_the_database_removes_conversations(database_url: str, pool: Pool) -> None:
    store = ConversationStore(pool)
    conversation = await store.create("alice")
    await store.add_message(conversation.id, "user", "Anything?")

    await databases.empty_database(pool, databases.database_name(database_url))

    assert await store.list("alice") == []
