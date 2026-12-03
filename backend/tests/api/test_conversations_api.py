"""The conversations API (#65): create, list and read messages, each user only their own.

Another user's conversation answers exactly as a missing one does, so its id reveals nothing.
"""

import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import replace

import httpx
import pytest
from fastapi import FastAPI

from groundwork.container import Container
from groundwork.db.pool import Pool
from groundwork.qa.conversations import ConversationStore

pytestmark = pytest.mark.db

Client = Callable[[str], httpx.AsyncClient]


@pytest.fixture
def conversations(pool: Pool) -> ConversationStore:
    return ConversationStore(pool)


@pytest.fixture
async def client(app: FastAPI, conversations: ConversationStore) -> AsyncIterator[Client]:
    """Clients on the test's event loop, which the pool belongs to; TestClient runs its own."""
    container: Container = app.state.container
    app.state.container = replace(container, conversations=conversations)
    opened: list[httpx.AsyncClient] = []

    def factory(user: str) -> httpx.AsyncClient:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        opened.append(
            httpx.AsyncClient(transport=transport, base_url="http://test", headers={"X-User": user})
        )
        return opened[-1]

    yield factory
    for each in opened:
        await each.aclose()


async def test_a_user_creates_and_lists_conversations(client: Client) -> None:
    alice = client("alice")

    created = await alice.post("/api/conversations", json={"title": "Expenses"})
    untitled = await alice.post("/api/conversations")

    assert created.status_code == 201
    body = created.json()
    assert body["title"] == "Expenses"
    assert uuid.UUID(body["id"])
    assert body["created_at"]
    assert untitled.status_code == 201
    assert untitled.json()["title"] is None
    listed = (await alice.get("/api/conversations")).json()
    assert [c["id"] for c in listed] == [untitled.json()["id"], body["id"]]


async def test_messages_come_back_oldest_first(
    client: Client, conversations: ConversationStore
) -> None:
    alice = client("alice")
    conversation_id = uuid.UUID((await alice.post("/api/conversations")).json()["id"])
    await conversations.add_message(conversation_id, "user", "And for taxis?")
    source = {
        "id": 1,
        "doc_id": "7",
        "title": "Expense policy",
        "collection_id": "northwind",
        "doc_type": "policy",
        "doc_date": "2025-01-01",
        "metadata": {},
        "section_path": ["Travel"],
        "page": None,
        "excerpt": "Taxis up to 50 EUR.",
        "chunk_id": "7:0",
        "retrieval": {"dense_rank": 1, "sparse_rank": 2, "rrf_score": 0.03, "rerank_rank": 1},
    }
    await conversations.add_message(
        conversation_id,
        "assistant",
        "Up to 50 EUR [1].",
        rewrite="What is the taxi expense limit?",
        sources=[source],
        usage={"input_tokens": 3},
        trace_id="t",
    )

    response = await alice.get(f"/api/conversations/{conversation_id}/messages")

    assert response.status_code == 200
    question, answer = response.json()
    assert question["role"] == "user"
    assert question["content"] == "And for taxis?"
    assert question["rewrite"] is None and question["sources"] is None
    assert answer["role"] == "assistant"
    assert answer["rewrite"] == "What is the taxi expense limit?"
    assert answer["sources"][0]["excerpt"] == "Taxis up to 50 EUR."
    assert answer["refusal"] is None
    assert question["id"] < answer["id"]
    # Usage and traces are for operators, not the chat.
    assert "usage" not in answer and "trace_id" not in answer


async def test_a_user_cannot_list_read_or_detect_anothers_conversation(
    client: Client, conversations: ConversationStore
) -> None:
    hana, alice = client("hana"), client("alice")
    hanas = (await hana.post("/api/conversations", json={"title": "My salary"})).json()["id"]
    await conversations.add_message(uuid.UUID(hanas), "user", "What is my salary?")

    listed = await alice.get("/api/conversations")
    theirs = await alice.get(f"/api/conversations/{hanas}/messages")
    missing = await alice.get(f"/api/conversations/{uuid.uuid4()}/messages")

    assert listed.json() == []
    assert theirs.status_code == missing.status_code == 404
    assert theirs.json() == missing.json() == {"detail": "Conversation not found."}
    assert (await hana.get(f"/api/conversations/{hanas}/messages")).status_code == 200


async def test_a_malformed_id_is_rejected_without_reaching_the_database(client: Client) -> None:
    response = await client("alice").get("/api/conversations/not-a-uuid/messages")

    assert response.status_code == 422


async def test_a_title_too_long_is_rejected(client: Client) -> None:
    response = await client("alice").post("/api/conversations", json={"title": "x" * 201})

    assert response.status_code == 422


async def test_a_blank_title_is_no_title(client: Client) -> None:
    response = await client("alice").post("/api/conversations", json={"title": "   "})

    assert response.status_code == 201
    assert response.json()["title"] is None


async def test_conversations_need_a_user(client: Client) -> None:
    response = await client("nobody").get("/api/conversations")

    assert response.status_code == 401
