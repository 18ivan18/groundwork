"""The streaming ask endpoint (#67): event order, errors, the gate, the answer cache, history.

Every LLM is a FakeLLM: the answer model streams its script, the rewrite model returns JSON.
"""

import asyncio
import contextlib
import json
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from typing import Any

import httpx
import pytest
from api_helpers import StubRetriever, add_document, make_passage
from fastapi import FastAPI

from groundwork.agent.loop import Agent, AgentLimits
from groundwork.agent.router import AgentRouter
from groundwork.agent.service import AgentService
from groundwork.api.deps import get_agent, get_qa_service, get_rewriter
from groundwork.container import Container
from groundwork.db.pool import Pool
from groundwork.llm.base import LLMError, TextDelta
from groundwork.llm.fake import FakeLLM, StreamTurn, as_task, tool_call
from groundwork.llm.resilient import ResilientLLM, RetryPolicy, Route
from groundwork.prompts.loader import load_prompt
from groundwork.qa.cache import AnswerCache
from groundwork.qa.conversations import ConversationStore
from groundwork.qa.rewrite import QueryRewriter
from groundwork.qa.service import QAService
from groundwork.retrieval.memory_store import MemoryStore

pytestmark = pytest.mark.db

QUESTION = {"question": "Who sells anvils?"}
# What an LLM provider might put in an error: it must never reach the user.
PROVIDER_TEXT = "upstream said: invalid key sk-live-1234"

Events = list[tuple[str, dict[str, Any]]]


def parse(body: str) -> Events:
    events = []
    for block in body.strip().split("\n\n"):
        name, data = block.split("\n")
        assert name.startswith("event: ") and data.startswith("data: ")
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def names(events: Events) -> list[str]:
    return [name for name, _ in events]


def payload(events: Events, name: str) -> dict[str, Any]:
    [found] = [data for event, data in events if event == name]
    return found


@dataclass
class Chat:
    answers: FakeLLM
    rewrites: FakeLLM
    client: Callable[[str], httpx.AsyncClient]
    conversations: ConversationStore

    async def start(self, user: str = "alice") -> str:
        response = await self.client(user).post("/api/conversations")
        return str(response.json()["id"])

    async def ask(
        self, conversation_id: str, user: str = "alice", **body: Any
    ) -> tuple[httpx.Response, Events]:
        response = await self.client(user).post(
            f"/api/conversations/{conversation_id}/ask/stream", json={**QUESTION, **body}
        )
        events = parse(response.text) if response.status_code == 200 else []
        return response, events


@pytest.fixture
async def chat(app: FastAPI, pool: Pool, retriever: StubRetriever) -> AsyncIterator[Chat]:
    answers, rewrites = FakeLLM([]), FakeLLM([])
    service = QAService(
        retriever,
        as_task(answers),
        load_prompt("answer"),
        top_k=6,
        min_relevance=0.5,
        max_tokens=100,
    )
    rewriter = QueryRewriter(as_task(rewrites, "rewrite"), load_prompt("rewrite"), max_tokens=50)
    conversations = ConversationStore(pool)
    container: Container = app.state.container
    app.state.container = replace(
        container, conversations=conversations, answer_cache=AnswerCache(pool)
    )
    app.dependency_overrides[get_qa_service] = lambda: service
    app.dependency_overrides[get_rewriter] = lambda: rewriter
    opened: list[httpx.AsyncClient] = []

    def client(user: str) -> httpx.AsyncClient:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        opened.append(
            httpx.AsyncClient(transport=transport, base_url="http://test", headers={"X-User": user})
        )
        return opened[-1]

    yield Chat(answers, rewrites, client, conversations)
    for each in opened:
        await each.aclose()


async def test_a_first_question_streams_retrieval_tokens_answer_done(chat: Chat) -> None:
    conversation = await chat.start()
    chat.answers.replies.append("Anvils sell [2].")

    response, events = await chat.ask(conversation)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    assert names(events) == ["retrieval", "token", "token", "answer", "done"]
    retrieval = payload(events, "retrieval")
    assert retrieval["gate"] == "passed" and retrieval["cached"] is False
    assert [p["chunk_id"] for p in retrieval["passages"]] == ["doc:1", "doc:2", "doc:3"]
    # The preview is raw; the answer is checked and renumbered.
    assert "".join(data["text"] for name, data in events if name == "token") == "Anvils sell [2]."
    answer = payload(events, "answer")
    assert answer["answer"] == "Anvils sell [1]."
    assert answer["insufficient_evidence"] is False and answer["refusal"] is None
    assert [s["chunk_id"] for s in answer["sources"]] == ["doc:2"]
    assert len(answer["retrieved"]) == 3
    assert answer["model"] == "fake"
    assert answer["prompt_version"].startswith("answer-")
    assert answer["cached"] is False and answer["rewrite"] is None
    assert answer["timings_ms"]["first_token"] is not None
    assert payload(events, "done") == {}
    assert chat.rewrites.calls == []


async def test_a_follow_up_is_rewritten_first_and_searched_as_rewritten(
    chat: Chat, retriever: StubRetriever
) -> None:
    conversation = await chat.start()
    chat.answers.replies += ["Anvils sell [1].", "In 2026 too [1]."]
    chat.rewrites.replies.append('{"question": "Who sells anvils in 2026?"}')
    await chat.ask(conversation)

    _, events = await chat.ask(conversation, question="And in 2026?")

    assert names(events) == ["rewrite", "retrieval", "token", "token", "answer", "done"]
    assert payload(events, "rewrite") == {
        "question": "And in 2026?",
        "rewritten": "Who sells anvils in 2026?",
    }
    assert payload(events, "answer")["rewrite"] == "Who sells anvils in 2026?"
    # The rewrite saw the first turn; the answer model was asked the standalone question.
    history = chat.rewrites.calls[0].messages[0].content
    assert isinstance(history, str)
    assert "Who sells anvils?" in history and "Anvils sell [1]." in history
    asked = chat.answers.calls[1].messages[0].content
    assert isinstance(asked, str) and "Who sells anvils in 2026?" in asked


async def test_an_error_mid_stream_sends_a_safe_error_then_done(chat: Chat) -> None:
    conversation = await chat.start()
    error = LLMError(PROVIDER_TEXT, transient=False)
    chat.answers.replies.append(StreamTurn((TextDelta("Anvils"),), error=error))

    response, events = await chat.ask(conversation)

    assert response.status_code == 200
    assert names(events) == ["retrieval", "token", "error", "done"]
    message = payload(events, "error")["message"]
    assert message and "sk-live" not in message and "upstream" not in message
    # Nothing half-written is stored as an answer.
    assert await chat.conversations.messages("alice", uuid.UUID(conversation)) == []


async def test_an_unexpected_failure_is_a_generic_error(
    chat: Chat, retriever: StubRetriever, caplog: pytest.LogCaptureFixture
) -> None:
    conversation = await chat.start()

    async def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError(PROVIDER_TEXT)

    retriever.retrieve = broken  # type: ignore[method-assign]

    _, events = await chat.ask(conversation)

    assert names(events) == ["error", "done"]
    assert "sk-live" not in payload(events, "error")["message"]
    # The real error goes to the log.
    assert PROVIDER_TEXT in caplog.text


async def test_the_gate_streams_no_tokens_and_calls_no_llm(
    chat: Chat, retriever: StubRetriever
) -> None:
    conversation = await chat.start()
    retriever.passages = [make_passage(1, similarity=0.1)]

    _, events = await chat.ask(conversation)

    assert names(events) == ["retrieval", "answer", "done"]
    assert payload(events, "retrieval")["gate"] == "refused"
    answer = payload(events, "answer")
    assert answer["refusal"] == "gate" and answer["insufficient_evidence"] is True
    assert answer["model"] is None and answer["timings_ms"]["first_token"] is None
    assert chat.answers.calls == []


async def test_a_missing_or_anothers_conversation_is_a_404_before_streaming(chat: Chat) -> None:
    hanas = await chat.start("hana")

    theirs, _ = await chat.ask(hanas, user="alice")
    missing, _ = await chat.ask(str(uuid.uuid4()), user="alice")

    assert theirs.status_code == missing.status_code == 404
    assert theirs.json() == missing.json() == {"detail": "Conversation not found."}
    assert chat.answers.calls == []


async def test_a_turn_is_stored_and_read_back(chat: Chat, retriever: StubRetriever) -> None:
    retriever.passages = [
        replace(
            make_passage(1),
            chunk=replace(make_passage(1).chunk, text="Intro. Anvils cost 40 EUR each."),
        )
    ]
    conversation = await chat.start()
    chat.answers.replies.append("Anvils cost 40 EUR [1].")

    _, events = await chat.ask(conversation, question="What does an anvil cost?")
    messages = (
        await chat.client("alice").get(f"/api/conversations/{conversation}/messages")
    ).json()
    listed = (await chat.client("alice").get("/api/conversations")).json()

    question, answer = messages
    assert question["role"] == "user" and question["content"] == "What does an anvil cost?"
    assert question["rewrite"] is None
    assert answer["role"] == "assistant" and answer["content"] == "Anvils cost 40 EUR [1]."
    assert answer["id"] == payload(events, "answer")["message_id"]
    assert answer["sources"] == payload(events, "answer")["sources"]
    assert answer["refusal"] is None
    # The first question names the conversation.
    assert listed[0]["title"] == "What does an anvil cost?"
    stored = await chat.conversations.messages("alice", uuid.UUID(conversation))
    assert stored is not None and stored[1].usage is not None
    assert stored[1].usage["model"] == "fake"


async def test_highlights_slice_the_excerpt(chat: Chat, retriever: StubRetriever) -> None:
    text = "Intro. Anvils cost 40 EUR each. Roofs leak."
    passage = make_passage(1)
    retriever.passages = [replace(passage, chunk=replace(passage.chunk, text=text))]
    conversation = await chat.start()
    chat.answers.replies.append("Anvils cost 40 EUR [1].")

    _, events = await chat.ask(conversation)

    [source] = payload(events, "answer")["sources"]
    assert [source["excerpt"][h["start"] : h["end"]] for h in source["highlights"]] == [
        "Anvils cost 40 EUR each."
    ]


async def test_a_refusal_is_stored_with_its_reason(chat: Chat, retriever: StubRetriever) -> None:
    conversation = await chat.start()
    retriever.passages = [make_passage(1, similarity=0.1)]

    await chat.ask(conversation)

    stored = await chat.conversations.messages("alice", uuid.UUID(conversation))
    assert stored is not None
    assert [(m.role, m.content, m.refusal) for m in stored] == [
        ("user", QUESTION["question"], None),
        ("assistant", "", "gate"),
    ]


# The answer cache


async def test_the_same_first_question_is_answered_from_the_cache(chat: Chat) -> None:
    chat.answers.replies.append("Anvils sell [2].")
    _, first = await chat.ask(await chat.start())

    _, again = await chat.ask(await chat.start(), question="  who sells ANVILS ")

    assert len(chat.answers.calls) == 1
    assert names(again) == ["retrieval", "answer", "done"]
    assert payload(again, "retrieval")["cached"] is True
    answer = payload(again, "answer")
    assert answer["cached"] is True
    assert answer["answer"] == payload(first, "answer")["answer"]
    assert answer["sources"] == payload(first, "answer")["sources"]
    assert answer["message_id"] != payload(first, "answer")["message_id"]


async def test_alice_never_gets_hanas_cached_answer(chat: Chat) -> None:
    """Groups are in the key: hana (hr) and alice see different documents."""
    chat.answers.replies += ["HR answer [1].", "Everyone's answer [1]."]
    await chat.ask(await chat.start("hana"), user="hana")

    _, events = await chat.ask(await chat.start("alice"), user="alice")

    assert len(chat.answers.calls) == 2
    answer = payload(events, "answer")
    assert answer["cached"] is False and answer["answer"] == "Everyone's answer [1]."


async def test_publishing_the_index_invalidates_the_cache(chat: Chat, store: MemoryStore) -> None:
    chat.answers.replies += ["Old [1].", "New [1]."]
    await chat.ask(await chat.start())
    await add_document(store, "new filing", 1)
    assert await store.publish() is not None

    _, events = await chat.ask(await chat.start())

    assert len(chat.answers.calls) == 2
    assert payload(events, "answer")["answer"] == "New [1]."


async def test_follow_ups_are_never_cached(chat: Chat) -> None:
    conversation = await chat.start()
    chat.answers.replies += ["First [1].", "Follow [1].", "Again [1]."]
    chat.rewrites.replies += ['{"question": "Same?"}', '{"question": "Same?"}']
    await chat.ask(conversation)

    await chat.ask(conversation, question="Same?")
    _, events = await chat.ask(conversation, question="Same?")

    assert len(chat.answers.calls) == 3
    assert payload(events, "answer")["cached"] is False


async def test_a_filtered_question_is_cached_under_its_own_filters(chat: Chat) -> None:
    """Filters are in the key: a filtered question never shares an unfiltered answer, and the
    same filters in another order are the same question."""
    chat.answers.replies += ["All [1].", "Filtered [1]."]
    filters = {"collections": ["sec-10k", "engineering"], "metadata": {"a": "1", "b": "2"}}
    reordered = {"collections": ["engineering", "sec-10k"], "metadata": {"b": "2", "a": "1"}}
    await chat.ask(await chat.start())

    _, filtered = await chat.ask(await chat.start(), filters=filters)
    _, again = await chat.ask(await chat.start(), filters=reordered)

    assert payload(filtered, "answer")["answer"] == "Filtered [1]."
    assert payload(again, "answer")["cached"] is True
    assert payload(again, "answer")["answer"] == "Filtered [1]."
    assert len(chat.answers.calls) == 2


async def test_top_k_is_in_the_key_with_the_default_filled_in(chat: Chat) -> None:
    chat.answers.replies += ["Six [1].", "Two [1]."]
    await chat.ask(await chat.start())

    _, default = await chat.ask(await chat.start(), top_k=6)
    _, fewer = await chat.ask(await chat.start(), top_k=2)

    assert payload(default, "answer")["cached"] is True
    assert payload(fewer, "answer")["cached"] is False
    assert payload(fewer, "answer")["answer"] == "Two [1]."


async def test_an_answer_written_by_a_fallback_model_is_not_cached(
    app: FastAPI, chat: Chat, retriever: StubRetriever
) -> None:
    """The key names the first model; a fallback's answer stored under it would be mislabelled."""
    busy = FakeLLM([LLMError("busy", transient=True), LLMError("busy", transient=True)])
    chain = [Route(busy, "first", name="first"), Route(chat.answers, "second", name="second")]
    llm = ResilientLLM("answer", chain, retry=RetryPolicy(max_attempts=1))
    service = QAService(
        retriever, llm, load_prompt("answer"), top_k=6, min_relevance=0.5, max_tokens=100
    )
    app.dependency_overrides[get_qa_service] = lambda: service
    chat.answers.replies += ["Fallback [1].", "Fallback again [1]."]

    _, first = await chat.ask(await chat.start())
    _, again = await chat.ask(await chat.start())

    assert payload(first, "answer")["model"] == "second"
    assert payload(again, "answer")["cached"] is False
    assert payload(again, "answer")["answer"] == "Fallback again [1]."
    assert len(busy.calls) == 2


async def test_time_to_first_token_counts_from_the_start_of_the_request(chat: Chat) -> None:
    """The rewrite happens before the search, and the user waits for it too."""
    conversation = await chat.start()
    chat.answers.replies += ["Anvils sell [1].", "In 2026 too [1]."]
    chat.rewrites.replies.append('{"question": "Who sells anvils in 2026?"}')
    await chat.ask(conversation)
    rewrite = chat.rewrites.complete_json

    async def slow_rewrite(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.2)
        return await rewrite(*args, **kwargs)

    chat.rewrites.complete_json = slow_rewrite  # type: ignore[method-assign]

    _, events = await chat.ask(conversation, question="And in 2026?")

    first_token = payload(events, "answer")["timings_ms"]["first_token"]
    assert first_token is not None and first_token >= 200


async def test_a_long_first_question_is_cut_at_a_word_for_the_title(chat: Chat) -> None:
    question = "What " + "does the anvil cost " * 6 + "in total?"
    chat.answers.replies.append("Anvils cost 40 EUR [1].")
    await chat.ask(await chat.start(), question=question)

    [listed] = (await chat.client("alice").get("/api/conversations")).json()

    assert listed["title"].endswith(" …") and len(listed["title"]) <= 82
    assert question.startswith(listed["title"].removesuffix(" …") + " ")


async def test_an_error_is_not_cached(chat: Chat) -> None:
    chat.answers.replies += [LLMError("down", transient=False), "Anvils [1]."]
    await chat.ask(await chat.start())

    _, events = await chat.ask(await chat.start())

    assert payload(events, "answer")["answer"] == "Anvils [1]."


async def test_a_reply_without_citations_is_not_cached(chat: Chat) -> None:
    chat.answers.replies += ["No citations.", "Anvils [1]."]
    await chat.ask(await chat.start())

    _, events = await chat.ask(await chat.start())

    assert payload(events, "answer")["answer"] == "Anvils [1]."


async def test_a_client_that_leaves_mid_stream_stores_nothing(app: FastAPI, chat: Chat) -> None:
    conversation = await chat.start()
    chat.answers.replies.append("Anvils sell [2].")
    body = json.dumps(QUESTION).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"/api/conversations/{conversation}/ask/stream",
        "raw_path": f"/api/conversations/{conversation}/ask/stream".encode(),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"x-user", b"alice")],
        "server": ("test", 80),
        "client": ("test", 1),
    }
    sent_request = False

    async def receive() -> dict[str, Any]:
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body" and b"event: token" in message.get("body", b""):
            raise OSError("the client went away")

    # What the server makes of the lost client is not under test, only what was stored.
    with contextlib.suppress(Exception):
        await app(scope, receive, send)

    assert await chat.conversations.messages("alice", uuid.UUID(conversation)) == []


# The agent (M8)


@dataclass
class AgentChat:
    chat: Chat
    routes: FakeLLM
    steps: FakeLLM


@pytest.fixture
def agent_chat(app: FastAPI, chat: Chat, retriever: StubRetriever, store: MemoryStore) -> AgentChat:
    routes, steps = FakeLLM([]), FakeLLM([])
    service = AgentService(
        Agent(as_task(steps, "agent"), load_prompt("agent"), AgentLimits()),
        AgentRouter(as_task(routes, "route"), load_prompt("route")),
        retriever,
        store,
    )
    app.dependency_overrides[get_agent] = lambda: service
    return AgentChat(chat, routes, steps)


def routed(route: str) -> str:
    return json.dumps({"reason": "It compares two years.", "route": route})


async def test_the_agent_s_steps_are_streamed_stored_and_read_back(agent_chat: AgentChat) -> None:
    chat = agent_chat.chat
    agent_chat.routes.replies.append(routed("agent"))
    agent_chat.steps.replies += [tool_call("search_docs", query="anvils"), "Anvils sell [1]."]
    conversation = await chat.start()

    _, events = await chat.ask(conversation)

    assert names(events) == [
        "route", "step", "tool_call", "tool_result", "step", "token", "token", "answer", "done",
    ]  # fmt: skip
    assert payload(events, "route") == {"reason": "It compares two years."}
    called, returned = payload(events, "tool_call"), payload(events, "tool_result")
    assert called["arguments"] == {"query": "anvils"}
    assert called["id"] == returned["id"] and returned["ok"] is True
    answer = payload(events, "answer")
    assert (answer["answer"], answer["prompt_version"]) == ("Anvils sell [1].", "agent-2")
    [stored] = answer["steps"]
    assert stored["step"] == 1 and stored["calls"][0]["name"] == "search_docs"
    messages = (
        await chat.client("alice").get(f"/api/conversations/{conversation}/messages")
    ).json()
    assert messages[1]["steps"] == answer["steps"]
    assert messages[0]["steps"] is None
    # The answer model never ran, and an agent's answer is not cached.
    assert chat.answers.calls == []
    agent_chat.routes.replies.append(routed("rag"))
    chat.answers.replies.append("Plain [1].")
    _, again = await chat.ask(await chat.start())
    assert payload(again, "answer")["cached"] is False


async def test_a_question_routed_to_plain_rag_streams_as_before(agent_chat: AgentChat) -> None:
    agent_chat.routes.replies.append(routed("rag"))
    agent_chat.chat.answers.replies.append("Anvils sell [1].")

    _, events = await agent_chat.chat.ask(await agent_chat.chat.start())

    assert names(events) == ["retrieval", "token", "token", "answer", "done"]
    assert payload(events, "answer")["steps"] is None


async def test_the_user_s_choice_skips_the_router(agent_chat: AgentChat) -> None:
    chat = agent_chat.chat
    agent_chat.steps.replies += [tool_call("search_docs", query="anvils"), "By steps [1]."]
    chat.answers.replies.append("By one search [1].")

    # Plain first, so a cached plain answer is there to be wrongly served to agent mode.
    _, plain = await chat.ask(await chat.start(), mode="rag")
    _, chosen = await chat.ask(await chat.start(), mode="agent")

    assert payload(chosen, "answer")["answer"] == "By steps [1]."
    assert payload(plain, "answer")["answer"] == "By one search [1]."
    assert agent_chat.routes.calls == []


async def test_a_router_that_fails_does_not_fail_the_question(agent_chat: AgentChat) -> None:
    agent_chat.routes.replies.append(LLMError("busy"))
    agent_chat.chat.answers.replies.append("Anvils sell [1].")

    _, events = await agent_chat.chat.ask(await agent_chat.chat.start())

    assert payload(events, "answer")["answer"] == "Anvils sell [1]."


async def test_the_gate_does_not_stop_a_request_for_the_agent(
    agent_chat: AgentChat, retriever: StubRetriever
) -> None:
    """ "Draft a ticket" is near no passage, and is still something the agent can do."""
    retriever.passages = [make_passage(1, similarity=0.1)]
    agent_chat.routes.replies.append(routed("agent"))
    draft = {"title": "Order anvils", "body": "Ten of them.", "priority": "low"}
    agent_chat.steps.replies += [tool_call("create_ticket", **draft), "I drafted a ticket."]

    _, events = await agent_chat.chat.ask(await agent_chat.chat.start())

    assert payload(events, "tool_result")["draft"] == draft
    assert payload(events, "answer")["answer"] == "I drafted a ticket."


async def test_a_failed_agent_run_stores_nothing(agent_chat: AgentChat) -> None:
    agent_chat.steps.replies += [
        tool_call("search_docs", query="anvils"),
        LLMError("no", status=400),
    ]
    conversation = await agent_chat.chat.start()

    _, events = await agent_chat.chat.ask(conversation, mode="agent")

    assert names(events)[-2:] == ["error", "done"]
    client = agent_chat.chat.client("alice")
    assert (await client.get(f"/api/conversations/{conversation}/messages")).json() == []
