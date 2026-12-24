"""A question asked in a conversation (#67): rewrite, answer cache, streamed answer, stored turn.

`ChatService.ask` yields the turn's steps as they happen; the API sends each as an event. The
steps, in order: `Rewritten` (follow-ups only), then one of

- a `CacheHit`;
- `Retrieval` and any `Token`s, from `QAService.stream`;
- `Routed` and the agent's events (agent/loop.py), when the router or the user chose the agent;

and last `Replied`, or `Paused` when the agent waits for the user's approval. A failure raises
instead.

The turn is stored only once its answer is final (D32): an error, or a caller that stops
reading, stores neither the question nor a half answer. A paused run is the exception (D36): its
question is stored with an empty answer and the approval it waits for, so that the conversation
still shows them after a reload or a restart. `resume` and `reject` fill the answer in.
"""

import asyncio
import dataclasses
import logging
import time
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from groundwork.agent.approvals import (
    Approval,
    ApprovalStore,
    approved_result,
    outcome_text,
)
from groundwork.agent.loop import (
    AgentEvent,
    AgentFinished,
    AgentPaused,
    StepStarted,
    ToolCalled,
    ToolReturned,
)
from groundwork.agent.service import AgentService
from groundwork.domain.models import SearchFilters
from groundwork.domain.users import User
from groundwork.llm.resilient import TokenBudget
from groundwork.qa.cache import AnswerCache, cache_key
from groundwork.qa.conversations import Conversation, ConversationStore, StoredMessage
from groundwork.qa.rewrite import QueryRewriter, Turn
from groundwork.qa.service import Answer, Finished, QAService, Refusal, Retrieval, Token
from groundwork.retrieval.indexes import IndexInfo, Publication

logger = logging.getLogger(__name__)

JSON = dict[str, Any]

# The conversation list shows the first question, cut at a word to about this many characters.
TITLE_CHARS = 80


def title_from(question: str) -> str:
    """A conversation's title: its first question, cut at a word boundary when long."""
    question = " ".join(question.split())
    if len(question) <= TITLE_CHARS:
        return question
    return question[:TITLE_CHARS].rsplit(" ", 1)[0] + " …"


@dataclass(frozen=True)
class Reply:
    """A checked answer as users see it, in the API's JSON: what is sent, stored in the
    conversation and cached. The API renders it once from an `Answer` (highlights included), so
    a stored or cached copy reads back exactly as it was sent. `model` is None when no model
    wrote it."""

    answer: str
    insufficient_evidence: bool
    refusal: Refusal | None
    sources: list[JSON]
    retrieved: list[JSON]
    model: str | None
    prompt_version: str

    def to_json(self) -> JSON:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: JSON) -> "Reply | None":
        """The reply a cache entry holds; None when the entry no longer fits."""
        if set(data) != {field.name for field in dataclasses.fields(cls)}:
            return None
        return cls(**data)


@dataclass(frozen=True)
class Timings:
    """Milliseconds. `first_token_ms` counts from the start of the request (QAService.stream)."""

    retrieval_ms: int = 0
    generation_ms: int = 0
    first_token_ms: int | None = None


@dataclass(frozen=True)
class TurnUsage:
    """What one answer cost, stored with it for operators. Token counts and cost are None when
    the LLM was not called, its provider does not report them, or the answer was cached."""

    model: str | None
    prompt_version: str
    cached: bool
    timings: Timings
    # The agent's steps (agent/loop.py), for an answer it wrote.
    steps: list[JSON] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None

    def to_json(self) -> JSON:
        usage = dataclasses.asdict(self)
        timings = usage.pop("timings")
        usage["timings_ms"] = {
            "retrieval": timings["retrieval_ms"],
            "generation": timings["generation_ms"],
            "first_token": timings["first_token_ms"],
        }
        return usage


@dataclass(frozen=True)
class Rewritten:
    """A follow-up and the standalone question searched for instead."""

    question: str
    rewritten: str


@dataclass(frozen=True)
class CacheHit:
    """The answer comes from the answer cache: no search, no tokens."""

    reply: Reply


@dataclass(frozen=True)
class Replied:
    """The final answer, stored as `message_id` in the conversation."""

    message_id: int
    reply: Reply
    timings: Timings
    cached: bool
    rewrite: str | None
    steps: list[JSON] | None = None


@dataclass(frozen=True)
class Paused:
    """The agent waits for a decision on `approval`. Its question is stored, and its answer will
    be `message_id`."""

    message_id: int
    approval: Approval
    rewrite: str | None
    steps: list[JSON]


@dataclass(frozen=True)
class Approved:
    """What was approved now exists, and its run resumes."""

    approval: Approval


@dataclass(frozen=True)
class Routed:
    """The agent takes the question, and why."""

    reason: str


ChatStep = (
    Rewritten
    | Retrieval
    | Token
    | CacheHit
    | Routed
    | StepStarted
    | ToolCalled
    | ToolReturned
    | Paused
    | Approved
    | Replied
)

# "auto" lets the router choose; the other two skip it.
Mode = Literal["auto", "rag", "agent"]


class PublishedIndex(Protocol):
    """Where answers come from: the active index and its latest publication (ChunkStore)."""

    @property
    def index(self) -> IndexInfo: ...

    async def publication(self) -> Publication: ...


class ChatService:
    def __init__(
        self,
        qa: QAService,
        rewriter: QueryRewriter,
        conversations: ConversationStore,
        published: PublishedIndex,
        *,
        render: Callable[[Answer], Reply],
        cache: AnswerCache | None = None,
        agent: AgentService | None = None,
        approvals: ApprovalStore | None = None,
    ) -> None:
        self._qa = qa
        self._rewriter = rewriter
        self._conversations = conversations
        self._published = published
        self._render = render
        self._cache = cache
        self._agent = agent
        self._approvals = approvals

    async def ask(
        self,
        user: User,
        conversation: Conversation,
        history: Sequence[StoredMessage],
        question: str,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
        *,
        mode: Mode = "auto",
        trace_id: str | None = None,
    ) -> AsyncGenerator[ChatStep]:
        """The turn's steps (see the module). Raises LLMError if a provider fails. Without an
        agent every `mode` is plain RAG."""
        # Time to first token counts from here, so it includes the rewrite and the cache lookup.
        started = time.perf_counter()
        budget = self._qa.new_budget()
        rewritten: str | None = None
        turns: list[Turn] = []
        if history:
            turns = [Turn(m.role, m.content) for m in history if m.content]
            rewritten = await self._rewriter.rewrite(question, turns, budget=budget)
            yield Rewritten(question, rewritten)

        # Follow-ups depend on their history, so only first questions are cached, and only plain
        # answers: the agent's depend on every search it chose to make.
        key = None
        if not history and mode != "agent":
            key = await self._cache_key(user, question, filters, top_k)
        if key is not None and (reply := await self._cached(key)) is not None:
            yield CacheHit(reply)
            usage = TurnUsage(reply.model, reply.prompt_version, cached=True, timings=Timings())
            message_id = await self._store(
                conversation, question, rewritten, reply, usage, trace_id
            )
            yield Replied(message_id, reply, Timings(), cached=True, rewrite=rewritten)
            return

        answer: Answer | None = None
        steps: list[JSON] | None = None
        async with aclosing(
            self._answer(
                user,
                rewritten or question,
                turns,
                filters,
                top_k,
                mode=mode,
                budget=budget,
                started=started,
            )
        ) as events:
            async for event in events:
                match event:
                    case Finished():
                        answer = event.answer
                    case AgentFinished():
                        answer, steps = event.answer, event.steps
                    case AgentPaused():
                        yield await asyncio.shield(
                            self._pause(user, conversation, question, rewritten, event, trace_id)
                        )
                        return
                    case _:
                        yield event
        assert answer is not None

        reply = self._render(answer)
        timings, usage = _costs(answer, steps)
        message_id = await self._store(conversation, question, rewritten, reply, usage, trace_id)
        if key is not None and steps is None and self._cacheable(answer):
            assert self._cache is not None
            await self._cache.put(key, reply.to_json())
        yield Replied(message_id, reply, timings, cached=False, rewrite=rewritten, steps=steps)

    async def _answer(
        self,
        user: User,
        question: str,
        turns: Sequence[Turn],
        filters: SearchFilters | None,
        top_k: int | None,
        *,
        mode: Mode,
        budget: TokenBudget | None,
        started: float,
    ) -> AsyncGenerator[Retrieval | Token | Finished | Routed | AgentEvent]:
        """The answer's events, from plain RAG or the agent. The router decides while the search
        runs, so a question it leaves to plain RAG waits only for the slower of the two. One it
        sends to the agent wastes that search."""
        agent = self._agent
        reason = "You chose agent mode."
        if agent is None or mode != "agent":
            routing = None
            if agent is not None and mode == "auto":
                routing = asyncio.create_task(agent.router.route(question, budget=budget))
            plain = self._qa.stream(
                question, filters, top_k, access=user.access, budget=budget, started=started
            )
            try:
                async with aclosing(plain) as steps:
                    async for step in steps:
                        if isinstance(step, Retrieval) and routing is not None:
                            decision = await routing
                            if decision.route == "agent":
                                reason = decision.reason
                                break
                        yield step
                    else:
                        return
            finally:
                if routing is not None:
                    routing.cancel()
        assert agent is not None
        yield Routed(reason)
        run = agent.run(
            question,
            turns,
            filters,
            access=user.access,
            # Without a place to store approvals a run must not pause.
            user=user if self._approvals is not None else None,
            started=started,
        )
        async with aclosing(run) as events:
            async for event in events:
                yield event

    async def _pause(
        self,
        user: User,
        conversation: Conversation,
        question: str,
        rewritten: str | None,
        paused: AgentPaused,
        trace_id: str | None,
    ) -> Paused:
        """Store the question, its answer still empty, and what the run asks approval for."""
        assert self._approvals is not None
        reply = self._render(paused.answer)
        _, usage = _costs(paused.answer, paused.steps)
        message_id = await self._store_turn(
            conversation, question, rewritten, reply, usage, trace_id
        )
        approval = await self._approvals.create(
            paused.thread_id,
            paused.request.kind,
            paused.request.draft,
            user_id=user.user_id,
            conversation_id=conversation.id,
            message_id=message_id,
        )
        return Paused(message_id, approval, rewritten, paused.steps)

    async def resume(
        self, user: User, approved: Approval, asked: dict[str, str]
    ) -> AsyncGenerator[ChatStep]:
        """Continue `user`'s run after `approved`, whose draft was `asked` when it paused. What
        was approved exists already, so this never fails: when the run can't finish, the answer
        says in our own words what was created."""
        assert self._agent is not None and self._approvals is not None
        assert approved.message_id is not None and approved.conversation_id is not None
        yield Approved(approved)
        message_id = approved.message_id
        messages = await self._conversations.messages(user.user_id, approved.conversation_id)
        questions = [m for m in messages or [] if m.role == "user" and m.id < message_id]
        question = (questions[-1].rewrite or questions[-1].content) if questions else ""
        steps: list[JSON] | None = None
        try:
            run = self._agent.resume(
                approved.thread_id, question, approved_result(approved, asked), user=user
            )
            async with aclosing(run) as events:
                async for event in events:
                    match event:
                        case AgentFinished(answer, steps):
                            reply = self._render(answer)
                            timings, usage = _costs(answer, steps)
                            await self._finish(message_id, reply, usage.to_json())
                            yield Replied(
                                message_id, reply, timings, cached=False, rewrite=None, steps=steps
                            )
                        case AgentPaused(thread_id, request, answer, steps):
                            _, usage = _costs(answer, steps)
                            # Before the answer is emptied: a stop between the two leaves one
                            # that waits, never a blank one.
                            approval = await self._approvals.create(
                                thread_id,
                                request.kind,
                                request.draft,
                                user_id=user.user_id,
                                conversation_id=approved.conversation_id,
                                message_id=message_id,
                            )
                            await self._finish(message_id, self._render(answer), usage.to_json())
                            yield Paused(message_id, approval, None, steps)
                        case _:
                            yield event
        except Exception:
            logger.exception("A run could not finish after its approval")
            yield await self._finish_in_words(approved)

    async def reject(self, rejected: Approval) -> None:
        """End the run of a rejected request."""
        if self._agent is not None:
            await self._agent.forget(rejected.thread_id)
        if rejected.message_id is not None:
            await self._finish_in_words(rejected)

    async def _finish_in_words(self, decided: Approval) -> Replied:
        """The answer when no model writes one: what the run's approvals came to."""
        assert self._approvals is not None
        assert decided.message_id is not None and decided.conversation_id is not None
        stored = await self._conversations.message(decided.message_id)
        usage = (stored.usage if stored else None) or {}
        every = await self._approvals.in_conversation(decided.conversation_id)
        text = outcome_text([a for a in every if a.thread_id == decided.thread_id])
        reply = Reply(text, False, None, [], [], None, usage.get("prompt_version") or "")
        await self._finish(decided.message_id, reply, usage)
        return Replied(
            decided.message_id,
            reply,
            Timings(),
            cached=False,
            rewrite=None,
            steps=usage.get("steps"),
        )

    async def _finish(self, message_id: int, reply: Reply, usage: JSON) -> None:
        await self._conversations.finish_message(
            message_id, reply.answer, sources=reply.sources, refusal=reply.refusal, usage=usage
        )

    def _cacheable(self, answer: Answer) -> bool:
        """Gate and model refusals are cached. A reply discarded for citing nothing is a failure
        worth asking again, and a fallback model's answer would be filed under the first model's
        name in the key."""
        if answer.refusal == "no_citations":
            return False
        return answer.model in ("", self._qa.model)

    async def _cache_key(
        self, user: User, question: str, filters: SearchFilters | None, top_k: int | None
    ) -> str | None:
        if self._cache is None:
            return None
        # Read fresh: the store's index info is a startup snapshot, stale after a publish.
        publication = await self._published.publication()
        return cache_key(
            groups=user.groups,
            question=question,
            filters=filters,
            top_k=self._qa.effective_top_k(top_k),
            index_id=self._published.index.id,
            generation=publication.generation,
            prompt_version=self._qa.prompt_version,
            model=self._qa.model,
        )

    async def _cached(self, key: str) -> Reply | None:
        assert self._cache is not None
        entry = await self._cache.get(key)
        if entry is None:
            return None
        reply = Reply.from_json(entry)
        if reply is None:
            logger.warning("Ignored an answer-cache entry that no longer fits a reply")
        return reply

    async def _store(
        self,
        conversation: Conversation,
        question: str,
        rewritten: str | None,
        reply: Reply,
        usage: TurnUsage,
        trace_id: str | None,
    ) -> int:
        """Store the question and its answer; the answer's message id. Shielded, so a caller
        that leaves while it runs cannot store the question without its answer."""
        return await asyncio.shield(
            self._store_turn(conversation, question, rewritten, reply, usage, trace_id)
        )

    async def _store_turn(
        self,
        conversation: Conversation,
        question: str,
        rewritten: str | None,
        reply: Reply,
        usage: TurnUsage,
        trace_id: str | None,
    ) -> int:
        await self._conversations.add_message(
            conversation.id, "user", question, rewrite=rewritten, trace_id=trace_id
        )
        stored = await self._conversations.add_message(
            conversation.id,
            "assistant",
            reply.answer,
            sources=reply.sources,
            refusal=reply.refusal,
            usage=usage.to_json(),
            trace_id=trace_id,
        )
        # The server names a conversation after its first question; clients send no title.
        if conversation.title is None:
            await self._conversations.set_title_if_empty(conversation.id, title_from(question))
        return stored.id


def _costs(answer: Answer, steps: list[JSON] | None) -> tuple[Timings, TurnUsage]:
    timings = Timings(answer.retrieval_ms, answer.generation_ms, answer.first_token_ms)
    return timings, TurnUsage(
        answer.model or None,
        answer.prompt_version,
        cached=False,
        timings=timings,
        steps=steps,
        input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens,
        cost_usd=answer.cost_usd,
    )
