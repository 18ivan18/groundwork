"""Conversations (#65): start one, list them, read one's messages, and ask in one (#67).

A user sees only their own. Another user's conversation is a 404 identical to a missing one, so
an id reveals nothing about whether it exists.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, status
from fastapi import Path as PathParam
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from groundwork.api import sse
from groundwork.api.deps import (
    AnswerCacheDep,
    ContainerDep,
    ConversationsDep,
    CurrentUser,
    QAServiceDep,
    RewriterDep,
)
from groundwork.api.routes_ask import to_filters, to_passage, to_source
from groundwork.api.schemas import (
    AnswerEvent,
    AskRequest,
    ConversationCreate,
    ConversationResponse,
    ErrorEvent,
    ErrorResponse,
    MessageResponse,
    RetrievalEvent,
    RewriteEvent,
    SourceResponse,
    StreamTimings,
    TokenEvent,
)
from groundwork.domain.models import SearchFilters
from groundwork.domain.users import User
from groundwork.llm.base import LLMError
from groundwork.observability.tracing import request_id
from groundwork.qa.cache import AnswerCache, cache_key
from groundwork.qa.conversations import Conversation, ConversationStore, StoredMessage
from groundwork.qa.rewrite import QueryRewriter, Turn
from groundwork.qa.service import Answer, Finished, QAService, Retrieval, Token
from groundwork.retrieval.store import ChunkStore

logger = logging.getLogger(__name__)

router = APIRouter(tags=["conversations"])

ConversationId = Annotated[UUID, PathParam(description="The `id` from the conversation list.")]
NOT_FOUND_DETAIL = "Conversation not found."
NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse, "description": "No such conversation of this user's."}
}


def conversation_response(conversation: Conversation) -> ConversationResponse:
    return ConversationResponse(
        id=conversation.id, title=conversation.title, created_at=conversation.created_at
    )


def message_response(message: StoredMessage) -> MessageResponse:
    # Usage and the trace id are for operators; the chat gets what it shows.
    return MessageResponse(
        id=message.id,
        role=message.role,
        content=message.content,
        rewrite=message.rewrite,
        sources=(
            None
            if message.sources is None
            else [SourceResponse.model_validate(source) for source in message.sources]
        ),
        refusal=message.refusal,
        created_at=message.created_at,
    )


@router.post(
    "/conversations",
    status_code=status.HTTP_201_CREATED,
    summary="Start a conversation",
    description="An empty conversation of the user's. Ask in it with its `ask/stream` route.",
)
async def create_conversation(
    conversations: ConversationsDep, user: CurrentUser, body: ConversationCreate | None = None
) -> ConversationResponse:
    title = body.title if body is not None and body.title else None
    return conversation_response(await conversations.create(user.user_id, title))


@router.get(
    "/conversations",
    summary="List conversations",
    description="The user's own conversations, the most recently active first.",
)
async def list_conversations(
    conversations: ConversationsDep, user: CurrentUser
) -> list[ConversationResponse]:
    return [conversation_response(c) for c in await conversations.list(user.user_id)]


@router.get(
    "/conversations/{conversation_id}/messages",
    summary="Read a conversation",
    description="Its questions and answers, oldest first. Only the user who started it sees it.",
    responses=NOT_FOUND,
)
async def list_messages(
    conversation_id: ConversationId, conversations: ConversationsDep, user: CurrentUser
) -> list[MessageResponse]:
    messages = await conversations.messages(user.user_id, conversation_id)
    if messages is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, NOT_FOUND_DETAIL)
    return [message_response(message) for message in messages]


# Safe for users whatever went wrong: provider text never reaches them (it can quote a key).
LLM_FAILED = "The language model could not answer just now. Try again shortly."
FAILED = "Something went wrong while answering. Try again shortly."
# The conversation list shows the first question, cut to this many characters.
TITLE_CHARS = 80
# The answer event's fields a cache entry holds; the rest belong to the request that asked.
_CACHED_FIELDS = {
    "answer",
    "insufficient_evidence",
    "refusal",
    "sources",
    "retrieved",
    "model",
    "prompt_version",
}
_NOT_TIMED = StreamTimings(retrieval=0, generation=0, first_token=None)


def title_from(question: str) -> str:
    if len(question) <= TITLE_CHARS:
        return question
    return question[:TITLE_CHARS].rsplit(" ", 1)[0] + " …"


@dataclass(frozen=True)
class _Ask:
    """One streamed question and everything answering it needs."""

    question: str
    filters: SearchFilters | None
    top_k: int | None
    user: User
    conversation: Conversation
    history: list[StoredMessage]
    service: QAService
    rewriter: QueryRewriter
    cache: AnswerCache | None
    store: ChunkStore
    conversations: ConversationStore
    trace_id: str | None

    async def events(self) -> AsyncIterator[bytes]:
        """The answer's events, then `done`. A failure ends them with a safe `error` instead of
        `answer`; the real error is logged. Nothing is stored unless the answer is final, so an
        error, or a client that leaves, stores no half answer."""
        try:
            async with aclosing(self._answer()) as events:
                async for chunk in events:
                    yield chunk
        except LLMError as error:
            logger.error("Streamed answer failed: %s", error, exc_info=error.__cause__ or error)
            yield sse.event("error", ErrorEvent(message=LLM_FAILED))
        except Exception:
            logger.exception("Streamed answer failed")
            yield sse.event("error", ErrorEvent(message=FAILED))
        yield sse.event("done", {})

    async def _answer(self) -> AsyncGenerator[bytes]:
        budget = self.service.new_budget()
        rewritten: str | None = None
        if self.history:
            turns = [Turn(m.role, m.content) for m in self.history if m.content]
            rewritten = await self.rewriter.rewrite(self.question, turns, budget=budget)
            yield sse.event("rewrite", RewriteEvent(question=self.question, rewritten=rewritten))

        key = await self._cache_key()
        if key is not None and (hit := await self._cached(key)) is not None:
            gate: Literal["passed", "refused"] = "refused" if hit.refusal == "gate" else "passed"
            retrieved = RetrievalEvent(passages=hit.retrieved, gate=gate, cached=True)
            yield sse.event("retrieval", retrieved)
            usage: dict[str, Any] = {
                "model": hit.model,
                "prompt_version": hit.prompt_version,
                "cached": True,
            }
            message_id = await self._store(hit, rewritten, usage)
            yield sse.event("answer", hit.model_copy(update={"message_id": message_id}))
            return

        answer: Answer | None = None
        stream = self.service.stream(
            rewritten or self.question,
            self.filters,
            self.top_k,
            access=self.user.access,
            budget=budget,
        )
        async with aclosing(stream) as steps:
            async for step in steps:
                match step:
                    case Retrieval(passages, _, passed_gate):
                        retrieval = RetrievalEvent(
                            passages=[to_passage(p) for p in passages],
                            gate="passed" if passed_gate else "refused",
                            cached=False,
                        )
                        yield sse.event("retrieval", retrieval)
                    case Token(text):
                        yield sse.event("token", TokenEvent(text=text))
                    case Finished(finished):
                        answer = finished
        assert answer is not None

        response = AnswerEvent(
            message_id=0,
            answer=answer.text,
            insufficient_evidence=answer.insufficient_evidence,
            refusal=answer.refusal,
            sources=[to_source(source, answer.text) for source in answer.sources],
            retrieved=[to_passage(passage) for passage in answer.retrieved],
            timings_ms=StreamTimings(
                retrieval=answer.retrieval_ms,
                generation=answer.generation_ms,
                first_token=answer.first_token_ms,
            ),
            model=answer.model or None,
            prompt_version=answer.prompt_version,
            cached=False,
            rewrite=rewritten,
        )
        usage = {
            "input_tokens": answer.input_tokens,
            "output_tokens": answer.output_tokens,
            "cost_usd": answer.cost_usd,
            "model": answer.model or None,
            "prompt_version": answer.prompt_version,
            "timings_ms": response.timings_ms.model_dump(),
            "cached": False,
        }
        message_id = await self._store(response, rewritten, usage)
        # A reply discarded for citing nothing is a failure worth asking again, not an answer.
        if key is not None and self.cache is not None and answer.refusal != "no_citations":
            await self.cache.put(key, response.model_dump(mode="json", include=_CACHED_FIELDS))
        yield sse.event("answer", response.model_copy(update={"message_id": message_id}))

    async def _cache_key(self) -> str | None:
        """The answer-cache key, or None when this question is not cached: follow-ups depend on
        their history, and the key has no place for filters or a top_k."""
        if self.cache is None or self.history or self.filters is not None or self.top_k:
            return None
        # Read fresh: the store's index info is a startup snapshot, stale after a publish.
        publication = await self.store.publication()
        return cache_key(
            groups=self.user.groups,
            question=self.question,
            index_id=self.store.index.id,
            generation=publication.generation,
            prompt_version=self.service.prompt_version,
            model=self.service.model,
        )

    async def _cached(self, key: str) -> AnswerEvent | None:
        assert self.cache is not None
        entry = await self.cache.get(key)
        if entry is None:
            return None
        request = {"message_id": 0, "timings_ms": _NOT_TIMED, "cached": True, "rewrite": None}
        try:
            return AnswerEvent.model_validate({**entry, **request})
        except ValidationError:
            logger.warning("Ignored an answer-cache entry that no longer fits the answer event")
            return None

    async def _store(
        self, response: AnswerEvent, rewritten: str | None, usage: dict[str, Any]
    ) -> int:
        """Store the question and its answer; the answer's message id. Shielded, so a client
        that leaves while it runs cannot store the question without its answer."""
        return await asyncio.shield(self._store_turn(response, rewritten, usage))

    async def _store_turn(
        self, response: AnswerEvent, rewritten: str | None, usage: dict[str, Any]
    ) -> int:
        conversation_id = self.conversation.id
        await self.conversations.add_message(
            conversation_id, "user", self.question, rewrite=rewritten, trace_id=self.trace_id
        )
        stored = await self.conversations.add_message(
            conversation_id,
            "assistant",
            response.answer,
            # Every SourceResponse field, so the snapshot reads back as one.
            sources=[source.model_dump(mode="json") for source in response.sources],
            refusal=response.refusal,
            usage=usage,
            trace_id=self.trace_id,
        )
        if self.conversation.title is None:
            await self.conversations.set_title_if_empty(conversation_id, title_from(self.question))
        return stored.id


@router.post(
    "/conversations/{conversation_id}/ask/stream",
    summary="Ask in a conversation, streamed",
    description=(
        "Server-sent events, each `event: <name>` and one line of JSON:\\n\\n"
        "1. `rewrite` (follow-ups only): the standalone question searched for.\\n"
        "2. `retrieval`: the passages, whether the relevance gate passed, whether cached.\\n"
        "3. `token`s: the model's raw text, a preview. None when gated or cached.\\n"
        "4. `answer`: the checked answer, which replaces the preview; or `error`, a message "
        "safe to show, at any point.\\n"
        "5. `done`, always last.\\n\\n"
        "The question and answer are stored in the conversation once the answer is final. "
        "First questions without filters are answered from the answer cache when the same "
        "user groups asked them of the same index generation."
    ),
    response_class=StreamingResponse,
    responses={
        **NOT_FOUND,
        200: {"content": {sse.MEDIA_TYPE: {}}, "description": "The answer's events."},
    },
)
async def ask_stream(
    conversation_id: ConversationId,
    request: AskRequest,
    conversations: ConversationsDep,
    service: QAServiceDep,
    rewriter: RewriterDep,
    cache: AnswerCacheDep,
    container: ContainerDep,
    user: CurrentUser,
) -> StreamingResponse:
    # Before the stream opens, so a missing conversation is a plain 404.
    conversation = await conversations.get(user.user_id, conversation_id)
    history = await conversations.messages(user.user_id, conversation_id)
    if conversation is None or history is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, NOT_FOUND_DETAIL)
    ask = _Ask(
        question=request.question,
        filters=to_filters(request),
        top_k=request.top_k,
        user=user,
        conversation=conversation,
        history=history,
        service=service,
        rewriter=rewriter,
        cache=cache,
        store=container.store,
        conversations=conversations,
        # Read here: the events are sent after the request middleware has reset it.
        trace_id=request_id.get(),
    )
    return StreamingResponse(ask.events(), media_type=sse.MEDIA_TYPE, headers=sse.HEADERS)
