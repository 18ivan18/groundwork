"""Conversations (#65): start one, list them, read one's messages, and ask in one (#67).

A user sees only their own. Another user's conversation is a 404 identical to a missing one, so
an id reveals nothing about whether it exists.
"""

import logging
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import aclosing
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, status
from fastapi import Path as PathParam
from fastapi.responses import StreamingResponse

from groundwork.agent.approvals import Approval
from groundwork.agent.loop import StepStarted, ToolCalled, ToolReturned
from groundwork.agent.model_call import step_record
from groundwork.api import sse
from groundwork.api.answers import to_passage
from groundwork.api.deps import ChatDep, ConversationsDep, CurrentUser, OptionalApprovalsDep
from groundwork.api.routes_ask import to_filters
from groundwork.api.schemas import (
    AnswerEvent,
    ApprovalEvent,
    ApprovalResponse,
    AskStreamRequest,
    ConversationCreate,
    ConversationResponse,
    ErrorEvent,
    ErrorResponse,
    MessageResponse,
    RetrievalEvent,
    RewriteEvent,
    RouteEvent,
    SourceResponse,
    StepEvent,
    StreamTimings,
    TicketDraft,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from groundwork.llm.base import LLMError
from groundwork.observability.tracing import request_id
from groundwork.qa.chat import Approved, CacheHit, ChatStep, Paused, Replied, Rewritten, Routed
from groundwork.qa.conversations import Conversation, StoredMessage
from groundwork.qa.service import Retrieval, Token

logger = logging.getLogger(__name__)

router = APIRouter(tags=["conversations"])

ConversationId = Annotated[UUID, PathParam(description="The `id` from the conversation list.")]
NOT_FOUND_DETAIL = "Conversation not found."
WAITING_DETAIL = "Approve or reject the agent's draft in this conversation first."
NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse, "description": "No such conversation of this user's."}
}


def conversation_response(
    conversation: Conversation, *, waiting: bool = False
) -> ConversationResponse:
    return ConversationResponse(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at,
        awaiting_approval=waiting,
    )


def approval_response(approval: Approval, *, user_id: str) -> ApprovalResponse:
    """As `user_id` sees it. An admin sees others' tickets, not their conversations."""
    ticket = approval.kind == "ticket"
    return ApprovalResponse(
        id=approval.id,
        thread_id=approval.thread_id,
        kind=approval.kind,
        status=approval.status,
        ticket=TicketDraft.model_validate(approval.draft) if ticket else None,
        memory=None if ticket else approval.draft["content"],
        ticket_id=approval.ticket_id,
        drafted_for=approval.user_id,
        conversation_id=approval.conversation_id if approval.user_id == user_id else None,
        decided_by=approval.decided_by,
        reason=approval.reason,
        created_at=approval.created_at,
        decided_at=approval.decided_at,
    )


def message_response(
    message: StoredMessage, approvals: Sequence[ApprovalResponse] = ()
) -> MessageResponse:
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
        steps=(message.usage or {}).get("steps"),
        approvals=list(approvals),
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
    conversations: ConversationsDep, approvals: OptionalApprovalsDep, user: CurrentUser
) -> list[ConversationResponse]:
    waiting = await approvals.waiting(user.user_id) if approvals is not None else set()
    return [
        conversation_response(c, waiting=c.id in waiting)
        for c in await conversations.list(user.user_id)
    ]


@router.get(
    "/conversations/{conversation_id}/messages",
    summary="Read a conversation",
    description="Its questions and answers, oldest first. Only the user who started it sees it.",
    responses=NOT_FOUND,
)
async def list_messages(
    conversation_id: ConversationId,
    conversations: ConversationsDep,
    approvals: OptionalApprovalsDep,
    user: CurrentUser,
) -> list[MessageResponse]:
    messages = await conversations.messages(user.user_id, conversation_id)
    if messages is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, NOT_FOUND_DETAIL)
    asked: dict[int | None, list[ApprovalResponse]] = {}
    if approvals is not None:
        for approval in await approvals.in_conversation(conversation_id):
            response = approval_response(approval, user_id=user.user_id)
            asked.setdefault(approval.message_id, []).append(response)
    return [message_response(message, asked.get(message.id, ())) for message in messages]


# Safe for users whatever went wrong: provider text never reaches them (it can quote a key).
LLM_FAILED = "The language model could not answer just now. Try again shortly."
FAILED = "Something went wrong while answering. Try again shortly."


def to_event(step: ChatStep, user_id: str) -> bytes:
    """A step of the turn as its server-sent event, for `user_id`."""
    match step:
        case Rewritten(question, rewritten):
            return sse.event("rewrite", RewriteEvent(question=question, rewritten=rewritten))
        case Retrieval(passages, _, passed_gate):
            return sse.event(
                "retrieval",
                RetrievalEvent(
                    passages=[to_passage(passage) for passage in passages],
                    gate="passed" if passed_gate else "refused",
                    cached=False,
                ),
            )
        case CacheHit(reply):
            return sse.event(
                "retrieval",
                RetrievalEvent.model_validate(
                    {
                        "passages": reply.retrieved,
                        "gate": "refused" if reply.refusal == "gate" else "passed",
                        "cached": True,
                    }
                ),
            )
        case Token(text):
            return sse.event("token", TokenEvent(text=text))
        case Routed(reason):
            return sse.event("route", RouteEvent(reason=reason))
        case StepStarted(number, worker):
            return sse.event("step", StepEvent(step=number, worker=worker))
        case ToolCalled(number, call):
            return sse.event(
                "tool_call",
                ToolCallEvent(step=number, id=call.id, name=call.name, arguments=dict(call.input)),
            )
        case ToolReturned(number, result):
            [record] = step_record(number, [result])["calls"]
            return sse.event("tool_result", ToolResultEvent(step=number, **record))
        case Approved(approval):
            return sse.event("approved", approval_response(approval, user_id=user_id))
        case Paused(message_id, approval, rewrite, steps):
            return sse.event(
                "approval",
                ApprovalEvent.model_validate(
                    {
                        "message_id": message_id,
                        "approval": approval_response(approval, user_id=user_id),
                        "rewrite": rewrite,
                        "steps": steps,
                    }
                ),
            )
        case Replied(message_id, reply, timings, cached, rewrite, steps):
            timings_ms = StreamTimings(
                retrieval=timings.retrieval_ms,
                generation=timings.generation_ms,
                first_token=timings.first_token_ms,
            )
            return sse.event(
                "answer",
                AnswerEvent.model_validate(
                    {
                        **reply.to_json(),
                        "message_id": message_id,
                        "timings_ms": timings_ms,
                        "cached": cached,
                        "rewrite": rewrite,
                        "steps": steps,
                    }
                ),
            )


async def events(steps: AsyncGenerator[ChatStep], user_id: str) -> AsyncIterator[bytes]:
    """The turn's events, then `done`. A failure ends them with a safe `error` instead of
    `answer`; the real error is logged. A client that leaves closes `steps`, which stores
    nothing unfinished."""
    try:
        async with aclosing(steps) as each:
            async for step in each:
                yield to_event(step, user_id)
    except LLMError as error:
        logger.error("Streamed answer failed: %s", error, exc_info=error.__cause__ or error)
        yield sse.event("error", ErrorEvent(message=LLM_FAILED))
    except Exception:
        logger.exception("Streamed answer failed")
        yield sse.event("error", ErrorEvent(message=FAILED))
    yield sse.event("done", {})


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
        "When the agent answers, a `route` event with the reason takes the place of `retrieval`. "
        "Then each step is a `step`, its `token`s, a `tool_call` per tool and, once all have "
        "finished, a `tool_result` for each. The last step calls no tool: its tokens preview the "
        "answer.\\n\\n"
        "When the agent wants to create something, `approval` takes the place of `answer`: the "
        "run waits for `POST /api/agent/{thread_id}/approve` or `/reject`, and until then the "
        "conversation takes no other question (409).\\n\\n"
        "The question and answer are stored in the conversation once the answer is final. "
        "First questions are answered from the answer cache when the same user groups asked "
        "them, with the same filters and `top_k`, of the same index generation."
    ),
    response_class=StreamingResponse,
    responses={
        **NOT_FOUND,
        409: {"model": ErrorResponse, "description": "The conversation waits for a decision."},
        200: {"content": {sse.MEDIA_TYPE: {}}, "description": "The answer's events."},
    },
)
async def ask_stream(
    conversation_id: ConversationId,
    request: AskStreamRequest,
    conversations: ConversationsDep,
    approvals: OptionalApprovalsDep,
    chat: ChatDep,
    user: CurrentUser,
) -> StreamingResponse:
    # Before the stream opens, so a missing conversation is a plain 404.
    conversation = await conversations.get(user.user_id, conversation_id)
    history = await conversations.messages(user.user_id, conversation_id)
    if conversation is None or history is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, NOT_FOUND_DETAIL)
    if approvals is not None and conversation_id in await approvals.waiting(user.user_id):
        raise HTTPException(status.HTTP_409_CONFLICT, WAITING_DETAIL)
    steps = chat.ask(
        user,
        conversation,
        history,
        request.question,
        to_filters(request),
        request.top_k,
        mode=request.mode,
        # Read here: the events are sent after the request middleware has reset it.
        trace_id=request_id.get(),
    )
    return StreamingResponse(
        events(steps, user.user_id), media_type=sse.MEDIA_TYPE, headers=sse.HEADERS
    )
