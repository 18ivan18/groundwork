"""What the agent may only do with a person's approval (M9): approve or reject a paused run, the
tickets that came of it, and the user's long-term memories.

A run, ticket or memory of another user's is a 404 identical to a missing one. An admin is the
exception for tickets: they see and may decide everyone's.
"""

from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, status
from fastapi import Path as PathParam
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from groundwork.agent.approvals import AlreadyDecidedError, Approval, ApprovalStore
from groundwork.agent.tools import REQUEST_MODELS, problems
from groundwork.api import sse
from groundwork.api.background import detached
from groundwork.api.deps import ApprovalsDep, ChatDep, ContainerDep, CurrentUser, MemoriesDep
from groundwork.api.routes_conversations import approval_response, events
from groundwork.api.schemas import (
    ApprovalResponse,
    ApproveRequest,
    ErrorResponse,
    MemoryResponse,
    RejectRequest,
)
from groundwork.domain.users import User
from groundwork.qa.chat import ChatStep

router = APIRouter(tags=["agent"])

ThreadId = Annotated[str, PathParam(max_length=64, description="An approval's `thread_id`.")]
RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse, "description": "No such run that this user may decide on."},
    409: {
        "model": ErrorResponse,
        "description": "Already approved or rejected, or not the request waiting now.",
    },
}


async def _pending(
    approvals: ApprovalStore, thread_id: str, approval_id: int, user: User
) -> Approval:
    """The run's request that waits now, if it is the one the user was shown. A run may ask again
    once approved, and a repeated click or an old tab must not decide what nobody has seen."""
    approval = await approvals.latest(thread_id, user=user)
    if approval is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Nothing here is waiting for you.")
    if approval.id != approval_id or approval.status != "pending":
        raise HTTPException(status.HTTP_409_CONFLICT, "This was already approved or rejected.")
    return approval


async def _only_the_decision(steps: AsyncGenerator[ChatStep]) -> AsyncGenerator[ChatStep]:
    """The first step, which says what was created. The rest is the run of the user it belongs to:
    their question's answer, sources and memories are not the admin's to read."""
    async with aclosing(steps) as each:
        async for step in each:
            yield step
            return


@router.post(
    "/agent/{thread_id}/approve",
    summary="Approve what the agent asks to do",
    description=(
        "Creates the ticket or memory, edited or as drafted, and resumes the run. The response "
        "is the rest of the run as server-sent events: `approved` with the ticket's number, "
        "then, as `ask/stream` sends them, the call's `tool_result`, further steps, `answer` (or "
        "another `approval`) and `done`. The run finishes and is stored even if the client "
        "leaves. An admin deciding another user's ticket gets only `approved` and `done`."
    ),
    response_class=StreamingResponse,
    responses={
        **RESPONSES,
        200: {"content": {sse.MEDIA_TYPE: {}}, "description": "The rest of the run's events."},
    },
)
async def approve(
    thread_id: ThreadId,
    approvals: ApprovalsDep,
    chat: ChatDep,
    container: ContainerDep,
    user: CurrentUser,
    body: ApproveRequest,
) -> StreamingResponse:
    approval = await _pending(approvals, thread_id, body.approval_id, user)
    owner = container.users.get(approval.user_id)
    if owner is None:
        # The run would continue as someone who no longer exists.
        raise HTTPException(status.HTTP_409_CONFLICT, "The user it was drafted for is gone.")
    draft = approval.draft
    if body.draft is not None:
        try:
            draft = REQUEST_MODELS[approval.kind].model_validate(body.draft).model_dump()
        except ValidationError as error:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, problems(error)) from error
    try:
        approved = await approvals.approve(approval, by=user, draft=draft)
    except AlreadyDecidedError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error
    steps = detached(chat.resume(owner, approved, approval.draft))
    if user.user_id != owner.user_id:
        steps = _only_the_decision(steps)
    return StreamingResponse(
        events(steps, user.user_id), media_type=sse.MEDIA_TYPE, headers=sse.HEADERS
    )


@router.post(
    "/agent/{thread_id}/reject",
    summary="Reject what the agent asks to do",
    description="Nothing is created and the run ends. The draft is kept with the reason.",
    responses=RESPONSES,
)
async def reject(
    thread_id: ThreadId,
    approvals: ApprovalsDep,
    chat: ChatDep,
    user: CurrentUser,
    body: RejectRequest,
) -> ApprovalResponse:
    approval = await _pending(approvals, thread_id, body.approval_id, user)
    try:
        rejected = await approvals.reject(approval, by=user, reason=body.reason or None)
    except AlreadyDecidedError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error
    await chat.reject(rejected)
    return approval_response(rejected, user_id=user.user_id)


@router.get(
    "/tickets",
    summary="List tickets and drafts",
    description=(
        "Tickets drafted for the user, newest first: waiting, created and rejected. An admin's "
        "list holds everyone's. At most 500."
    ),
)
async def list_tickets(approvals: ApprovalsDep, user: CurrentUser) -> list[ApprovalResponse]:
    return [
        approval_response(approval, user_id=user.user_id)
        for approval in await approvals.tickets(user)
    ]


@router.get(
    "/memories",
    summary="List your memories",
    description="What the user asked the agent to remember, newest first. Nobody else sees them.",
)
async def list_memories(memories: MemoriesDep, user: CurrentUser) -> list[MemoryResponse]:
    return [
        MemoryResponse(
            id=m.id,
            content=m.content,
            source=m.source,
            conversation_title=m.conversation_title,
            created_at=m.created_at,
        )
        for m in await memories.list(user.user_id)
    ]


@router.delete(
    "/memories/{memory_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a memory",
    description="The agent's next answer no longer knows it.",
    responses={404: {"model": ErrorResponse, "description": "No such memory of this user's."}},
)
async def delete_memory(
    memory_id: Annotated[int, PathParam(ge=1, le=2**63 - 1)],
    memories: MemoriesDep,
    user: CurrentUser,
) -> None:
    if not await memories.delete(user.user_id, memory_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Memory not found.")
