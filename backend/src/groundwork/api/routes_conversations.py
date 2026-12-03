"""Conversations (#65): start one, list them, read one's messages.

A user sees only their own. Another user's conversation is a 404 identical to a missing one, so
an id reveals nothing about whether it exists.
"""

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, status
from fastapi import Path as PathParam

from groundwork.api.deps import ConversationsDep, CurrentUser
from groundwork.api.schemas import (
    ConversationCreate,
    ConversationResponse,
    ErrorResponse,
    MessageResponse,
    SourceResponse,
)
from groundwork.qa.conversations import Conversation, StoredMessage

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
