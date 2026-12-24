"""FastAPI dependencies."""

from typing import Annotated, cast

from fastapi import Depends, HTTPException, Request, status

from groundwork.agent.approvals import ApprovalStore
from groundwork.agent.service import AgentService
from groundwork.agent.user_memories import UserMemoryStore
from groundwork.api.answers import render_reply
from groundwork.auth import Authenticator, UnauthenticatedError
from groundwork.config import Settings
from groundwork.container import Container, Services, ServicesSource
from groundwork.domain.users import User
from groundwork.ingestion.uploads import UploadService
from groundwork.lab import LabRetrievers
from groundwork.library import LibraryService
from groundwork.qa.cache import AnswerCache
from groundwork.qa.chat import ChatService
from groundwork.qa.conversations import ConversationStore
from groundwork.qa.rewrite import QueryRewriter
from groundwork.qa.service import QAService
from groundwork.retrieval.store import ChunkStore


# app.state is untyped; main.py is the only writer, so these casts are safe.
def get_container(request: Request) -> Container:
    return cast(Container, request.app.state.container)


def get_settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def get_user(request: Request) -> User:
    authenticator = cast(Authenticator, request.app.state.authenticator)
    try:
        return authenticator.authenticate(request.headers)
    except UnauthenticatedError as error:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(error)) from error


def require_admin(request: Request) -> User:
    """The admin, for admin-only routes. Anyone else, signed in or not, gets exactly what an
    unknown route gives, so the routes' existence is not revealed (rule 8)."""
    user = get_optional_user(request)
    if user is None or not user.is_admin:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not Found")
    return user


def get_optional_user(request: Request) -> User | None:
    """The user, or None without a valid `X-User`: for routes that also answer anonymously."""
    authenticator = cast(Authenticator, request.app.state.authenticator)
    try:
        return authenticator.authenticate(request.headers)
    except UnauthenticatedError:
        return None


async def get_services(request: Request) -> Services | None:
    """The services of the index active now, read once per request so that everything a request
    does uses one index. None when the lifespan did not run (tests that override what needs it)."""
    source = cast(ServicesSource | None, request.app.state.services)
    return None if source is None else await source.current()


ServicesDep = Annotated[Services | None, Depends(get_services)]


def get_store(request: Request, services: ServicesDep) -> ChunkStore:
    return get_container(request).store if services is None else services.store


def get_qa_service(services: ServicesDep) -> QAService:
    assert services is not None, "The lifespan builds the QA service"
    return services.qa


def get_upload_service(services: ServicesDep) -> UploadService:
    assert services is not None, "The lifespan builds the upload service"
    return services.uploads


def get_conversations(request: Request) -> ConversationStore:
    conversations = get_container(request).conversations
    if conversations is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Conversations are not available.")
    return conversations


def get_approvals(request: Request) -> ApprovalStore:
    approvals = get_container(request).approvals
    if approvals is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Approvals are not available.")
    return approvals


def get_optional_approvals(request: Request) -> ApprovalStore | None:
    return get_container(request).approvals


def get_memories(request: Request) -> UserMemoryStore:
    memories = get_container(request).memories
    if memories is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Memories are not available.")
    return memories


def get_agent(services: ServicesDep) -> AgentService | None:
    """None when no model is configured for it."""
    return None if services is None else services.agent


def get_rewriter(request: Request) -> QueryRewriter:
    return cast(QueryRewriter, request.app.state.rewriter)


def get_answer_cache(request: Request) -> AnswerCache | None:
    """None without a database: answers are then never cached."""
    return get_container(request).answer_cache


StoreDep = Annotated[ChunkStore, Depends(get_store)]


def get_library(request: Request, store: StoreDep) -> LibraryService:
    container = get_container(request)
    return LibraryService(store, container.jobs, data_dir=container.settings.data_dir)


def get_lab(request: Request) -> LabRetrievers:
    lab = cast(LabRetrievers | None, getattr(request.app.state, "lab", None))
    if lab is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The lab needs the database.")
    return lab


CurrentUser = Annotated[User, Depends(get_user)]
AdminUser = Annotated[User, Depends(require_admin)]
LabDep = Annotated[LabRetrievers, Depends(get_lab)]
OptionalUser = Annotated[User | None, Depends(get_optional_user)]
LibraryDep = Annotated[LibraryService, Depends(get_library)]
ContainerDep = Annotated[Container, Depends(get_container)]
ConversationsDep = Annotated[ConversationStore, Depends(get_conversations)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
QAServiceDep = Annotated[QAService, Depends(get_qa_service)]
UploadServiceDep = Annotated[UploadService, Depends(get_upload_service)]
RewriterDep = Annotated[QueryRewriter, Depends(get_rewriter)]
AgentDep = Annotated[AgentService | None, Depends(get_agent)]
ApprovalsDep = Annotated[ApprovalStore, Depends(get_approvals)]
OptionalApprovalsDep = Annotated[ApprovalStore | None, Depends(get_optional_approvals)]
MemoriesDep = Annotated[UserMemoryStore, Depends(get_memories)]
AnswerCacheDep = Annotated[AnswerCache | None, Depends(get_answer_cache)]


def get_chat(
    service: QAServiceDep,
    rewriter: RewriterDep,
    conversations: ConversationsDep,
    cache: AnswerCacheDep,
    store: StoreDep,
    agent: AgentDep,
    approvals: OptionalApprovalsDep,
) -> ChatService:
    return ChatService(
        service,
        rewriter,
        conversations,
        store,
        render=render_reply,
        cache=cache,
        agent=agent,
        approvals=approvals,
    )


ChatDep = Annotated[ChatService, Depends(get_chat)]
