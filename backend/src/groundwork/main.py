"""FastAPI application factory."""

import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.routing import Route

from groundwork.agent.approvals import ApprovalStore
from groundwork.agent.graph import open_checkpointer
from groundwork.agent.user_memories import UserMemoryStore
from groundwork.api import (
    routes_agent,
    routes_ask,
    routes_config,
    routes_conversations,
    routes_documents,
    routes_evals,
    routes_health,
    routes_jobs,
    routes_lab,
    routes_library,
    routes_users,
)
from groundwork.api.deps import get_user, require_admin
from groundwork.api.schemas import ErrorResponse
from groundwork.auth import USER_HEADER, HeaderAuthenticator
from groundwork.config import Settings
from groundwork.container import (
    ActiveServices,
    ActiveStore,
    Container,
    FixedServices,
    ServicesSource,
    app_index,
    build_embedder,
    build_router,
    service_factory,
)
from groundwork.db.pool import open_pool
from groundwork.db.users import sync_users
from groundwork.domain.users import load_users
from groundwork.ingestion.pg_jobs import PgJobQueue
from groundwork.lab import LabRetrievers
from groundwork.llm.base import LLMError
from groundwork.llm.routing import LLMRouter
from groundwork.mcp_server import MCP_PATH, McpEndpoint, McpHttp, McpTokens
from groundwork.observability.tracing import configure_tracing, request_id, set_attributes, span
from groundwork.qa.cache import AnswerCache
from groundwork.qa.conversations import ConversationStore
from groundwork.retrieval.embedder import Embedder
from groundwork.retrieval.pgvector_store import PgVectorStore
from groundwork.retrieval.store import ChunkStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Open the database and build the heavy objects when a server starts.

    A bad configuration stops the server here, before it takes traffic. Tests that pass their own
    store, or use dependency_overrides without entering this, need no database, no model
    download and no API keys.
    """
    settings: Settings = app.state.settings
    logging.basicConfig(level=settings.log_level)
    configure_tracing(
        settings.traces_exporter,
        settings.traces_file or settings.data_dir / "traces" / "spans.jsonl",
    )
    pool = None
    embedder: Embedder | None = None
    router: LLMRouter | None = None
    try:
        if app.state.container is None:
            # Before the database: a missing LLM setting should stop startup at once, not after
            # a wait for Postgres.
            router = build_router(settings)
            pool = await open_pool(settings.database_url)
            embedder = await asyncio.to_thread(build_embedder, settings)
            # Before anything is stored: uploads reference their owner.
            await sync_users(pool, app.state.users)
            index = await app_index(pool, settings, embedder.dimension)
            app.state.container = Container(
                settings,
                PgVectorStore(pool, index),
                app.state.users,
                PgJobQueue(pool),
                ConversationStore(pool),
                AnswerCache(pool),
                pool,
                ApprovalStore(pool, embedder, settings.embedding_model),
                UserMemoryStore(pool, embedder, settings.embedding_model),
                await open_checkpointer(pool, settings.database_url),
            )
        container: Container = app.state.container
        # What a process that died before publishing wrote, in every index: a sync also takes
        # documents out of the ones the app does not search.
        await container.store.publish_all()
        factory = service_factory(
            settings,
            embedder,
            router=router,
            jobs=container.jobs,
            checkpointer=container.checkpointer,
            memories=container.memories,
        )
        services = factory.services(container.store)
        source: ServicesSource = FixedServices(services)
        if container.pool is not None and isinstance(container.store, PgVectorStore):
            stores = ActiveStore(container.pool, settings.embedding_model, container.store)
            source = ActiveServices(stores, factory, services)
        app.state.services = source
        if container.pool is not None:
            app.state.lab = LabRetrievers(
                settings, container.pool, factory.embedder, factory.reranker
            )
        app.state.llm_model = services.qa.model
        app.state.rewriter = services.rewriter
        if container.pool is not None:
            app.state.mcp = McpHttp(source, app.state.users, McpTokens(container.pool))
            async with app.state.mcp.running():
                yield
        else:
            yield
    finally:
        if pool is not None:
            await pool.close()


REQUEST_ID_HEADER = "X-Request-ID"
# A client's ID is echoed into logs and headers, so only short, plain ones are kept.
_REQUEST_ID = re.compile(r"[A-Za-z0-9._:-]{1,64}")


async def log_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Give the request an ID, trace it, and log the path only: bodies hold questions, which
    must stay out of production logs.

    A client's own X-Request-ID is kept when it looks like one, so a trace can be found from the
    client's side; the response always carries the ID used.
    """
    incoming = request.headers.get(REQUEST_ID_HEADER, "")
    rid = incoming if _REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex
    token = request_id.set(rid)
    started = time.perf_counter()
    try:
        with span("http.request", method=request.method, path=request.url.path) as current:
            response = await call_next(request)
            set_attributes(current, status_code=response.status_code)
    finally:
        request_id.reset(token)
    elapsed_ms = (time.perf_counter() - started) * 1000
    response.headers[REQUEST_ID_HEADER] = rid
    logger.info(
        "%s %s %d %.0fms %s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        rid,
    )
    return response


def handle_llm_error(_: Request, error: Exception) -> JSONResponse:
    # __cause__ goes to the log only. LLMError's own message is written to be safe for users.
    logger.error("LLM request failed: %s", error, exc_info=error.__cause__)
    return JSONResponse(status_code=502, content={"detail": str(error)})


def handle_unexpected_error(_: Request, error: Exception) -> JSONResponse:
    logger.error("Unhandled error", exc_info=error)
    return JSONResponse(status_code=500, content={"detail": "Something went wrong."})


def create_app(settings: Settings | None = None, *, store: ChunkStore | None = None) -> FastAPI:
    """Build the app. uvicorn's `--factory` passes nothing: the store is opened on Postgres when
    the server starts. Tests pass their own settings, and a store to run without a database."""
    settings = settings if settings is not None else Settings()
    app = FastAPI(
        title="groundwork API",
        description=(
            "Answers questions from the indexed documents, with numbered citations that are "
            "checked on the server."
        ),
        version="0.1.0",
        openapi_tags=[
            {"name": "questions", "description": "Ask questions of the library."},
            {"name": "conversations", "description": "Chats: questions with their history."},
            {"name": "agent", "description": "Approve or reject what the agent asks to do."},
            {"name": "documents", "description": "List the library and add to it."},
            {"name": "jobs", "description": "Ingestion jobs: progress, retry and cancel."},
            {"name": "health", "description": "Service status."},
            {"name": "users", "description": "The demo users and the current user."},
            {"name": "config", "description": "Limits for clients to apply."},
            {"name": "lab", "description": "The chunking lab: indexes, chunks and compare."},
        ],
        responses={500: {"model": ErrorResponse, "description": "An unexpected error."}},
        lifespan=lifespan,
        # Under /api because that is the only path nginx proxies to this service.
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.state.users = load_users(settings.users_file)
    app.state.authenticator = HeaderAuthenticator(app.state.users)
    app.state.container = None if store is None else Container(settings, store, app.state.users)
    # Set by the lifespan; tests that skip it override the dependencies that need it.
    app.state.services = None
    app.state.lab = None
    app.state.mcp = None

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type", USER_HEADER, REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER],
    )
    app.middleware("http")(log_request)
    app.add_exception_handler(LLMError, handle_llm_error)
    app.add_exception_handler(Exception, handle_unexpected_error)

    # Open: the Docker healthcheck sends no user, and a client lists the users to choose one.
    app.include_router(routes_health.router, prefix="/api")
    app.include_router(routes_users.router, prefix="/api")
    # Everything else needs a known user. Set here rather than per route, so a new route cannot
    # forget it; routes that use the user declare `CurrentUser` too, which FastAPI resolves once.
    authenticated = [Depends(get_user)]
    unauthenticated: dict[int | str, dict[str, Any]] = {
        401: {"model": ErrorResponse, "description": "No `X-User` header, or an unknown user."}
    }
    for module in (
        routes_config,
        routes_ask,
        routes_conversations,
        routes_agent,
        routes_documents,
        routes_library,
        routes_jobs,
    ):
        app.include_router(
            module.router, prefix="/api", dependencies=authenticated, responses=unauthenticated
        )
    # Admin only, and for anyone else, signed in or not, exactly an unknown route: no 401.
    for lab in (routes_lab, routes_evals):
        app.include_router(lab.router, prefix="/api", dependencies=[Depends(require_admin)])
    # The MCP server, for other programs. It has its own sign-in: a bearer token per user.
    app.router.routes.append(Route(MCP_PATH, endpoint=McpEndpoint(app.state)))
    return app
