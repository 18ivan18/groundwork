"""Wires settings to the application's long-lived objects."""

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from groundwork.agent.approvals import ApprovalStore
from groundwork.agent.graph import Checkpointer, GraphAgent, Supervisor, Worker
from groundwork.agent.loop import Agent, AgentLimits
from groundwork.agent.router import AgentRouter
from groundwork.agent.service import AgentService
from groundwork.agent.user_memories import UserMemoryStore
from groundwork.config import Settings
from groundwork.db.pool import Pool, open_pool
from groundwork.domain.users import User
from groundwork.ingestion.contextualizers import (
    LLM_NAMES,
    ContextCache,
    ContextStore,
    MemoryContextCache,
)
from groundwork.ingestion.contextualizers import PROMPT_NAME as CONTEXT_PROMPT
from groundwork.ingestion.jobs import JobQueue, MemoryJobQueue
from groundwork.ingestion.pipeline import (
    ContextLLM,
    IndexPipeline,
    PipelineError,
    index_pipeline,
)
from groundwork.ingestion.uploads import UploadService
from groundwork.llm.routing import LLMRouter, load_models
from groundwork.llm.routing import build_router as router_from_config
from groundwork.prompts.loader import Prompt, load_prompt
from groundwork.qa.cache import AnswerCache
from groundwork.qa.conversations import ConversationStore
from groundwork.qa.rewrite import REWRITE_MAX_TOKENS, QueryRewriter
from groundwork.qa.service import QAService
from groundwork.retrieval.embedder import (
    CachingEmbedder,
    Embedder,
    FastEmbedEmbedder,
    QueryEmbeddingCache,
    SentenceTransformerEmbedder,
)
from groundwork.retrieval.hybrid import HybridRetriever, Retriever
from groundwork.retrieval.indexes import (
    IndexInfo,
    IndexSpec,
    activate,
    active_index,
    ensure_index,
    window_spec,
)
from groundwork.retrieval.pgvector_store import PgVectorStore
from groundwork.retrieval.reranker import FastEmbedReranker, Reranker
from groundwork.retrieval.sparse import SparseCache, SparseSource
from groundwork.retrieval.store import ChunkStore

logger = logging.getLogger(__name__)


class EmbeddingModelMismatchError(ValueError):
    """The index was built with another model. Mixing models gives meaningless similarities."""


@dataclass(frozen=True)
class Container:
    settings: Settings
    # The index active when the server started. Requests use the one active now (ActiveServices).
    store: ChunkStore
    # Loaded at startup so a broken file stops the server at once.
    users: Mapping[str, User]
    # Postgres's in the app; tests without a database get one in memory.
    jobs: JobQueue = field(default_factory=MemoryJobQueue)
    # Postgres only: None in tests without a database, where the conversation routes answer 503.
    conversations: ConversationStore | None = None
    # Postgres only, like `conversations`: without it nothing is cached.
    answer_cache: AnswerCache | None = None
    # Postgres only: the lab's index registry. None in tests without a database.
    pool: Pool | None = None
    # Postgres only: without them the agent can't pause, create tickets or remember.
    approvals: ApprovalStore | None = None
    memories: UserMemoryStore | None = None
    checkpointer: Checkpointer | None = None


@dataclass(frozen=True)
class Services:
    """One index's store and the objects that search it or write to it."""

    store: ChunkStore
    qa: QAService
    uploads: UploadService
    rewriter: QueryRewriter
    # The search on its own, for the MCP server.
    retriever: Retriever
    # None when the agent or route task has no model with a key: every question is plain RAG.
    agent: AgentService | None = None


def build_router(settings: Settings) -> LLMRouter:
    """Every task's LLM from conf/models.yaml. Raises ValueError when the answer task has no
    model with a key, so a server without one stops at startup."""
    router = router_from_config(load_models(settings.models_file), settings)
    router.for_task("answer")
    return router


def build_rewriter(settings: Settings, router: LLMRouter) -> QueryRewriter:
    """The follow-up rewriter: the rewrite task's LLM and the newest rewrite prompt. Raises
    ValueError when the rewrite task has no model with a key."""
    return QueryRewriter(
        router.for_task("rewrite"),
        load_prompt("rewrite", directory=settings.prompts_dir),
        max_tokens=REWRITE_MAX_TOKENS,
    )


# What each of the supervisor's workers may call. Only the writer can ask for an approval.
RESEARCHER_TOOLS = frozenset(
    {"search_docs", "get_passage", "get_document_outline", "list_documents", "calculate"}
)
WRITER_TOOLS = frozenset({"create_ticket", "remember", "calculate"})


def build_engine(
    settings: Settings,
    router: LLMRouter,
    limits: AgentLimits,
    checkpointer: Checkpointer | None = None,
) -> Agent | GraphAgent:
    """The engine AGENT_ENGINE names. All use the agent task's model and the same limits."""
    llm = router.for_task("agent")

    def prompt(name: str) -> Prompt:
        return load_prompt(name, directory=settings.prompts_dir)

    match settings.agent_engine:
        case "loop":
            return Agent(llm, prompt("agent"), limits)
        case "graph":
            workers = {"agent": Worker(prompt("agent"))}
            return GraphAgent(llm, workers, limits, checkpointer=checkpointer)
        case "supervisor":
            workers = {
                "researcher": Worker(prompt("researcher"), RESEARCHER_TOOLS),
                "writer": Worker(prompt("writer"), WRITER_TOOLS),
            }
            supervisor = Supervisor(llm, prompt("supervisor"))
            return GraphAgent(
                llm, workers, limits, supervisor=supervisor, checkpointer=checkpointer
            )


def build_agent(
    settings: Settings,
    router: LLMRouter,
    retriever: Retriever,
    store: ChunkStore,
    *,
    checkpointer: Checkpointer | None = None,
    memories: UserMemoryStore | None = None,
) -> AgentService | None:
    """The agent over one index, or None when one of its two tasks has no model with a key."""
    if not {"agent", "route"} <= router.tasks.keys():
        return None
    limits = AgentLimits(
        max_steps=settings.agent_max_steps,
        token_budget=settings.agent_token_budget,
        timeout_seconds=settings.agent_timeout_seconds,
        context_tokens=settings.agent_context_tokens,
    )
    route_prompt = load_prompt("route", directory=settings.prompts_dir)
    return AgentService(
        build_engine(settings, router, limits, checkpointer),
        AgentRouter(router.for_task("route"), route_prompt),
        retriever,
        store,
        memories,
    )


def build_embedder(settings: Settings) -> Embedder:
    match settings.embedding_provider:
        case "fastembed":
            return FastEmbedEmbedder(settings.embedding_model)
        case "sentence_transformers":
            return SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_device)


def query_embedder(settings: Settings, embedder: Embedder) -> Embedder:
    """The embedder for searching: query vectors cached by model and text. Ingestion uses the
    plain one, since each document is embedded once."""
    cache = QueryEmbeddingCache(settings.query_embedding_cache_size)
    return CachingEmbedder(embedder, settings.embedding_model, cache)


def settings_index_spec(settings: Settings, dimension: int) -> IndexSpec:
    """The window index the chunking and embedding settings describe."""
    return window_spec(
        settings.chunk_tokens, settings.chunk_overlap, settings.embedding_model, dimension
    )


async def app_index(pool: Pool, settings: Settings, dimension: int) -> IndexInfo:
    """The active index. With none active yet, the window index the settings describe, created
    and activated. Raises EmbeddingModelMismatchError if the active index was embedded with a
    model other than the configured one."""
    index = await active_index(pool)
    if index is None:
        created = await ensure_index(pool, settings_index_spec(settings, dimension))
        await activate(pool, created.id)
        index = await active_index(pool)
        assert index is not None
    if index.spec.embedder_model != settings.embedding_model:
        raise EmbeddingModelMismatchError(
            f"The active index {index.name} was built with {index.spec.embedder_model}, not "
            f"{settings.embedding_model}. Set EMBEDDING_MODEL to match, or activate another index."
        )
    return index


class Pipelines:
    """Each index's pipeline (its chunker and contextualizer with the embedder), built anew for
    every call, so a build's costs are its own. The `contextualize` task's LLM, its newest
    prompt and the context cache are set up when an index first needs them; without a key for
    that task, such an index raises PipelineError."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        pool: Pool | None = None,
        *,
        router: LLMRouter | None = None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._pool = pool
        self._router = router
        self._context_llm: ContextLLM | None = None

    def __call__(self, spec: IndexSpec) -> IndexPipeline:
        settings = self._settings
        return index_pipeline(
            spec,
            self._embedder,
            context_llm=self.context_llm() if spec.contextualizer in LLM_NAMES else None,
            # Indexes made before M6 name no window: the settings' one is what built them.
            window_defaults={
                "chunk_tokens": settings.chunk_tokens,
                "chunk_overlap": settings.chunk_overlap,
            },
        )

    def context_llm(self) -> ContextLLM:
        if self._context_llm is None:
            settings = self._settings
            router = self._router or router_from_config(load_models(settings.models_file), settings)
            try:
                llm = router.for_task("contextualize")
            except ValueError as error:
                raise PipelineError(str(error)) from error
            cache: ContextStore = (
                ContextCache(self._pool) if self._pool is not None else MemoryContextCache()
            )
            prompt = load_prompt(CONTEXT_PROMPT, directory=settings.prompts_dir)
            self._context_llm = ContextLLM(llm, prompt, cache)
        return self._context_llm


def build_reranker(settings: Settings) -> Reranker | None:
    return FastEmbedReranker(settings.reranker_model) if settings.reranker_model else None


def bm25_root(settings: Settings) -> Path:
    return settings.data_dir / "bm25"


def make_retriever(
    settings: Settings,
    embedder: Embedder,
    store: ChunkStore,
    sparse: SparseSource,
    reranker: Reranker | None,
) -> HybridRetriever:
    """The retriever from parts already built. The evaluation uses this too, so it always
    measures the settings the app runs with."""
    return HybridRetriever(
        embedder,
        store,
        sparse,
        candidates=settings.retrieval_candidates,
        rrf_k=settings.rrf_k,
        reranker=reranker,
        rerank_candidates=settings.rerank_candidates,
    )


@dataclass(frozen=True)
class ServiceFactory:
    """What every index's services share, built once: the LLMs, the prompt, the query embedder
    and the re-ranker. `services` binds them to one index's store."""

    settings: Settings
    router: LLMRouter
    prompt: Prompt
    embedder: Embedder
    reranker: Reranker | None
    jobs: JobQueue
    rewriter: QueryRewriter
    checkpointer: Checkpointer | None = None
    memories: UserMemoryStore | None = None

    def services(self, store: ChunkStore) -> Services:
        settings = self.settings
        # The generation is read before every search (one row by primary key), so a change made
        # through any API worker reaches the next search in every other one.
        sparse = SparseCache(store, bm25_root(settings), check_seconds=0)
        retriever = make_retriever(settings, self.embedder, store, sparse, self.reranker)
        return Services(
            store=store,
            qa=QAService(
                retriever,
                self.router.for_task("answer"),
                self.prompt,
                top_k=settings.top_k,
                min_relevance=settings.min_relevance,
                max_tokens=settings.llm_max_tokens,
                token_budget=self.router.request_token_budget,
            ),
            uploads=UploadService(
                store,
                self.jobs,
                data_dir=settings.data_dir,
                max_bytes=settings.max_upload_mb * 1024 * 1024,
            ),
            rewriter=self.rewriter,
            retriever=retriever,
            agent=build_agent(
                settings,
                self.router,
                retriever,
                store,
                checkpointer=self.checkpointer,
                memories=self.memories,
            ),
        )


def service_factory(
    settings: Settings,
    embedder: Embedder | None = None,
    *,
    router: LLMRouter | None = None,
    jobs: JobQueue | None = None,
    checkpointer: Checkpointer | None = None,
    memories: UserMemoryStore | None = None,
) -> ServiceFactory:
    """`router` when the caller built it already; `jobs` is where uploads are queued, and
    scripts that only ask questions leave it out. Without a `checkpointer` the agent can't
    pause."""
    # The LLM and the prompt come first: a bad setting should fail before the embedder loads.
    router = router or build_router(settings)
    prompt = load_prompt("answer", directory=settings.prompts_dir)
    embedder = embedder or build_embedder(settings)
    return ServiceFactory(
        settings,
        router,
        prompt,
        query_embedder(settings, embedder),
        build_reranker(settings),
        jobs if jobs is not None else MemoryJobQueue(),
        build_rewriter(settings, router),
        checkpointer,
        memories,
    )


def build_services(
    settings: Settings,
    store: ChunkStore,
    embedder: Embedder | None = None,
    *,
    router: LLMRouter | None = None,
    jobs: JobQueue | None = None,
) -> Services:
    """The services of one index, for scripts."""
    return service_factory(settings, embedder, router=router, jobs=jobs).services(store)


class ServicesSource(Protocol):
    async def current(self) -> Services:
        """The services of the index to use for this request."""
        ...


class FixedServices:
    """One index's services, always: for an app given its store, as tests give it."""

    def __init__(self, services: Services) -> None:
        self._services = services

    async def current(self) -> Services:
        return self._services


class ActiveStore:
    """The store of the index that is active now, whichever process activated it.

    `current` reads the active row (one row, through the partial unique index on is_active) and
    returns a store for it, the same object while it stays active. An index embedded with
    another model than `embedder_model` is never used: its vectors are not comparable with the
    configured model's. The store in use is kept, and an error logged."""

    def __init__(self, pool: Pool, embedder_model: str, first: PgVectorStore | None = None) -> None:
        self._pool = pool
        self._model = embedder_model
        self._store = first
        self._refused: int | None = None

    async def current(self) -> PgVectorStore:
        index = await active_index(self._pool)
        store = self._store
        if index is None or (store is not None and index.id == store.index.id):
            if store is None:
                raise LookupError("No index is active.")
            return store
        if index.spec.embedder_model != self._model:
            if self._refused != index.id:
                self._refused = index.id
                logger.error(
                    "The active index %s was embedded with %s, not %s; not using it.",
                    index.name,
                    index.spec.embedder_model,
                    self._model,
                )
            if store is None:
                raise EmbeddingModelMismatchError(f"The active index {index.name} is not usable.")
            return store
        logger.info("Following the active index to %s", index.name)
        self._store = PgVectorStore(self._pool, index)
        return self._store


class ActiveServices:
    """The services of the index active now (ActiveStore), rebuilt when it changes. A request
    takes them once and keeps them, so its searches, fetches and answer-cache key all name one
    index."""

    def __init__(self, stores: ActiveStore, factory: ServiceFactory, first: Services) -> None:
        self._stores = stores
        self._factory = factory
        self._services = first

    async def current(self) -> Services:
        store = await self._stores.current()
        if store is not self._services.store:
            self._services = self._factory.services(store)
        return self._services


@dataclass(frozen=True)
class AppStore:
    store: PgVectorStore
    embedder: Embedder


@asynccontextmanager
async def open_app_store(settings: Settings) -> AsyncIterator[AppStore]:
    """For scripts: the embedder and the active index's store, with the pool closed after."""
    embedder = await asyncio.to_thread(build_embedder, settings)
    pool = await open_pool(settings.database_url)
    try:
        index = await app_index(pool, settings, embedder.dimension)
        yield AppStore(PgVectorStore(pool, index), embedder)
    finally:
        await pool.close()
