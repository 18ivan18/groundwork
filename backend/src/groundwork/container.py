"""Wires settings to the application's long-lived objects."""

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from groundwork.config import Settings
from groundwork.db.pool import Pool, open_pool
from groundwork.domain.users import User
from groundwork.ingestion.jobs import JobQueue, MemoryJobQueue
from groundwork.ingestion.uploads import UploadService
from groundwork.llm.routing import LLMRouter, load_models
from groundwork.llm.routing import build_router as router_from_config
from groundwork.prompts.loader import load_prompt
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
from groundwork.retrieval.hybrid import HybridRetriever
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


class EmbeddingModelMismatchError(ValueError):
    """The index was built with another model. Mixing models gives meaningless similarities."""


@dataclass(frozen=True)
class Container:
    settings: Settings
    store: ChunkStore
    # Loaded at startup so a broken file stops the server at once.
    users: Mapping[str, User]
    # Postgres's in the app; tests without a database get one in memory.
    jobs: JobQueue = field(default_factory=MemoryJobQueue)
    # Postgres only: None in tests without a database, where the conversation routes answer 503.
    conversations: ConversationStore | None = None
    # Postgres only, like `conversations`: without it nothing is cached.
    answer_cache: AnswerCache | None = None


@dataclass(frozen=True)
class Services:
    """The objects that need the embedding model and the LLM, built once a server starts."""

    qa: QAService
    uploads: UploadService
    rewriter: QueryRewriter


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


def chunking(index: IndexInfo, settings: Settings) -> tuple[int, int]:
    """(chunk_tokens, chunk_overlap) the index was built with, so uploads are chunked alike."""
    params = index.spec.chunker_params
    return (
        int(params.get("chunk_tokens", settings.chunk_tokens)),
        int(params.get("chunk_overlap", settings.chunk_overlap)),
    )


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


def build_services(
    settings: Settings,
    store: ChunkStore,
    embedder: Embedder | None = None,
    *,
    router: LLMRouter | None = None,
    jobs: JobQueue | None = None,
) -> Services:
    """`router` when the caller built it already; `jobs` is where uploads are queued, and
    scripts that only ask questions leave it out."""
    # The LLM and the prompt come first: a bad setting should fail before the embedder loads.
    router = router or build_router(settings)
    prompt = load_prompt("answer", directory=settings.prompts_dir)
    embedder = embedder or build_embedder(settings)
    # The generation is read before every search (one row by primary key), so a change made
    # through any API worker reaches the next search in every other one.
    sparse = SparseCache(store, bm25_root(settings), check_seconds=0)
    retriever = make_retriever(
        settings, query_embedder(settings, embedder), store, sparse, build_reranker(settings)
    )
    return Services(
        qa=QAService(
            retriever,
            router.for_task("answer"),
            prompt,
            top_k=settings.top_k,
            min_relevance=settings.min_relevance,
            max_tokens=settings.llm_max_tokens,
            token_budget=router.request_token_budget,
        ),
        uploads=UploadService(
            store,
            jobs if jobs is not None else MemoryJobQueue(),
            data_dir=settings.data_dir,
            max_bytes=settings.max_upload_mb * 1024 * 1024,
        ),
        rewriter=build_rewriter(settings, router),
    )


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
