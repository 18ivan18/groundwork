"""The `build_index` job (M6): the worker fills a lab index, records how it went, and never
touches the active index. On the in-memory stack and on Postgres."""

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from build_helpers import META, PROMPT, about, contextualize_task, corpus, replies
from conftest import window_pipeline, window_pipelines

from groundwork.container import ActiveStore
from groundwork.db.pool import Pool
from groundwork.domain.models import UNRESTRICTED, Access, DocumentMeta, content_hash
from groundwork.ingestion.contextualizers import ContextCache, MemoryContextCache
from groundwork.ingestion.index_build import (
    BuildCatalog,
    IndexBuilder,
    PgBuildCatalog,
    SourceDocument,
    corpus_sources,
)
from groundwork.ingestion.jobs import INGEST_DOCUMENT, Job, JobQueue, MemoryJobQueue
from groundwork.ingestion.loaders import loader_for
from groundwork.ingestion.pg_jobs import PgJobQueue
from groundwork.ingestion.pipeline import ContextLLM, IndexPipeline, index_pipeline
from groundwork.ingestion.sync import sync_corpus
from groundwork.ingestion.worker import IngestWorker, ingest_payload
from groundwork.lab import index_chunks
from groundwork.retrieval.embedder import FakeEmbedder
from groundwork.retrieval.hybrid import HybridRetriever
from groundwork.retrieval.indexes import (
    BUILD_INDEX,
    IndexInfo,
    IndexSpec,
    activate,
    active_index,
    ensure_index,
    get_index_by_id,
    window_spec,
)
from groundwork.retrieval.memory_store import MemoryStore, memory_index
from groundwork.retrieval.pgvector_store import PgVectorStore
from groundwork.retrieval.sparse import SparseCache
from groundwork.retrieval.store import ChunkStore

DIMENSION = FakeEmbedder().dimension
LAB = window_spec(60, 10, "fake", DIMENSION)


class MemoryCatalog:
    """One index in memory, built from a fixed list of documents."""

    def __init__(
        self, sources: list[SourceDocument], spec: IndexSpec = LAB, status: str = "building"
    ) -> None:
        self.index_info = IndexInfo(
            id=2,
            spec=spec,
            status=status,
            generation=0,
            is_active=False,  # type: ignore[arg-type]
        )
        self._sources = sources
        self.stores: dict[int, MemoryStore] = {}
        self.finished: dict[int, dict[str, Any]] = {}
        self.failed: dict[int, str] = {}

    async def index(self, index_id: int) -> IndexInfo | None:
        return self.index_info if index_id == self.index_info.id else None

    def store(self, index: IndexInfo) -> MemoryStore:
        return self.stores.setdefault(index.id, MemoryStore(index))

    async def sources(self) -> list[SourceDocument]:
        return self._sources

    async def finish(self, index_id: int, build_stats: Mapping[str, Any]) -> None:
        self.finished[index_id] = dict(build_stats)

    async def fail(self, index_id: int, error: str) -> None:
        self.failed[index_id] = error

    async def fail_stopped(self) -> list[int]:
        return []


def build_worker(
    catalog: BuildCatalog,
    queue: JobQueue,
    data_dir: Path,
    *,
    pipelines: Callable[[IndexSpec], IndexPipeline] | None = None,
    store: ChunkStore | None = None,
) -> IngestWorker:
    pipelines = pipelines or window_pipelines()
    return IngestWorker(
        queue,
        store or MemoryStore(memory_index(DIMENSION)),
        data_dir=data_dir,
        pipelines=pipelines,
        builder=IndexBuilder(catalog, pipelines, "fake"),
        backoff=lambda _: 0,
    )


async def run_build(catalog: BuildCatalog, tmp_path: Path, **options: Any) -> Job:
    queue = MemoryJobQueue()
    job = await queue.enqueue(BUILD_INDEX, {"index_id": 2}, owner_id="admin", max_attempts=1)
    await build_worker(catalog, queue, tmp_path, **options).drain()
    done = await queue.get(job.job_id)
    assert done is not None
    return done


async def test_a_build_job_fills_the_index_and_records_its_stats(tmp_path: Path) -> None:
    catalog = MemoryCatalog(corpus_sources(corpus(tmp_path)))

    job = await run_build(catalog, tmp_path)

    store = catalog.stores[2]
    assert (job.status, job.progress, job.doc_id, job.error) == ("indexed", 100, None, None)
    assert job.chunks == await store.count_chunks() > 2
    assert catalog.finished[2]["documents"] == 2
    assert catalog.finished[2]["chunks"] == job.chunks
    assert catalog.failed == {}
    assert (await store.publication()).generation == 1
    sparse = SparseCache(store, tmp_path / "bm25", check_seconds=0)
    retriever = HybridRetriever(FakeEmbedder(), store, sparse, candidates=20, rrf_k=60)
    passages = await retriever.search("zebrafish rotation", 1, access=UNRESTRICTED)
    assert [p.document.title for p in passages] == ["Zebrafish rotation runbook"]


async def test_a_build_with_another_embedder_fails_the_job_and_the_index(tmp_path: Path) -> None:
    other = replace(LAB, embedder_model="Qwen/Qwen3-Embedding-0.6B")
    catalog = MemoryCatalog(corpus_sources(corpus(tmp_path)), other)

    job = await run_build(catalog, tmp_path)

    assert job.status == "failed"
    assert job.error == catalog.failed[2]
    assert "embedded with Qwen/Qwen3-Embedding-0.6B" in (job.error or "")
    assert catalog.stores == {}


async def test_an_llm_index_without_an_llm_fails_clearly(tmp_path: Path) -> None:
    catalog = MemoryCatalog(
        corpus_sources(corpus(tmp_path)), replace(LAB, contextualizer="header+llm")
    )

    job = await run_build(catalog, tmp_path)

    assert job.status == "failed"
    assert "API key" in (job.error or "") and job.error == catalog.failed[2]


async def test_a_budget_violation_fails_the_job_and_the_index(tmp_path: Path) -> None:
    catalog = MemoryCatalog(corpus_sources(corpus(tmp_path)))
    small = window_pipelines(FakeEmbedder(max_input_tokens=20))

    job = await run_build(catalog, tmp_path, pipelines=small)

    assert job.status == "failed"
    assert "over the embedder's limit of 20" in (job.error or "")
    assert job.error == catalog.failed[2]
    assert (await catalog.stores[2].publication()).generation == 0


async def test_a_ready_index_is_never_rebuilt(tmp_path: Path) -> None:
    catalog = MemoryCatalog(corpus_sources(corpus(tmp_path)), status="ready")

    job = await run_build(catalog, tmp_path)

    assert job.status == "failed" and "is ready, not building" in (job.error or "")
    assert (catalog.stores, catalog.failed) == ({}, {})


async def test_a_cancelled_build_stops_and_marks_the_index_failed(tmp_path: Path) -> None:
    queue = MemoryJobQueue()
    job = await queue.enqueue(BUILD_INDEX, {"index_id": 2}, owner_id="admin")

    class Cancelling(MemoryCatalog):
        async def sources(self) -> list[SourceDocument]:
            await queue.cancel(job.job_id)
            return await super().sources()

    catalog = Cancelling(corpus_sources(corpus(tmp_path)))

    await build_worker(catalog, queue, tmp_path).drain()

    done = await queue.get(job.job_id)
    assert done is not None and done.status == "cancelled"
    assert catalog.failed == {2: "The build was cancelled."}
    assert await catalog.stores[2].count_chunks() == 0


async def test_an_upload_to_an_llm_index_gets_an_llm_context(tmp_path: Path) -> None:
    llm_spec = replace(LAB, contextualizer="header+llm")
    store = MemoryStore(IndexInfo(1, llm_spec, "ready", 0, True))
    fake = replies(100)
    context_llm = ContextLLM(contextualize_task(fake), PROMPT, MemoryContextCache())

    def pipelines(spec: IndexSpec) -> IndexPipeline:
        return index_pipeline(spec, FakeEmbedder(), context_llm=context_llm)

    queue = MemoryJobQueue()
    raw = about("credential rotation").encode()
    (tmp_path / "notes.txt").write_bytes(raw)
    meta = replace(META, collection_id="uploads", doc_type="notes", filename="notes.txt")
    job = await queue.enqueue(
        INGEST_DOCUMENT, ingest_payload("notes.txt", content_hash(raw), meta), owner_id=None
    )

    worker = build_worker(MemoryCatalog([]), queue, tmp_path, pipelines=pipelines, store=store)
    await worker.drain()

    done = await queue.get(job.job_id)
    assert done is not None and done.status == "indexed"
    contexts = [chunk.context or "" for chunk, _ in await store.all_passages()]
    assert len(fake.calls) == len(contexts) > 1
    assert all(context.startswith(f"{meta.title}\nSituating context") for context in contexts)


# --- on Postgres -----------------------------------------------------------------------------


async def app_library(pool: Pool, data_dir: Path) -> PgVectorStore:
    """The active index, holding two corpus documents and an upload only hr may read, each with
    its stored file under `data_dir`."""
    app = PgVectorStore(pool, await ensure_index(pool, window_spec(40, 5, "fake", DIMENSION)))
    await activate(pool, app.index.id)
    entries = [
        replace(e, meta=replace(e.meta, storage_path=e.path.relative_to(data_dir).as_posix()))
        for e in corpus(data_dir)
    ]
    await sync_corpus(entries, window_pipeline(), app)
    raw = about("the payroll freeze").encode()
    (data_dir / "uploads").mkdir()
    (data_dir / "uploads" / "payroll.txt").write_bytes(raw)
    upload = DocumentMeta(
        title="Payroll memo",
        collection_id="uploads",
        doc_type="notes",
        doc_date=None,
        filename="payroll.txt",
        access_groups=("hr",),
        storage_path="uploads/payroll.txt",
    )
    prepared = await window_pipeline().prepare(loader_for("payroll.txt")(raw), upload, "x")
    await app.add(upload, content_hash(raw), prepared.chunks, prepared.embeddings, publish=True)
    return app


async def run_pg_build(
    pool: Pool,
    data_dir: Path,
    app: PgVectorStore,
    spec: IndexSpec,
    pipelines: Callable[[IndexSpec], IndexPipeline],
) -> tuple[Job, IndexInfo]:
    index = await ensure_index(pool, spec)
    queue = PgJobQueue(pool)
    job = await queue.enqueue(BUILD_INDEX, {"index_id": index.id}, owner_id="admin")
    worker = IngestWorker(
        queue,
        app,
        data_dir=data_dir,
        pipelines=pipelines,
        builder=IndexBuilder(PgBuildCatalog(pool, data_dir), pipelines, "fake"),
        backoff=lambda _: 0,
    )
    await worker.drain()
    done = await queue.get(job.job_id)
    built = await get_index_by_id(pool, index.id)
    assert done is not None and built is not None
    return done, built


@pytest.mark.db
async def test_a_build_job_on_postgres_leaves_the_active_index_and_can_be_activated(
    pool: Pool, tmp_path: Path
) -> None:
    app = await app_library(pool, tmp_path)
    before = await app.publication()

    job, built = await run_pg_build(pool, tmp_path, app, LAB, window_pipelines())

    assert (job.status, job.error, job.doc_id) == ("indexed", None, None)
    assert (built.status, built.is_active, built.error) == ("ready", False, None)
    assert built.build_stats["documents"] == 3
    assert built.build_stats["chunks"] == job.chunks
    store = PgVectorStore(pool, built)
    assert await store.count_chunks() == job.chunks
    assert (await store.publication()).generation == 1
    # The active index is untouched.
    assert await app.publication() == before
    active = await active_index(pool)
    assert active is not None and active.id == app.index.id

    chunks = [
        chunk
        for document, _ in await store.documents(access=UNRESTRICTED)
        for chunk in await index_chunks(pool, built.id, document.doc_id)
    ]
    assert all(chunk.token_count and chunk.context for chunk in chunks)
    assert {chunk.context for chunk in chunks} == {
        "Payroll memo",
        "Escalation policy",
        "Zebrafish rotation runbook",
    }

    await activate(pool, built.id, embedder_model="fake")
    following = await ActiveStore(pool, "fake", app).current()
    assert following.index.id == built.id
    sparse = SparseCache(following, tmp_path / "bm25", check_seconds=0)
    retriever = HybridRetriever(FakeEmbedder(), following, sparse, candidates=50, rrf_k=60)
    found = await retriever.search("payroll freeze", 3, access=Access.of(["hr"]))
    assert found and found[0].document.title == "Payroll memo"
    # The ACL runs in the new index as in any other: the memo's chunks carry its groups.
    hidden = await retriever.search("payroll freeze", 50, access=Access.of(["everyone"]))
    assert hidden and "Payroll memo" not in {p.document.title for p in hidden}


@pytest.mark.db
async def test_a_header_and_llm_rebuild_on_postgres_reads_every_context_from_the_cache(
    pool: Pool, tmp_path: Path
) -> None:
    # Kept between tests, as the eval database keeps it between runs: start with none.
    async with pool.connection() as connection:
        await connection.execute("TRUNCATE chunk_contexts")
    app = await app_library(pool, tmp_path)
    spec = replace(LAB, name="lab-llm", contextualizer="header+llm")

    def pipelines(fake: Any) -> Callable[[IndexSpec], IndexPipeline]:
        context_llm = ContextLLM(contextualize_task(fake), PROMPT, ContextCache(pool))
        return lambda spec: index_pipeline(spec, FakeEmbedder(), context_llm=context_llm)

    first = replies(100)
    job, built = await run_pg_build(pool, tmp_path, app, spec, pipelines(first))
    assert job.status == "indexed" and len(first.calls) == job.chunks
    assert built.build_stats["context"]["llm_calls"] == job.chunks

    again = replies(0)
    second = replace(spec, name="lab-llm-again")
    job, rebuilt = await run_pg_build(pool, tmp_path, app, second, pipelines(again))

    assert job.status == "indexed" and again.calls == []
    assert rebuilt.build_stats["context"]["llm_calls"] == 0
    assert rebuilt.build_stats["context"]["cache_hits"] == job.chunks


def pg_worker(pool: Pool, data_dir: Path, queue: JobQueue, stale_after: float = 0) -> IngestWorker:
    pipelines = window_pipelines()
    return IngestWorker(
        queue,
        MemoryStore(memory_index(DIMENSION)),
        data_dir=data_dir,
        pipelines=pipelines,
        builder=IndexBuilder(PgBuildCatalog(pool, data_dir), pipelines, "fake"),
        stale_after=stale_after,
    )


@pytest.mark.db
async def test_a_build_whose_worker_died_fails_its_index(pool: Pool, tmp_path: Path) -> None:
    index = await ensure_index(pool, LAB)
    queue = PgJobQueue(pool)
    job = await queue.enqueue(BUILD_INDEX, {"index_id": index.id}, owner_id="admin", max_attempts=1)
    assert await queue.claim("a-worker-that-died") is not None

    # Another worker takes the job back from the dead one; with no attempts left, it is dead.
    assert not await pg_worker(pool, tmp_path, queue).run_once()

    reaped = await queue.get(job.job_id)
    failed = await get_index_by_id(pool, index.id)
    assert reaped is not None and reaped.status == "dead"
    assert failed is not None
    assert (failed.status, failed.error) == ("failed", "The build stopped: its worker died.")


@pytest.mark.db
async def test_a_build_cancelled_before_it_ran_fails_its_index(pool: Pool, tmp_path: Path) -> None:
    index = await ensure_index(pool, LAB)
    queue = PgJobQueue(pool)
    job = await queue.enqueue(BUILD_INDEX, {"index_id": index.id}, owner_id="admin", max_attempts=1)
    await queue.cancel(job.job_id)

    assert not await pg_worker(pool, tmp_path, queue).run_once()

    failed = await get_index_by_id(pool, index.id)
    assert failed is not None
    assert (failed.status, failed.error) == ("failed", "The build was cancelled.")


@pytest.mark.db
async def test_a_build_still_running_leaves_its_index_building(pool: Pool, tmp_path: Path) -> None:
    index = await ensure_index(pool, LAB)
    queue = PgJobQueue(pool)
    await queue.enqueue(BUILD_INDEX, {"index_id": index.id}, owner_id="admin", max_attempts=1)
    assert await queue.claim("a-live-worker") is not None
    assert not await pg_worker(pool, tmp_path, queue, stale_after=3600).run_once()

    building = await get_index_by_id(pool, index.id)
    assert building is not None and (building.status, building.error) == ("building", None)
