"""Build an index: every document chunked, contextualized and embedded the index's way (M6).

    stats = await build_index(sources, index_pipeline(spec, embedder), store)

`build_index` takes where the documents come from and where they go, so the same function fills
an index of the app's database from every stored document (`stored_sources`, the `build_index`
job) and an index of the eval database from a list of corpus entries (`corpus_sources`). It
publishes once, at the end.

`IndexBuilder` is the job: it finds the index in a `BuildCatalog`, builds it, and records the
outcome on the index's row: ready with its build stats, or failed with a reason that is safe to
show. It only ever builds an index whose status is `building`, so the active index is never
touched.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from groundwork.db.pool import Pool
from groundwork.domain.models import DocumentMeta, content_hash
from groundwork.ingestion.chunkers import ChunkingCost
from groundwork.ingestion.contextualizers import ContextBudgetError, ContextCost
from groundwork.ingestion.corpus import CorpusEntry
from groundwork.ingestion.jobs import STALE_ERROR
from groundwork.ingestion.loaders import NoTextError, loader_for
from groundwork.ingestion.pipeline import IndexPipeline, PipelineError
from groundwork.ingestion.sync import describe_error
from groundwork.retrieval import indexes
from groundwork.retrieval.indexes import IndexInfo, IndexSpec
from groundwork.retrieval.pgvector_store import PgVectorStore, stored_documents
from groundwork.retrieval.store import ChunkStore

logger = logging.getLogger(__name__)

# Receives how many documents are done, of how many. Raising BuildCancelled stops the build.
BuildProgress = Callable[[int, int], Awaitable[None]]

CANCELLED_ERROR = "The build was cancelled."
WORKER_DIED_ERROR = "The build stopped: its worker died."


class BuildFailed(Exception):
    """The build stopped. Its message is safe to show an admin: it names the document and the
    kind of error, never the document's text."""


class BuildCancelled(Exception):
    """Raised by a progress callback to stop the build."""


@dataclass(frozen=True)
class SourceDocument:
    """A document to build into the index.

    With `doc_id` it is stored already, and only the index's chunks of it are written (an upload
    or a corpus document of the app); `content_hash` is then the hash it was stored with, and a
    file that no longer matches it is skipped. Otherwise it is stored as the corpus document
    `manifest_key`, or as an upload without one."""

    path: Path | None
    meta: DocumentMeta
    manifest_key: str | None = None
    doc_id: str | None = None
    content_hash: str | None = None

    @property
    def name(self) -> str:
        return f"{self.meta.collection_id}/{self.manifest_key or self.meta.filename}"


def corpus_sources(entries: Sequence[CorpusEntry]) -> list[SourceDocument]:
    """Corpus entries, stored as corpus documents: the eval database's way."""
    return [SourceDocument(entry.path, entry.meta, manifest_key=entry.key) for entry in entries]


async def stored_sources(pool: Pool, data_dir: Path) -> list[SourceDocument]:
    """Every document the database holds, uploads and corpus documents, read from its stored
    file under `data_dir`. One with no stored file is listed with no path, and skipped."""
    return [
        SourceDocument(
            data_dir / document.storage_path if document.storage_path else None,
            document,
            manifest_key=key,
            doc_id=document.doc_id,
            content_hash=digest,
        )
        for document, key, digest in await stored_documents(pool)
    ]


@dataclass(frozen=True)
class BuildStats:
    """What a build took. `chunking` and `context` are what the pipeline spent since it was
    built: give each build its own pipeline."""

    documents: int = 0
    chunks: int = 0
    # Documents with no stored file, a changed one, or too little text.
    skipped: int = 0
    # The stored ones among them: the index is not behind for lacking these (`indexes._missing`).
    skipped_ids: tuple[str, ...] = ()
    seconds: float = 0.0
    embedding_seconds: float = 0.0
    chunking: ChunkingCost = field(default_factory=ChunkingCost)
    context: ContextCost = field(default_factory=ContextCost)

    def to_json(self) -> dict[str, Any]:
        """As `indexes.build_stats` holds it, which the lab reads."""
        return asdict(self)


async def build_index(
    sources: Sequence[SourceDocument],
    pipeline: IndexPipeline,
    store: ChunkStore,
    *,
    on_progress: BuildProgress | None = None,
) -> BuildStats:
    """Chunk, contextualize, embed and store every source into the store's index, then publish
    it. Raises BuildFailed on the first document that fails: what was stored stays unpublished.
    A source whose file is gone, changed or holds too little text is skipped."""
    started = time.perf_counter()
    documents = chunks = skipped = 0
    skipped_ids: list[str] = []
    embedding_seconds = 0.0
    if on_progress:
        await on_progress(0, len(sources))
    for done, source in enumerate(sources, start=1):
        try:
            stored = await _build_one(source, pipeline, store)
        except (BuildFailed, BuildCancelled):
            raise
        except ContextBudgetError as error:
            raise BuildFailed(f"{source.name}: {error}") from error
        except Exception as error:
            logger.exception("Building %s failed", source.name)
            raise BuildFailed(f"{source.name}: {describe_error(error)}") from error
        if stored is None:
            skipped += 1
            if source.doc_id is not None:
                skipped_ids.append(source.doc_id)
        else:
            documents += 1
            chunks += stored[0]
            embedding_seconds += stored[1]
        if on_progress:
            await on_progress(done, len(sources))
    await store.publish()
    return BuildStats(
        documents=documents,
        chunks=chunks,
        skipped=skipped,
        skipped_ids=tuple(skipped_ids),
        seconds=time.perf_counter() - started,
        embedding_seconds=embedding_seconds,
        chunking=pipeline.chunker.cost,
        context=pipeline.contextualizer.cost,
    )


async def _build_one(
    source: SourceDocument, pipeline: IndexPipeline, store: ChunkStore
) -> tuple[int, float] | None:
    """(chunks stored, embedding seconds), or None for a skipped source."""
    if source.path is None:
        return None
    try:
        raw = await asyncio.to_thread(source.path.read_bytes)
    except FileNotFoundError:
        logger.warning("Skipping %s: its file is gone", source.name)
        return None
    digest = content_hash(raw)
    if source.content_hash is not None and digest != source.content_hash:
        logger.warning("Skipping %s: its file changed since it was stored", source.name)
        return None
    try:
        loaded = await asyncio.to_thread(loader_for(source.path.name), raw)
    except NoTextError:
        return None
    prepared = await pipeline.prepare(loaded, source.meta, digest)
    if not prepared.chunks:
        return None
    if source.doc_id is not None:
        document = await store.add_chunks(source.doc_id, prepared.chunks, prepared.embeddings)
    elif source.manifest_key is not None:
        document = await store.add_corpus_document(
            source.meta,
            digest,
            prepared.chunks,
            prepared.embeddings,
            manifest_key=source.manifest_key,
        )
    else:
        document = await store.add(source.meta, digest, prepared.chunks, prepared.embeddings)
    if document is None:
        return None
    return len(prepared.chunks), prepared.embedding_seconds


class BuildCatalog(Protocol):
    """Where a build job finds its index, its documents and its store, and records the
    outcome."""

    async def index(self, index_id: int) -> IndexInfo | None: ...

    def store(self, index: IndexInfo) -> ChunkStore: ...

    async def sources(self) -> list[SourceDocument]: ...

    async def finish(self, index_id: int, build_stats: Mapping[str, Any]) -> None: ...

    async def fail(self, index_id: int, error: str) -> None: ...

    async def fail_stopped(self) -> list[int]:
        """Mark failed every index still building whose build job ended without filling it
        (its worker died, it failed before the build ran, or it was cancelled before it ran).
        The ids marked."""
        ...


class PgBuildCatalog:
    """The app's database: every stored document, read from DATA_DIR."""

    def __init__(self, pool: Pool, data_dir: Path) -> None:
        self._pool = pool
        self._data_dir = data_dir

    async def index(self, index_id: int) -> IndexInfo | None:
        return await indexes.get_index_by_id(self._pool, index_id)

    def store(self, index: IndexInfo) -> ChunkStore:
        return PgVectorStore(self._pool, index)

    async def sources(self) -> list[SourceDocument]:
        return await stored_sources(self._pool, self._data_dir)

    async def finish(self, index_id: int, build_stats: Mapping[str, Any]) -> None:
        await indexes.finish_index(self._pool, index_id, build_stats)

    async def fail(self, index_id: int, error: str) -> None:
        await indexes.fail_index(self._pool, index_id, error)

    async def fail_stopped(self) -> list[int]:
        return await indexes.fail_stopped_builds(
            self._pool,
            stale_error=STALE_ERROR,
            worker_died=WORKER_DIED_ERROR,
            cancelled=CANCELLED_ERROR,
        )


class IndexBuilder:
    """Runs `build_index` jobs. Only an index embedded with `embedder_model`, the model this
    process embeds with, can be built here."""

    def __init__(
        self,
        catalog: BuildCatalog,
        pipelines: Callable[[IndexSpec], IndexPipeline],
        embedder_model: str,
    ) -> None:
        self._catalog = catalog
        self._pipelines = pipelines
        self._model = embedder_model

    async def fail_stopped(self) -> list[int]:
        """Mark failed the indexes whose build job ended without building them: see
        `BuildCatalog.fail_stopped`."""
        failed = await self._catalog.fail_stopped()
        for index_id in failed:
            logger.warning("Index %s failed: its build job stopped before it was built", index_id)
        return failed

    async def build(self, index_id: int, on_progress: BuildProgress | None = None) -> BuildStats:
        """Build the index and mark it ready with its stats. Raises BuildFailed, with the index
        marked failed for the same reason, or BuildCancelled, with it marked failed as
        cancelled."""
        catalog = self._catalog
        index = await catalog.index(index_id)
        if index is None:
            raise BuildFailed(f"There is no index {index_id}.")
        if index.status != "building":
            # Never rebuild a ready index, the active one least of all.
            raise BuildFailed(f"Index {index.name} is {index.status}, not building.")
        try:
            if index.spec.embedder_model != self._model:
                raise BuildFailed(
                    f"Index {index.name} is embedded with {index.spec.embedder_model}, and this "
                    f"worker embeds with {self._model}."
                )
            try:
                pipeline = self._pipelines(index.spec)
            except PipelineError as error:
                raise BuildFailed(str(error)) from error
            stats = await build_index(
                await catalog.sources(), pipeline, catalog.store(index), on_progress=on_progress
            )
        except BuildFailed as error:
            await catalog.fail(index_id, str(error))
            raise
        except BuildCancelled:
            await catalog.fail(index_id, CANCELLED_ERROR)
            raise
        except Exception as error:
            logger.exception("Building index %s failed", index.name)
            message = f"The build failed: {describe_error(error)}"
            await catalog.fail(index_id, message)
            raise BuildFailed(message) from error
        await catalog.finish(index_id, stats.to_json())
        return stats
