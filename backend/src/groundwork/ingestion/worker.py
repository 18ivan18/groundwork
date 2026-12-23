"""The ingestion worker: claims jobs from the queue. An `ingest_document` job indexes an upload;
a `build_index` job fills a lab index with every stored document (ingestion/index_build.py).

Runs as its own service (`python -m groundwork.ingestion.worker`), so an upload keeps going while
the API restarts, and any number of workers can share the queue. An ingest job names a file under
DATA_DIR and the metadata to store it with; the API enqueues one per upload. It is chunked,
contextualized and embedded the way the active index is built (its `IndexPipeline`). The corpora
are not queued: scripts/ingest.py syncs them (ingestion/sync.py).

While a job runs, a heartbeat records its progress every few seconds. The heartbeat is also how a
cancel arrives: the embedding loop checks for it between batches and stops, and a build between
documents. Storing is
idempotent (the store upserts a document and its chunks), so two workers that index the same
file, or a worker that was taken for dead but was only slow, store it once.

Each upload is published as it is stored, so every API worker's BM25 finds it from the next
search on. Writes that a worker which died before publishing left are published when a worker or
the API starts.
"""

import asyncio
import contextlib
import logging
import os
import signal
import socket
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from groundwork.domain.models import DocumentMeta
from groundwork.ingestion.contextualizers import ContextBudgetError
from groundwork.ingestion.index_build import BuildCancelled, BuildFailed, IndexBuilder
from groundwork.ingestion.jobs import INGEST_DOCUMENT, Job, JobQueue, JobStatus
from groundwork.ingestion.loaders import NoTextError, loader_for
from groundwork.ingestion.pipeline import IndexPipeline, PipelineError
from groundwork.retrieval.indexes import BUILD_INDEX, IndexSpec
from groundwork.retrieval.store import ChunkStore

logger = logging.getLogger(__name__)

# Embedding is the slow step, so its batches drive the progress bar from 20 to 90.
_EMBEDDING_START = 20
_EMBEDDING_END = 90
# A build's documents drive it from 10 to 95.
_BUILD_START = 10
_BUILD_END = 95

FAILED_ERROR = "Indexing failed. Please try again."
TOO_SHORT_ERROR = "This file has too little text to index."
MISSING_FILE_ERROR = "The uploaded file is no longer stored."
NO_BUILDS_ERROR = "This worker does not build indexes."


def ingest_payload(path: str, digest: str, meta: DocumentMeta) -> dict[str, Any]:
    """An `ingest_document` job's payload. `path` is relative to DATA_DIR, so the API and the
    worker may mount it in different places."""
    fields = asdict(meta)
    fields["doc_date"] = meta.doc_date.isoformat() if meta.doc_date else None
    fields["access_groups"] = list(meta.access_groups)
    fields["metadata"] = dict(meta.metadata)
    return {"path": path, "digest": digest, "meta": fields}


@dataclass(frozen=True)
class IngestRequest:
    path: str
    digest: str
    meta: DocumentMeta

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "IngestRequest":
        fields = dict(payload["meta"])
        fields["doc_date"] = date.fromisoformat(fields["doc_date"]) if fields["doc_date"] else None
        fields["access_groups"] = tuple(fields["access_groups"])
        return cls(payload["path"], payload["digest"], DocumentMeta(**fields))


class StoreSource(Protocol):
    async def current(self) -> ChunkStore:
        """The store of the index to write to now."""
        ...


class Cancelled(Exception):
    """The job was cancelled, or taken back from this worker."""


class PermanentFailure(Exception):
    """A failure no retry can fix. Its message is shown to the user."""


@dataclass
class _Progress:
    status: JobStatus = "parsing"
    progress: int = 10
    stop: bool = False


def retry_delay(attempt: int) -> float:
    """Seconds before retry number `attempt`: 10, 40, 90..., capped at ten minutes."""
    return float(min(10 * attempt**2, 600))


class IngestWorker:
    def __init__(
        self,
        queue: JobQueue,
        store: ChunkStore,
        *,
        data_dir: Path,
        pipelines: Callable[[IndexSpec], IndexPipeline],
        builder: IndexBuilder | None = None,
        worker_id: str | None = None,
        heartbeat_seconds: float = 5.0,
        stale_after: float = 60.0,
        poll_seconds: float = 1.0,
        backoff: Callable[[int], float] = retry_delay,
        follow: StoreSource | None = None,
    ) -> None:
        """`follow` names the index to write each job to when the job starts (the active one,
        in the service); without it every job goes to `store`. `pipelines` gives an index's
        chunker, contextualizer and embedder; `builder` runs `build_index` jobs."""
        self._queue = queue
        self._follow = follow
        self._store = store
        self._data_dir = data_dir
        self._pipelines = pipelines
        self._builder = builder
        self.worker_id = worker_id or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"
        self._heartbeat_seconds = heartbeat_seconds
        self._stale_after = stale_after
        self._poll_seconds = poll_seconds
        self._backoff = backoff

    async def run(self, stop: asyncio.Event) -> None:
        """Work until `stop` is set; a job in progress is finished first."""
        logger.info("Worker %s started", self.worker_id)
        await self._store.publish_all()
        while not stop.is_set():
            if not await self.run_once():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), self._poll_seconds)

    async def drain(self) -> None:
        """Run every due job. For tests and one-off runs."""
        while await self.run_once():
            pass

    async def run_once(self) -> bool:
        """Take back stale jobs, fail the indexes whose build stopped, then run one job. False
        when there was none to run."""
        await self._queue.reap_stale(self._stale_after)
        await self._fail_stopped_builds()
        job = await self._queue.claim(self.worker_id)
        if job is None:
            return False
        if self._follow is not None:
            self._store = await self._follow.current()
        await self._run(job)
        if job.kind == BUILD_INDEX:
            # One that failed before the builder ran leaves its index building.
            await self._fail_stopped_builds()
        return True

    async def _fail_stopped_builds(self) -> None:
        if self._builder is not None:
            await self._builder.fail_stopped()

    async def _run(self, job: Job) -> None:
        state = _Progress()
        beating = asyncio.create_task(self._beat(job.job_id, state))
        doc_id: str | None
        try:
            if job.kind == INGEST_DOCUMENT:
                doc_id, chunks = await self._ingest(
                    job.job_id, IngestRequest.from_payload(job.payload), state
                )
            elif job.kind == BUILD_INDEX:
                doc_id, chunks = None, await self._build(job, state)
            else:
                raise PermanentFailure(f"Unknown job kind {job.kind}.")
        except (Cancelled, BuildCancelled):
            await self._queue.mark_cancelled(job.job_id, self.worker_id)
            logger.info("Job %s cancelled", job.job_id)
        except (PermanentFailure, BuildFailed) as error:
            await self._queue.fail(job.job_id, self.worker_id, str(error), retry_in=None)
        except Exception:
            # The exception stays in the log: job errors are shown to users.
            logger.exception("Job %s failed (attempt %s)", job.job_id, job.attempts)
            await self._queue.fail(
                job.job_id, self.worker_id, FAILED_ERROR, retry_in=self._backoff(job.attempts)
            )
        else:
            await self._queue.succeed(job.job_id, self.worker_id, doc_id=doc_id, chunks=chunks)
        finally:
            beating.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await beating

    async def _beat(self, job_id: str, state: _Progress) -> None:
        while True:
            await asyncio.sleep(self._heartbeat_seconds)
            if not await self._queue.heartbeat(
                job_id, self.worker_id, state.status, state.progress
            ):
                state.stop = True
                return

    async def _check(self, job_id: str, state: _Progress) -> None:
        """A heartbeat now: between steps, so a cancel is seen before the next one starts."""
        if not await self._queue.heartbeat(job_id, self.worker_id, state.status, state.progress):
            raise Cancelled

    async def _build(self, job: Job, state: _Progress) -> int:
        """Fill the job's index; the number of chunks stored."""
        if self._builder is None:
            raise PermanentFailure(NO_BUILDS_ERROR)

        async def report(done: int, total: int) -> None:
            state.status = "embedding"
            share = done / total if total else 1.0
            state.progress = _BUILD_START + round((_BUILD_END - _BUILD_START) * share)
            # Asked at every document, so a cancel stops the build at the next one.
            if not await self._queue.heartbeat(
                job.job_id, self.worker_id, state.status, state.progress
            ):
                raise BuildCancelled

        stats = await self._builder.build(int(job.payload["index_id"]), report)
        return stats.chunks

    async def _ingest(
        self, job_id: str, request: IngestRequest, state: _Progress
    ) -> tuple[str, int]:
        meta, digest = request.meta, request.digest
        if doc_id := await self._store.find_document(digest, meta):
            return doc_id, await self._store.count_document_chunks(doc_id)
        path = self._data_dir / request.path
        try:
            raw = await asyncio.to_thread(path.read_bytes)
        except FileNotFoundError as error:
            raise PermanentFailure(MISSING_FILE_ERROR) from error
        try:
            loaded = await asyncio.to_thread(loader_for(meta.filename), raw)
        except NoTextError as error:
            raise PermanentFailure(str(error)) from error

        def report(share: float) -> None:
            # In the embedding thread: the heartbeat sends this, and its answer comes back here.
            if state.stop:
                raise Cancelled
            state.status = "embedding"
            state.progress = _EMBEDDING_START + round((_EMBEDDING_END - _EMBEDDING_START) * share)

        try:
            pipeline = self._pipelines(self._store.index.spec)
        except PipelineError as error:
            raise PermanentFailure(str(error)) from error
        try:
            prepared = await pipeline.prepare(loaded, meta, digest, on_progress=report)
        except ContextBudgetError as error:
            raise PermanentFailure(str(error)) from error
        if not prepared.chunks:
            raise PermanentFailure(TOO_SHORT_ERROR)
        # Asked now, not at the next heartbeat: a cancelled job must store nothing.
        await self._check(job_id, state)
        document = await self._store.add(
            meta, digest, prepared.chunks, prepared.embeddings, publish=True
        )
        # A cancel (a delete of the document, say) that landed while this stored: undo it.
        current = await self._queue.get(job_id)
        if current is not None and current.cancel_requested:
            await self._store.delete_document(document.doc_id)
            await self._store.publish_all()
            raise Cancelled
        return document.doc_id, len(prepared.chunks)


async def main() -> None:
    # Imported here: the container imports the upload service, which imports this module.
    from groundwork.config import Settings
    from groundwork.container import ActiveStore, Pipelines, app_index, build_embedder
    from groundwork.db.pool import open_pool
    from groundwork.ingestion.index_build import PgBuildCatalog
    from groundwork.ingestion.pg_jobs import PgJobQueue
    from groundwork.retrieval.pgvector_store import PgVectorStore

    settings = Settings()
    logging.basicConfig(level=settings.log_level)
    embedder = await asyncio.to_thread(build_embedder, settings)
    pool = await open_pool(settings.database_url)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)
    try:
        store = PgVectorStore(pool, await app_index(pool, settings, embedder.dimension))
        pipelines = Pipelines(settings, embedder, pool)
        worker = IngestWorker(
            PgJobQueue(pool),
            store,
            data_dir=settings.data_dir,
            pipelines=pipelines,
            builder=IndexBuilder(
                PgBuildCatalog(pool, settings.data_dir), pipelines, settings.embedding_model
            ),
            follow=ActiveStore(pool, settings.embedding_model, store),
        )
        await worker.run(stop)
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
