"""The index registry: one row in `indexes` per way of chunking and embedding the corpus.

Every index keeps its chunks in the shared `chunks` table and has its own partial HNSW index over
them (D19 in docs/HANDOFF.md): `(embedding::vector(<dimension>))` where `index_id = <id>`, with
both numbers written into the SQL. They come from this table, never from a user. One index is
active: the one the app searches.
"""

import json
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from psycopg import AsyncConnection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from groundwork.db.pool import Pool

IndexStatus = Literal["building", "ready", "retired", "failed"]

# HNSW build parameters, written out rather than left to pgvector's defaults.
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 64


class IndexMismatchError(ValueError):
    """An index of that name exists, built some other way."""


class IndexStateError(ValueError):
    """The index is not in a state that allows this: activating one that is not ready or was
    embedded with another model, retiring the active one, deleting one still in use."""


@dataclass(frozen=True)
class IndexSpec:
    """How an index is built. Two indexes with one name must have the same spec."""

    name: str
    chunker: str
    embedder_model: str
    dimension: int
    chunker_params: dict[str, Any] = field(default_factory=dict)
    contextualizer: str = "header"
    contextualizer_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IndexInfo:
    id: int
    spec: IndexSpec
    status: IndexStatus
    generation: int
    is_active: bool
    created_at: datetime | None = None
    # Why its build failed, when status is 'failed'.
    error: str | None = None
    # What the build took, written when it finished (see `finish_index`).
    build_stats: Mapping[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def dimension(self) -> int:
        return self.spec.dimension


@dataclass(frozen=True)
class Publication:
    """The state of an index's chunks that BM25 is built from. The generation alone does not name
    it: a recreated database, or one restored from a backup, counts through the same numbers. Two
    with one generation and token are equal."""

    generation: int
    token: str
    # The index holds writes that are not in this publication.
    written_since: bool = field(compare=False)

    @property
    def folder_name(self) -> str:
        """Of the BM25 index saved for it."""
        return f"{self.generation}-{self.token}"

    @staticmethod
    def generation_in(folder_name: str) -> int | None:
        """The generation a saved BM25 index is of, or None if the folder is not one."""
        generation = folder_name.partition("-")[0]
        return int(generation) if generation.isdigit() else None


def model_slug(model: str) -> str:
    """BAAI/bge-small-en-v1.5 -> bge-small"""
    name = model.rsplit("/", 1)[-1].lower()
    return re.sub(r"-en(-v[\d.]+)?$", "", name)


def window_spec(chunk_tokens: int, chunk_overlap: int, model: str, dimension: int) -> IndexSpec:
    """The window chunker with a title-and-heading header: the index the app has always built."""
    return IndexSpec(
        name=f"window-{chunk_tokens}-header-{model_slug(model)}",
        chunker="window",
        chunker_params={"chunk_tokens": chunk_tokens, "chunk_overlap": chunk_overlap},
        contextualizer="header",
        embedder_model=model,
        dimension=dimension,
    )


# The names of the partial HNSW indexes start with this, and no other index's does.
HNSW_INDEX_PREFIX = "chunks_hnsw_"


def hnsw_index_name(index_id: int) -> str:
    return f"{HNSW_INDEX_PREFIX}{index_id}"


def _int(value: int) -> int:
    """Guards the integers that are written into SQL: they must be real ints."""
    if type(value) is not int:
        raise TypeError(f"expected an int, got {value!r}")
    return value


def vector_cast(index: IndexInfo, table: str | None = None) -> str:
    """`(embedding::vector(384))`: the expression the partial HNSW index is built over. Queries
    must repeat it exactly for the planner to use that index."""
    column = f"{table}.embedding" if table else "embedding"
    return f"({column}::vector({_int(index.dimension)}))"


_COLUMNS = (
    "id, name, chunker, chunker_params, contextualizer, contextualizer_params, embedder_model, "
    "dimension, status, generation, is_active, created_at, error, build_stats"
)


def _from_row(row: TupleRow) -> IndexInfo:
    (
        index_id,
        name,
        chunker,
        chunker_params,
        contextualizer,
        contextualizer_params,
        model,
        dimension,
        status,
        generation,
        is_active,
        created_at,
        error,
        build_stats,
    ) = row
    spec = IndexSpec(
        name=name,
        chunker=chunker,
        chunker_params=chunker_params,
        contextualizer=contextualizer,
        contextualizer_params=contextualizer_params,
        embedder_model=model,
        dimension=dimension,
    )
    return IndexInfo(
        index_id, spec, status, generation, is_active, created_at, error, build_stats or {}
    )


async def _create_hnsw(connection: AsyncConnection[TupleRow], index: IndexInfo) -> None:
    await connection.execute(
        f"CREATE INDEX IF NOT EXISTS {hnsw_index_name(_int(index.id))} ON chunks "
        f"USING hnsw ({vector_cast(index)} vector_cosine_ops) "
        f"WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCTION}) "
        f"WHERE index_id = {_int(index.id)}"
    )


async def get_index(pool: Pool, name: str) -> IndexInfo | None:
    async with pool.connection() as connection:
        cursor = await connection.execute(
            f"SELECT {_COLUMNS} FROM indexes WHERE name = %s", (name,)
        )
        row = await cursor.fetchone()
    return _from_row(row) if row else None


async def get_index_by_id(pool: Pool, index_id: int) -> IndexInfo | None:
    async with pool.connection() as connection:
        cursor = await connection.execute(
            f"SELECT {_COLUMNS} FROM indexes WHERE id = %s", (index_id,)
        )
        row = await cursor.fetchone()
    return _from_row(row) if row else None


@dataclass(frozen=True)
class IndexListing:
    index: IndexInfo
    chunks: int
    documents: int
    # Documents the active index holds and this one doesn't: see `_missing`.
    missing_documents: int

    @property
    def created_at(self) -> datetime:
        """Postgres sets it on every row, and only indexes in Postgres are listed."""
        assert self.index.created_at is not None
        return self.index.created_at


def _missing(index: str) -> str:
    """How many documents the active index holds and `index` (an `indexes` row in scope) does not.

    Uploads and corpus syncs write to the active index only, so an index built before them lacks
    them. Documents its own build skipped (too little text, no stored file) don't count: a
    rebuild would skip them again."""
    return (
        f"(SELECT count(DISTINCT held.document_id) FROM chunks held "
        f"JOIN indexes active ON active.id = held.index_id AND active.is_active "
        f"WHERE NOT EXISTS (SELECT 1 FROM chunks own "
        f"WHERE own.index_id = {index}.id AND own.document_id = held.document_id) "
        f"AND NOT coalesce({index}.build_stats->'skipped_ids', '[]') ? held.document_id::text)"
    )


_LISTING = (
    f"SELECT {{columns}}, count(c.id), count(DISTINCT c.document_id), {_missing('i')} "
    "FROM indexes i "
    "LEFT JOIN chunks c ON c.index_id = i.id {where} GROUP BY i.id ORDER BY i.id"
).replace("{columns}", ", ".join(f"i.{column.strip()}" for column in _COLUMNS.split(",")))


def _listing(row: TupleRow) -> IndexListing:
    return IndexListing(_from_row(row[:-3]), int(row[-3]), int(row[-2]), int(row[-1]))


async def list_indexes(pool: Pool) -> list[IndexListing]:
    """Every index, oldest first, with how many chunks and documents it holds."""
    async with pool.connection() as connection:
        cursor = await connection.execute(_LISTING.replace("{where}", ""))
        rows = await cursor.fetchall()
    return [_listing(row) for row in rows]


async def get_index_listing(pool: Pool, index_id: int) -> IndexListing | None:
    """One index with how many chunks and documents it holds, counting only its own."""
    async with pool.connection() as connection:
        cursor = await connection.execute(
            _LISTING.replace("{where}", "WHERE i.id = %s"), (index_id,)
        )
        row = await cursor.fetchone()
    return _listing(row) if row else None


async def finish_index(pool: Pool, index_id: int, build_stats: Mapping[str, Any]) -> None:
    """Record a build that finished: the index is ready to search or activate."""
    async with pool.connection() as connection:
        await connection.execute(
            "UPDATE indexes SET status = 'ready', error = NULL, build_stats = %s WHERE id = %s",
            (Jsonb(dict(build_stats)), index_id),
        )


async def record_build_stats(pool: Pool, index_id: int, build_stats: Mapping[str, Any]) -> None:
    """Record what a build has taken so far, its status unchanged: for a build in parts, such as
    the chunking lab's one collection at a time."""
    async with pool.connection() as connection:
        await connection.execute(
            "UPDATE indexes SET build_stats = %s WHERE id = %s",
            (Jsonb(dict(build_stats)), index_id),
        )


async def fail_index(pool: Pool, index_id: int, error: str) -> None:
    """Record a build that failed. The active index never fails: its row is left alone."""
    async with pool.connection() as connection:
        await connection.execute(
            "UPDATE indexes SET status = 'failed', error = %s WHERE id = %s AND NOT is_active",
            (error, index_id),
        )


async def retire_index(pool: Pool, index_id: int) -> None:
    """Stop offering the index; its chunks stay until it is dropped. Raises IndexStateError for
    the active index, and LookupError for one that does not exist."""
    async with pool.connection() as connection, connection.transaction():
        cursor = await connection.execute(
            "SELECT is_active FROM indexes WHERE id = %s FOR UPDATE", (index_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            raise LookupError(f"No index {index_id}")
        if row[0]:
            raise IndexStateError("The active index cannot be retired. Activate another first.")
        await connection.execute("UPDATE indexes SET status = 'retired' WHERE id = %s", (index_id,))


async def ensure_index(pool: Pool, spec: IndexSpec) -> IndexInfo:
    """The index with this spec's name, created with its HNSW index if it is new. Raises
    IndexMismatchError if one of that name was built another way."""
    async with pool.connection() as connection, connection.transaction():
        await connection.execute(
            "INSERT INTO indexes (name, chunker, chunker_params, contextualizer, "
            "contextualizer_params, embedder_model, dimension) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (name) DO NOTHING",
            (
                spec.name,
                spec.chunker,
                Jsonb(spec.chunker_params),
                spec.contextualizer,
                Jsonb(spec.contextualizer_params),
                spec.embedder_model,
                spec.dimension,
            ),
        )
        cursor = await connection.execute(
            f"SELECT {_COLUMNS} FROM indexes WHERE name = %s", (spec.name,)
        )
        row = await cursor.fetchone()
        assert row is not None
        index = _from_row(row)
        if index.spec != spec:
            raise IndexMismatchError(
                f"Index {spec.name} exists with {json.dumps(_describe(index.spec))}, "
                f"not {json.dumps(_describe(spec))}."
            )
        await _create_hnsw(connection, index)
    return index


def _describe(spec: IndexSpec) -> dict[str, Any]:
    return {
        "chunker": spec.chunker,
        "chunker_params": spec.chunker_params,
        "contextualizer": spec.contextualizer,
        "embedder_model": spec.embedder_model,
        "dimension": spec.dimension,
    }


async def activate(pool: Pool, index_id: int, *, embedder_model: str | None = None) -> None:
    """Make this the index the app searches, and mark it ready.

    With `embedder_model` the activation is checked, as the lab's is: the index must be ready (or
    active already), embedded with that model and hold every document the active one does, with no
    upload being written to the active one, or IndexStateError is raised and nothing changes.
    Scripts that build an index and activate it at once leave it out."""
    async with pool.connection() as connection, connection.transaction():
        if embedder_model is not None:
            cursor = await connection.execute(
                f"SELECT status, is_active, embedder_model, name, {_missing('indexes')} "
                f"FROM indexes WHERE id = %s FOR UPDATE",
                (index_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                raise LookupError(f"No index {index_id}")
            status, is_active, model, name, missing = row
            if model != embedder_model:
                raise IndexStateError(
                    f"Index {name} was embedded with {model}; the app embeds questions with "
                    f"{embedder_model}."
                )
            if status != "ready" and not is_active:
                raise IndexStateError(f"Index {name} is {status}, not ready.")
            if missing:
                raise IndexStateError(
                    f"Index {name} lacks {missing} of the active index's documents, added since "
                    f"it was built. Rebuild it first."
                )
            cursor = await connection.execute(
                "SELECT EXISTS (SELECT 1 FROM jobs WHERE kind = 'ingest_document' "
                "AND status IN ('parsing', 'embedding'))"
            )
            uploading = await cursor.fetchone()
            if not is_active and uploading is not None and uploading[0]:
                raise IndexStateError(
                    "An upload is being indexed into the active index. Try again when it is done."
                )
        await connection.execute("UPDATE indexes SET is_active = false WHERE is_active")
        await connection.execute(
            "UPDATE indexes SET is_active = true, status = 'ready' WHERE id = %s", (index_id,)
        )


async def active_index(pool: Pool) -> IndexInfo | None:
    async with pool.connection() as connection:
        cursor = await connection.execute(f"SELECT {_COLUMNS} FROM indexes WHERE is_active")
        row = await cursor.fetchone()
    return _from_row(row) if row else None


async def publication(pool: Pool, index_id: int) -> Publication:
    """The index's last publication."""
    async with pool.connection() as connection:
        cursor = await connection.execute(
            "SELECT generation, generation_token, unpublished FROM indexes WHERE id = %s",
            (index_id,),
        )
        row = await cursor.fetchone()
    if row is None:
        raise LookupError(f"No index {index_id}")
    generation, token, unpublished = row
    return Publication(generation, str(token), unpublished)


async def mark_unpublished(connection: AsyncConnection[TupleRow], index_id: int) -> None:
    """Record that this index has writes BM25 has not seen. Called in the transaction of any write
    that changes the index's chunks, as its last step: it locks the index's row until the commit.

    Unconditional on purpose, also when the index is marked already: skipping the update would
    skip the lock, and a publish between it and the commit would clear the mark of a write it
    could not see."""
    await connection.execute("UPDATE indexes SET unpublished = true WHERE id = %s", (index_id,))


async def publish(connection: AsyncConnection[TupleRow], index_id: int) -> int | None:
    """Move the index's generation and give it a new token, so each API worker rebuilds BM25, and
    clear its record of unpublished writes. The new generation, or None if there was nothing to
    publish.

    Takes a connection so that a write can be published in its own transaction."""
    cursor = await connection.execute(
        "UPDATE indexes SET generation = generation + 1, generation_token = gen_random_uuid(), "
        "unpublished = false "
        "WHERE id = %s AND unpublished RETURNING generation",
        (index_id,),
    )
    row = await cursor.fetchone()
    return int(row[0]) if row else None


async def drop_index(pool: Pool, index_id: int) -> None:
    """Delete an index with its chunks and its HNSW index. Documents stay."""
    async with pool.connection() as connection, connection.transaction():
        await connection.execute(f"DROP INDEX IF EXISTS {hnsw_index_name(_int(index_id))}")
        await connection.execute("DELETE FROM indexes WHERE id = %s", (index_id,))


async def delete_retired_index(pool: Pool, index_id: int) -> None:
    """Drop an index that is retired or failed, as `drop_index`. Raises IndexStateError for any
    other, and LookupError for one that does not exist."""
    async with pool.connection() as connection, connection.transaction():
        cursor = await connection.execute(
            "SELECT status, is_active FROM indexes WHERE id = %s FOR UPDATE", (index_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            raise LookupError(f"No index {index_id}")
        status, is_active = row
        if is_active or status not in ("retired", "failed"):
            raise IndexStateError("Only a retired or failed index can be deleted. Retire it first.")
        await connection.execute(f"DROP INDEX IF EXISTS {hnsw_index_name(_int(index_id))}")
        await connection.execute("DELETE FROM indexes WHERE id = %s", (index_id,))


BUILD_INDEX = "build_index"
# The statuses of a build job that may still fill its index.
_LIVE_JOB = ("queued", "parsing", "embedding")
# The newest `build_index` job of each index: (index_id, job_id, status, error).
_LATEST_BUILD_JOBS = (
    "SELECT DISTINCT ON ((payload->>'index_id')::int) "
    "(payload->>'index_id')::int AS index_id, id, status, error "
    "FROM jobs WHERE kind = 'build_index' AND payload ? 'index_id' "
    "ORDER BY (payload->>'index_id')::int, created_at DESC, id"
)


async def latest_build_jobs(pool: Pool) -> dict[int, str]:
    """The newest `build_index` job of each index that has one, by index id."""
    async with pool.connection() as connection:
        cursor = await connection.execute(_LATEST_BUILD_JOBS)
        rows = await cursor.fetchall()
    return {int(index_id): str(job_id) for index_id, job_id, _, _ in rows}


async def latest_build_job(pool: Pool, index_id: int) -> str | None:
    """The newest `build_index` job of this index, or None."""
    async with pool.connection() as connection:
        cursor = await connection.execute(
            f"SELECT id FROM ({_LATEST_BUILD_JOBS}) latest WHERE index_id = %s", (index_id,)
        )
        row = await cursor.fetchone()
    return str(row[0]) if row else None


async def queue_build(
    pool: Pool,
    index_id: int,
    enqueue: Callable[[AsyncConnection[TupleRow]], Awaitable[object]],
) -> bool:
    """Queue a new build of the index if it needs one: it failed, it is building with no build
    job that may still fill it (none, or one that died, failed or was cancelled), or it is ready,
    not active, and lacks documents the active index holds. True if it was queued.

    `enqueue` inserts the job on the connection it is given, in this transaction. The index's
    row stays locked until the commit, so two requests at once queue one build, and the worker's
    sweep of stopped builds (`fail_stopped_builds`) waits for the new job."""
    async with pool.connection() as connection, connection.transaction():
        cursor = await connection.execute(
            f"SELECT status, is_active, {_missing('indexes')} FROM indexes WHERE id = %s "
            f"FOR UPDATE",
            (index_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            raise LookupError(f"No index {index_id}")
        status, is_active, missing = row
        cursor = await connection.execute(
            f"SELECT status FROM ({_LATEST_BUILD_JOBS}) latest WHERE index_id = %s", (index_id,)
        )
        job = await cursor.fetchone()
        live = job is not None and job[0] in _LIVE_JOB
        stopped = status == "building" and not live
        behind = status == "ready" and not is_active and missing > 0
        if not (status == "failed" or stopped or behind):
            return False
        await connection.execute(
            "UPDATE indexes SET status = 'building', error = NULL WHERE id = %s", (index_id,)
        )
        await enqueue(connection)
    return True


async def fail_stopped_builds(
    pool: Pool, *, stale_error: str, worker_died: str, cancelled: str
) -> list[int]:
    """Mark failed every index still building whose newest build job ended without filling it,
    so none waits for a build that will never come. The reason is `worker_died` for a job taken
    back from a worker that stopped responding (its error is `stale_error`), `cancelled` for a
    cancelled one, and the job's own error, which is safe to show, otherwise. The ids marked.

    An index whose row is locked is skipped: `queue_build` is queuing a new job for it."""
    async with pool.connection() as connection, connection.transaction():
        cursor = await connection.execute(
            "SELECT id FROM indexes WHERE status = 'building' AND NOT is_active "
            "FOR UPDATE SKIP LOCKED"
        )
        building = [int(row[0]) for row in await cursor.fetchall()]
        if not building:
            return []
        # A statement of its own, so it sees any job committed before the rows were locked.
        cursor = await connection.execute(
            f"UPDATE indexes SET status = 'failed', error = CASE "
            f"WHEN latest.status = 'cancelled' THEN %s "
            f"WHEN latest.status = 'dead' AND latest.error = %s THEN %s "
            f"ELSE coalesce(latest.error, 'The build failed.') END "
            f"FROM ({_LATEST_BUILD_JOBS}) latest "
            f"WHERE indexes.id = latest.index_id AND indexes.id = ANY(%s) "
            f"AND NOT (latest.status = ANY(%s)) AND latest.status <> 'indexed' "
            f"RETURNING indexes.id",
            (cancelled, stale_error, worker_died, building, list(_LIVE_JOB)),
        )
        return [int(row[0]) for row in await cursor.fetchall()]
