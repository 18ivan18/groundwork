"""The chunk store on Postgres and pgvector.

The index's id and dimension are written into the SQL as literals (D19): psycopg prepares a
statement after five runs, and a generic plan for `index_id = $1` cannot use the partial HNSW
index, so a parameter there would quietly turn the vector search into a sequential scan.
"""

from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from psycopg import AsyncConnection
from psycopg.errors import UniqueViolation
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from groundwork.db.pool import Pool
from groundwork.domain.models import (
    UNRESTRICTED,
    Access,
    Chunk,
    CollectionInfo,
    Document,
    DocumentChanges,
    DocumentMeta,
    DocumentQuery,
    LibraryFacets,
    SearchFilters,
    make_chunk_id,
    normalized_format,
    parse_chunk_id,
)
from groundwork.retrieval import indexes
from groundwork.retrieval.indexes import IndexInfo, Publication, vector_cast
from groundwork.retrieval.store import (
    CorpusDocument,
    DenseHit,
    DuplicateDocumentError,
    normalized_groups,
)

# hnsw.ef_search, the most chunks one pass over the graph finds: what every search gets, and
# pgvector's limit. At pgvector's default of 40 the graph misses documents (docs/RETRIEVAL.md).
_EF_SEARCH = 400
_MAX_EF_SEARCH = 1000

# The advisory lock a corpus sync holds. Any number that nothing else in this database locks.
_SYNC_LOCK = 139_000_001

_DOCUMENT_COLUMNS = (
    "d.id, d.title, d.collection_id, d.doc_type, d.doc_date, d.filename, d.metadata, "
    "d.access_groups, d.owner_id, d.created_at, d.storage_path"
)
# Rows start with the document's columns; what a query adds follows.
_D = 11
_CHUNK_COLUMNS = (
    "c.ordinal, c.text, c.section_path, c.page, c.char_start, c.char_end, c.context, "
    "c.token_count, c.cut_distance"
)
_C = 9


def _document(row: Sequence[Any]) -> Document:
    (
        doc_id,
        title,
        collection,
        doc_type,
        doc_date,
        filename,
        metadata,
        groups,
        owner,
        created,
        storage_path,
    ) = row
    return Document(
        doc_id=str(doc_id),
        title=title,
        collection_id=collection,
        doc_type=doc_type,
        doc_date=doc_date,
        filename=filename,
        metadata=metadata,
        access_groups=tuple(groups),
        owner_id=owner,
        ingested_at=created,
        storage_path=storage_path,
    )


def _passage(row: Sequence[Any]) -> tuple[Chunk, Document]:
    """A row of _DOCUMENT_COLUMNS followed by _CHUNK_COLUMNS."""
    document = _document(row[:_D])
    (
        ordinal,
        text,
        section_path,
        page,
        char_start,
        char_end,
        context,
        token_count,
        cut_distance,
    ) = row[_D : _D + _C]
    chunk = Chunk(
        chunk_id=make_chunk_id(document.doc_id, ordinal),
        doc_id=document.doc_id,
        text=text,
        section_path=tuple(section_path),
        page=page,
        char_start=char_start,
        char_end=char_end,
        cut_distance=cut_distance,
        context=context,
        token_count=token_count,
    )
    return chunk, document


# A document's format, as domain.models.document_format gives it: the file name's suffix after its
# last dot, lowercase, `htm` as `html`, empty without one.
_FORMAT_SQL = (
    "(SELECT CASE s WHEN 'htm' THEN 'html' ELSE coalesce(s, '') END "
    r"FROM lower(substring(d.filename from '\.([^./]+)$')) AS s)"
)

_SORT_SQL = {
    "title": 'lower(d.title) COLLATE "C"',
    "ingested_at": "d.created_at",
    "doc_date": "d.doc_date",
}


def _like(text: str) -> str:
    """An ILIKE pattern for text anywhere, its wildcards taken literally."""
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _query_sql(query: DocumentQuery) -> tuple[str, list[Any]]:
    """`AND` clauses on `documents d` for a library query, with their parameters."""
    clauses: list[str] = []
    params: list[Any] = []
    if query.collections:
        clauses.append("d.collection_id = ANY(%s)")
        params.append(list(query.collections))
    if query.doc_types:
        clauses.append("d.doc_type = ANY(%s)")
        params.append(list(query.doc_types))
    if query.access_groups:
        clauses.append("d.access_groups && %s::text[]")
        params.append(list(query.access_groups))
    if query.owner_id is not None:
        clauses.append("d.owner_id = %s")
        params.append(query.owner_id)
    if query.date_from:
        clauses.append("d.doc_date >= %s")
        params.append(query.date_from)
    if query.date_to:
        clauses.append("d.doc_date <= %s")
        params.append(query.date_to)
    if query.formats:
        clauses.append(f"{_FORMAT_SQL} = ANY(%s)")
        params.append(sorted({normalized_format(value) for value in query.formats}))
    if query.text:
        clauses.append("(d.title ILIKE %s OR d.filename ILIKE %s)")
        params.extend([_like(query.text)] * 2)
    return "".join(f" AND {clause}" for clause in clauses), params


def _filter_sql(
    filters: SearchFilters | None, access: Access = UNRESTRICTED
) -> tuple[str, list[Any]]:
    """Extra `AND` clauses on `chunks c`, with their parameters. The groups are checked on the
    copy in `chunks`, so the ACL runs in the vector query itself."""
    clauses: list[str] = []
    params: list[Any] = []
    if access.groups is not None:
        clauses.append("c.access_groups && %s::text[]")
        params.append(sorted(access.groups))
    if filters is None:
        return "".join(f" AND {clause}" for clause in clauses), params
    if filters.collections:
        clauses.append("c.collection_id = ANY(%s)")
        params.append(list(filters.collections))
    if filters.date_from:
        clauses.append("c.doc_date >= %s")
        params.append(filters.date_from)
    if filters.date_to:
        clauses.append("c.doc_date <= %s")
        params.append(filters.date_to)
    if filters.doc_types:
        clauses.append("c.document_id IN (SELECT id FROM documents WHERE doc_type = ANY(%s))")
        params.append(list(filters.doc_types))
    if filters.metadata:
        clauses.append("c.document_id IN (SELECT id FROM documents WHERE metadata @> %s)")
        params.append(Jsonb(dict(filters.metadata)))
    return "".join(f" AND {clause}" for clause in clauses), params


async def stored_documents(pool: Pool) -> list[tuple[Document, str | None, str]]:
    """Every stored document, uploads and corpus documents, by id: each with its manifest key
    (None for an upload) and the hash of the bytes it was stored from."""
    async with pool.connection() as connection:
        cursor = await connection.execute(
            f"SELECT {_DOCUMENT_COLUMNS}, d.manifest_key, d.content_hash FROM documents d "
            f"ORDER BY d.id"
        )
        rows = await cursor.fetchall()
    return [(_document(row[:_D]), row[_D], row[_D + 1]) for row in rows]


class PgVectorStore:
    def __init__(self, pool: Pool, index: IndexInfo, *, exact: bool = False) -> None:
        """`exact` turns off index scans for the vector query, so results do not depend on the
        HNSW graph: the CI eval uses it to be deterministic."""
        self._pool = pool
        self._index = index
        self._exact = exact
        self._id = int(index.id)

    @property
    def index(self) -> IndexInfo:
        return self._index

    @property
    def pool(self) -> Pool:
        return self._pool

    async def find_document(self, content_hash: str, meta: DocumentMeta) -> str | None:
        async with self._pool.connection() as connection:
            return await self._find(connection, content_hash, meta)

    async def find_upload(self, content_hash: str, meta: DocumentMeta) -> str | None:
        async with self._pool.connection() as connection:
            return await self._find_upload(connection, content_hash, meta)

    async def _find_upload(
        self, connection: AsyncConnection[TupleRow], content_hash: str, meta: DocumentMeta
    ) -> str | None:
        return await self._find(connection, content_hash, meta, "AND d.manifest_key IS NULL ")

    async def _find(
        self,
        connection: AsyncConnection[TupleRow],
        content_hash: str,
        meta: DocumentMeta,
        only: str = "",
    ) -> str | None:
        cursor = await connection.execute(
            f"SELECT d.id FROM documents d WHERE d.content_hash = %s AND d.collection_id = %s "
            f"AND d.access_groups = %s AND d.owner_id IS NOT DISTINCT FROM %s {only}"
            f"AND EXISTS (SELECT 1 FROM chunks c WHERE c.index_id = {self._id} "
            f"AND c.document_id = d.id) ORDER BY d.manifest_key IS NOT NULL, d.id LIMIT 1",
            (
                content_hash,
                meta.collection_id,
                list(normalized_groups(meta.access_groups)),
                meta.owner_id,
            ),
        )
        row = await cursor.fetchone()
        return str(row[0]) if row else None

    async def add(
        self,
        meta: DocumentMeta,
        content_hash: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        *,
        publish: bool = False,
    ) -> Document:
        async with self._pool.connection() as connection, connection.transaction():
            # Every writer locks in the same order, so two can't deadlock: the collection, the
            # document, its chunks, and last the rows of the indexes, by id.
            await self._ensure_collection(connection, meta)
            document = await self._upsert_upload(connection, meta, content_hash)
            await self._store_chunks(connection, document, chunks, embeddings)
            await self._mark_unpublished(connection, {self._id})
            if publish:
                await indexes.publish(connection, self._id)
        return document

    async def add_corpus_document(
        self,
        meta: DocumentMeta,
        content_hash: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        *,
        manifest_key: str,
    ) -> Document | None:
        # Locks in the same order as `add`.
        async with self._pool.connection() as connection, connection.transaction():
            await self._ensure_collection(connection, meta)
            stored = await self._corpus_documents(
                connection,
                "WHERE d.collection_id = %s AND d.manifest_key = %s FOR UPDATE OF d",
                (meta.collection_id, manifest_key),
            )
            uploaded = await self._find_upload(connection, content_hash, meta) is not None
            outdated = [
                item
                for item in stored
                if not item.is_current(content_hash, meta) or (uploaded and item.in_index)
            ]
            changed = await self._remove(connection, [item.document.doc_id for item in outdated])
            document = None
            if not uploaded:
                if stored and not outdated:
                    document = stored[0].document
                else:
                    document = await self._insert_document(
                        connection, meta, content_hash, manifest_key
                    )
                await self._store_chunks(connection, document, chunks, embeddings)
                changed.add(self._id)
            await self._mark_unpublished(connection, changed)
        return document

    async def add_chunks(
        self, doc_id: str, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
    ) -> Document | None:
        # The document is locked as `add` locks it; its collection exists already.
        async with self._pool.connection() as connection, connection.transaction():
            cursor = await connection.execute(
                f"SELECT {_DOCUMENT_COLUMNS} FROM documents d WHERE d.id = %s FOR UPDATE",
                (int(doc_id),),
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            document = _document(row)
            await self._store_chunks(connection, document, chunks, embeddings)
            await self._mark_unpublished(connection, {self._id})
        return document

    @staticmethod
    async def _ensure_collection(connection: AsyncConnection[TupleRow], meta: DocumentMeta) -> None:
        await connection.execute(
            "INSERT INTO collections (id, name) VALUES (%s, %s) ON CONFLICT DO NOTHING",
            (meta.collection_id, meta.collection_id),
        )

    async def _store_chunks(
        self,
        connection: AsyncConnection[TupleRow],
        document: Document,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Make this index hold exactly these chunks of the document, each with the context,
        token count and cut distance it carries."""
        if len(chunks) != len(embeddings):
            raise ValueError("Every chunk needs one embedding")
        rows = [
            (
                self._id,
                int(document.doc_id),
                ordinal,
                chunk.text,
                chunk.context,
                list(chunk.section_path),
                chunk.page,
                chunk.char_start,
                chunk.char_end,
                list(document.access_groups),
                document.collection_id,
                document.doc_date,
                np.asarray(embedding, dtype=np.float32),
                chunk.token_count,
                chunk.cut_distance,
            )
            for ordinal, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True))
        ]
        async with connection.cursor() as cursor:
            await cursor.executemany(
                "INSERT INTO chunks (index_id, document_id, ordinal, text, context, "
                "section_path, page, char_start, char_end, access_groups, collection_id, "
                "doc_date, embedding, token_count, cut_distance) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (index_id, document_id, ordinal) DO UPDATE SET "
                "text = EXCLUDED.text, context = EXCLUDED.context, "
                "section_path = EXCLUDED.section_path, page = EXCLUDED.page, "
                "char_start = EXCLUDED.char_start, char_end = EXCLUDED.char_end, "
                "access_groups = EXCLUDED.access_groups, "
                "collection_id = EXCLUDED.collection_id, doc_date = EXCLUDED.doc_date, "
                "embedding = EXCLUDED.embedding, token_count = EXCLUDED.token_count, "
                "cut_distance = EXCLUDED.cut_distance",
                rows,
            )
        # A document chunked again into fewer chunks leaves none of the old ones behind.
        await connection.execute(
            f"DELETE FROM chunks WHERE index_id = {self._id} AND document_id = %s "
            f"AND ordinal >= %s",
            (int(document.doc_id), len(chunks)),
        )

    async def _upsert_upload(
        self, connection: AsyncConnection[TupleRow], meta: DocumentMeta, content_hash: str
    ) -> Document:
        # The no-op update makes RETURNING give the existing row, whose tags are kept.
        return await self._insert_document(
            connection,
            meta,
            content_hash,
            None,
            "ON CONFLICT (content_hash, collection_id, access_groups, owner_id) "
            "WHERE manifest_key IS NULL DO UPDATE SET content_hash = EXCLUDED.content_hash ",
        )

    async def _insert_document(
        self,
        connection: AsyncConnection[TupleRow],
        meta: DocumentMeta,
        content_hash: str,
        manifest_key: str | None,
        on_conflict: str = "",
    ) -> Document:
        cursor = await connection.execute(
            "INSERT INTO documents AS d (manifest_key, content_hash, collection_id, title, "
            "filename, doc_type, doc_date, metadata, access_groups, owner_id, storage_path) "
            f"VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) {on_conflict}"
            f"RETURNING {_DOCUMENT_COLUMNS}",
            (
                manifest_key,
                content_hash,
                meta.collection_id,
                meta.title,
                meta.filename,
                meta.doc_type,
                meta.doc_date,
                Jsonb(dict(meta.metadata)),
                list(normalized_groups(meta.access_groups)),
                meta.owner_id,
                meta.storage_path,
            ),
        )
        row = await cursor.fetchone()
        assert row is not None
        return _document(row)

    async def corpus_documents(self) -> list[CorpusDocument]:
        async with self._pool.connection() as connection:
            return await self._corpus_documents(
                connection, "WHERE d.manifest_key IS NOT NULL ORDER BY d.id"
            )

    async def _corpus_documents(
        self, connection: AsyncConnection[TupleRow], where: str, params: Sequence[Any] = ()
    ) -> list[CorpusDocument]:
        cursor = await connection.execute(
            f"SELECT {_DOCUMENT_COLUMNS}, d.manifest_key, d.content_hash, "
            f"EXISTS (SELECT 1 FROM chunks c WHERE c.index_id = {self._id} "
            f"AND c.document_id = d.id) FROM documents d {where}",
            params,
        )
        return [
            CorpusDocument(_document(document), key, content_hash, in_index)
            for *document, key, content_hash, in_index in await cursor.fetchall()
        ]

    async def remove_corpus_documents(self, doc_ids: Sequence[str]) -> None:
        async with self._pool.connection() as connection, connection.transaction():
            await self._mark_unpublished(connection, await self._remove(connection, doc_ids))

    @staticmethod
    async def _remove(connection: AsyncConnection[TupleRow], doc_ids: Sequence[str]) -> set[int]:
        """Delete corpus documents and their chunks. The ids of the indexes that held any."""
        # Locked first: nothing can add chunks of these documents between here and the commit.
        cursor = await connection.execute(
            "SELECT id FROM documents WHERE id = ANY(%s) AND manifest_key IS NOT NULL "
            "ORDER BY id FOR UPDATE",
            ([int(doc_id) for doc_id in doc_ids],),
        )
        ids = [doc_id for (doc_id,) in await cursor.fetchall()]
        cursor = await connection.execute(
            "WITH gone AS (DELETE FROM chunks WHERE document_id = ANY(%s) RETURNING index_id) "
            "SELECT DISTINCT index_id FROM gone",
            (ids,),
        )
        held = {int(index_id) for (index_id,) in await cursor.fetchall()}
        await connection.execute("DELETE FROM documents WHERE id = ANY(%s)", (ids,))
        return held

    @staticmethod
    async def _mark_unpublished(
        connection: AsyncConnection[TupleRow], index_ids: Iterable[int]
    ) -> None:
        for index_id in sorted(index_ids):
            await indexes.mark_unpublished(connection, index_id)

    @asynccontextmanager
    async def syncing(self) -> AsyncIterator[None]:
        # Keeps one connection for the whole sync. The lock goes with its transaction, so also
        # when the process dies.
        async with self._pool.connection() as connection, connection.transaction():
            await connection.execute("SELECT pg_advisory_xact_lock(%s)", (_SYNC_LOCK,))
            yield

    def search_sql(
        self,
        query_embedding: Sequence[float],
        n: int,
        filters: SearchFilters | None = None,
        access: Access = UNRESTRICTED,
    ) -> tuple[str, list[Any]]:
        """The vector query and its parameters. Public so tests and docs/RETRIEVAL.md can EXPLAIN
        exactly what `search` runs.

        The index id and the limit are written into the SQL, not passed as parameters. psycopg
        prepares a statement on its fifth run, and Postgres may then plan it generically: with
        the index id unknown, the partial HNSW index cannot be used (D19). With the limit
        unknown, Postgres keeps re-planning every search rather than use a generic plan; with it
        written in, the generic plan uses the index and planning is skipped (docs/RETRIEVAL.md).
        Both are ints from this code, never user input."""
        where, params = _filter_sql(filters, access)
        cast = vector_cast(self._index, "c")
        query = np.asarray(query_embedding, dtype=np.float32)
        sql = (
            f"SELECT {_DOCUMENT_COLUMNS}, {_CHUNK_COLUMNS}, c.distance FROM ("
            f"SELECT c.*, {cast} <=> %s::vector({self._index.dimension}) AS distance "
            f"FROM chunks c WHERE c.index_id = {self._id}{where} "
            f"ORDER BY distance LIMIT {int(n)}"
            f") c JOIN documents d ON d.id = c.document_id ORDER BY c.distance"
        )
        return sql, [query, *params]

    def search_settings(
        self, n: int, filters: SearchFilters | None = None, access: Access = UNRESTRICTED
    ) -> list[str]:
        """The SET LOCAL statements a search for n runs first, in its own transaction."""
        if self._exact:
            return ["SET LOCAL enable_indexscan = off"]
        # With this many candidates the planner may judge the graph dearer than reading every
        # chunk of a small index, and search exactly (docs/RETRIEVAL.md).
        ef_search = min(max(int(n), _EF_SEARCH), _MAX_EF_SEARCH)
        settings = [f"SET LOCAL hnsw.ef_search = {ef_search}"]
        if filters is not None or access.groups is not None:
            # pgvector 0.8: keep scanning the graph until n rows pass the filter, rather than
            # filtering the first ef_search rows and returning fewer than n
            # (test_a_restrictive_filter_still_returns_n_rows).
            settings.append("SET LOCAL hnsw.iterative_scan = strict_order")
        return settings

    async def search(
        self,
        query_embedding: Sequence[float],
        n: int,
        filters: SearchFilters | None = None,
        *,
        access: Access,
    ) -> list[DenseHit]:
        sql, params = self.search_sql(query_embedding, n, filters, access)
        async with self._pool.connection() as connection, connection.transaction():
            for setting in self.search_settings(n, filters, access):
                await connection.execute(setting)
            cursor = await connection.execute(sql, params)
            rows = await cursor.fetchall()
        hits = []
        for row in rows:
            chunk, document = _passage(row)
            hits.append(DenseHit(chunk, document, similarity=1.0 - float(row[_D + _C])))
        return hits

    async def get(
        self, chunk_ids: Sequence[str], *, access: Access
    ) -> dict[str, tuple[Chunk, Document]]:
        if not chunk_ids:
            return {}
        keys = [parse_chunk_id(chunk_id) for chunk_id in chunk_ids]
        where, params = _filter_sql(None, access)
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {_DOCUMENT_COLUMNS}, {_CHUNK_COLUMNS} FROM chunks c "
                f"JOIN documents d ON d.id = c.document_id "
                f"JOIN unnest(%s::bigint[], %s::int[]) AS k(document_id, ordinal) "
                f"ON k.document_id = c.document_id AND k.ordinal = c.ordinal "
                f"WHERE c.index_id = {self._id}{where}",
                [[int(doc_id) for doc_id, _ in keys], [ordinal for _, ordinal in keys], *params],
            )
            rows = await cursor.fetchall()
        passages = [_passage(row) for row in rows]
        return {chunk.chunk_id: (chunk, document) for chunk, document in passages}

    async def all_passages(self) -> list[tuple[Chunk, Document]]:
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {_DOCUMENT_COLUMNS}, {_CHUNK_COLUMNS} FROM chunks c "
                f"JOIN documents d ON d.id = c.document_id WHERE c.index_id = {self._id} "
                f"ORDER BY c.document_id, c.ordinal"
            )
            rows = await cursor.fetchall()
        return [_passage(row) for row in rows]

    async def matching_ids(self, filters: SearchFilters) -> set[str]:
        where, params = _filter_sql(filters)
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT c.document_id, c.ordinal FROM chunks c "
                f"WHERE c.index_id = {self._id}{where}",
                params,
            )
            rows = await cursor.fetchall()
        return {make_chunk_id(str(doc_id), ordinal) for doc_id, ordinal in rows}

    async def documents(self, *, access: Access) -> list[tuple[Document, int]]:
        where, params = _filter_sql(None, access)
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {_DOCUMENT_COLUMNS}, count(*) FROM documents d "
                f"JOIN chunks c ON c.document_id = d.id AND c.index_id = {self._id}{where} "
                f"GROUP BY d.id ORDER BY d.title, d.id",
                params,
            )
            rows = await cursor.fetchall()
        return [(_document(row[:_D]), int(row[_D])) for row in rows]

    def _visible_sql(self, access: Access) -> tuple[str, list[Any]]:
        """`documents d` limited to those `access` may read with chunks in this index. The ACL
        runs on the chunks' copy of the groups, as for every other read."""
        where, params = _filter_sql(None, access)
        return (
            f"documents d WHERE EXISTS (SELECT 1 FROM chunks c "
            f"WHERE c.document_id = d.id AND c.index_id = {self._id}{where})",
            params,
        )

    async def library_page(
        self, query: DocumentQuery, *, access: Access
    ) -> tuple[list[tuple[Document, int]], int]:
        visible, visible_params = self._visible_sql(access)
        where, params = _query_sql(query)
        field = query.sort.lstrip("-")
        direction = "DESC" if query.sort.startswith("-") else "ASC"
        order = f"{_SORT_SQL[field]} {direction} NULLS LAST, d.id {direction}"
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {_DOCUMENT_COLUMNS}, (SELECT count(*) FROM chunks c "
                f"WHERE c.document_id = d.id AND c.index_id = {self._id}) "
                f"FROM {visible}{where} ORDER BY {order} "
                f"LIMIT {int(query.limit)} OFFSET {int(query.offset)}",
                [*visible_params, *params],
            )
            rows = await cursor.fetchall()
            cursor = await connection.execute(
                f"SELECT count(*) FROM {visible}{where}", [*visible_params, *params]
            )
            total = await cursor.fetchone()
        assert total is not None
        return [(_document(row[:_D]), int(row[_D])) for row in rows], int(total[0])

    async def library_facets(self, *, access: Access) -> LibraryFacets:
        visible, params = self._visible_sql(access)
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"WITH v AS (SELECT d.*, {_FORMAT_SQL} AS format FROM {visible}) SELECT "
                "array(SELECT DISTINCT collection_id FROM v), "
                "array(SELECT DISTINCT doc_type FROM v), "
                "array(SELECT DISTINCT format FROM v WHERE format <> ''), "
                "array(SELECT DISTINCT g FROM v, unnest(v.access_groups) AS g), "
                "array(SELECT DISTINCT owner_id FROM v WHERE owner_id IS NOT NULL)",
                params,
            )
            row = await cursor.fetchone()
        assert row is not None
        # Sorted here, as Python sorts, whatever the database's collation.
        collections, doc_types, formats, groups, owners = (sorted(values) for values in row)
        return LibraryFacets(
            collections=collections,
            doc_types=doc_types,
            formats=formats,
            access_groups=groups,
            owners=owners,
        )

    async def collections(self) -> list[CollectionInfo]:
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT k.id, k.name, k.description, EXISTS (SELECT 1 FROM documents d "
                "WHERE d.collection_id = k.id AND d.manifest_key IS NOT NULL) "
                "FROM collections k ORDER BY k.id"
            )
            rows = await cursor.fetchall()
        return [
            CollectionInfo(id=id_, name=name, description=description, protected=protected)
            for id_, name, description, protected in rows
        ]

    async def document(self, doc_id: str, *, access: Access) -> tuple[Document, int] | None:
        if not doc_id.isdigit():
            return None
        where, params = _filter_sql(None, access)
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {_DOCUMENT_COLUMNS}, count(*) FROM documents d "
                f"JOIN chunks c ON c.document_id = d.id AND c.index_id = {self._id}{where} "
                f"WHERE d.id = %s GROUP BY d.id",
                [*params, int(doc_id)],
            )
            row = await cursor.fetchone()
        return (_document(row[:_D]), int(row[_D])) if row else None

    async def sections(self, doc_id: str, *, access: Access) -> list[tuple[int, tuple[str, ...]]]:
        if not doc_id.isdigit():
            return []
        where, params = _filter_sql(None, access)
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT c.ordinal, c.section_path FROM chunks c "
                f"WHERE c.index_id = {self._id} AND c.document_id = %s{where} ORDER BY c.ordinal",
                [int(doc_id), *params],
            )
            return [(ordinal, tuple(path)) for ordinal, path in await cursor.fetchall()]

    async def document_indexes(self, doc_id: str) -> list[str]:
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT i.name FROM indexes i WHERE EXISTS (SELECT 1 FROM chunks c "
                "WHERE c.index_id = i.id AND c.document_id = %s) ORDER BY i.name",
                (int(doc_id),),
            )
            return [name for (name,) in await cursor.fetchall()]

    async def update_document(self, doc_id: str, changes: DocumentChanges) -> Document:
        groups = (
            None
            if changes.access_groups is None
            else list(normalized_groups(changes.access_groups))
        )
        try:
            async with self._pool.connection() as connection, connection.transaction():
                cursor = await connection.execute(
                    "UPDATE documents d SET title = coalesce(%s, title), "
                    "doc_type = coalesce(%s, doc_type), doc_date = coalesce(%s, doc_date), "
                    "access_groups = coalesce(%s, access_groups) "
                    f"WHERE d.id = %s AND d.manifest_key IS NULL RETURNING {_DOCUMENT_COLUMNS}",
                    (changes.title, changes.doc_type, changes.doc_date, groups, int(doc_id)),
                )
                row = await cursor.fetchone()
                if row is None:
                    raise LookupError(f"No upload {doc_id}")
                document = _document(row)
                # Chunks carry copies of the fields searches filter on, in every index.
                cursor = await connection.execute(
                    "WITH changed AS (UPDATE chunks SET access_groups = %s, doc_date = %s "
                    "WHERE document_id = %s RETURNING index_id) "
                    "SELECT DISTINCT index_id FROM changed",
                    (list(document.access_groups), document.doc_date, int(doc_id)),
                )
                held = {int(index_id) for (index_id,) in await cursor.fetchall()}
                await self._mark_unpublished(connection, held)
        except UniqueViolation as error:
            raise DuplicateDocumentError(
                "The same file is already stored for these groups."
            ) from error
        return document

    async def delete_document(self, doc_id: str) -> None:
        async with self._pool.connection() as connection, connection.transaction():
            # Locked first: nothing can add chunks of it between here and the commit.
            cursor = await connection.execute(
                "SELECT id FROM documents WHERE id = %s AND manifest_key IS NULL FOR UPDATE",
                (int(doc_id),),
            )
            if await cursor.fetchone() is None:
                return
            cursor = await connection.execute(
                "WITH gone AS (DELETE FROM chunks WHERE document_id = %s RETURNING index_id) "
                "SELECT DISTINCT index_id FROM gone",
                (int(doc_id),),
            )
            held = {int(index_id) for (index_id,) in await cursor.fetchall()}
            # Its jobs keep their history (ON DELETE SET NULL).
            await connection.execute("DELETE FROM documents WHERE id = %s", (int(doc_id),))
            await self._mark_unpublished(connection, held)

    async def storage_path_in_use(self, storage_path: str) -> bool:
        return bool(
            await self._count(
                "SELECT count(*) FROM documents WHERE storage_path = %s", (storage_path,)
            )
        )

    async def is_corpus_document(self, doc_id: str) -> bool:
        return bool(
            await self._count(
                "SELECT count(*) FROM documents WHERE id = %s AND manifest_key IS NOT NULL",
                (int(doc_id),),
            )
        )

    async def count_chunks(self) -> int:
        return await self._count(f"SELECT count(*) FROM chunks WHERE index_id = {self._id}")

    async def count_documents(self) -> int:
        return await self._count(
            f"SELECT count(DISTINCT document_id) FROM chunks WHERE index_id = {self._id}"
        )

    async def count_document_chunks(self, doc_id: str) -> int:
        return await self._count(
            f"SELECT count(*) FROM chunks WHERE index_id = {self._id} AND document_id = %s",
            (int(doc_id),),
        )

    async def publication(self) -> Publication:
        return await indexes.publication(self._pool, self._id)

    async def publish(self) -> int | None:
        async with self._pool.connection() as connection:
            return await indexes.publish(connection, self._id)

    async def publish_all(self) -> dict[str, int]:
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT id, name FROM indexes WHERE unpublished ORDER BY id"
            )
            rows = await cursor.fetchall()
        published = {}
        for index_id, name in rows:
            # One transaction each: holding several rows could deadlock with another writer.
            async with self._pool.connection() as connection:
                generation = await indexes.publish(connection, index_id)
            if generation is not None:
                published[name] = generation
        return published

    async def vacuum(self) -> None:
        async with self._pool.connection() as connection:
            # VACUUM can't run in a transaction.
            await connection.set_autocommit(True)
            try:
                # Left to itself, VACUUM skips the indexes when few of the table's pages hold
                # removed chunks, and the HNSW graphs would go on leading to them.
                await connection.execute("VACUUM (INDEX_CLEANUP ON) chunks")
            finally:
                await connection.set_autocommit(False)

    async def _count(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        async with self._pool.connection() as connection:
            cursor = await connection.execute(sql, params)
            row = await cursor.fetchone()
        assert row is not None
        return int(row[0])
