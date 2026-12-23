"""What the chunking lab reads (#80): every document and every index's chunks, for an admin, and a
retriever per index for comparing two.

Nothing here applies the ACL: the lab is admin only, and its routes check that first. Compare
searches as another user, and that ACL runs inside the retriever as for any search.
"""

import re
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from groundwork.config import Settings
from groundwork.container import bm25_root, make_retriever
from groundwork.db.pool import Pool
from groundwork.retrieval.embedder import Embedder
from groundwork.retrieval.hybrid import HybridRetriever
from groundwork.retrieval.indexes import IndexInfo
from groundwork.retrieval.pgvector_store import PgVectorStore
from groundwork.retrieval.reranker import Reranker
from groundwork.retrieval.sparse import SparseCache

DOCUMENT_LIMIT = 200
# Indexes whose BM25 the lab keeps loaded, the ones compared last: each holds a whole index.
SPARSE_CACHED = 4


@dataclass(frozen=True)
class LabDocument:
    doc_id: str
    title: str
    collection: str


@dataclass(frozen=True)
class IndexChunk:
    ordinal: int
    text: str
    context: str | None
    section_path: tuple[str, ...]
    char_start: int
    char_end: int
    token_count: int | None
    cut_distance: float | None


def _like(text: str) -> str:
    return "%" + re.sub(r"([\\%_])", r"\\\1", text) + "%"


async def find_documents(
    pool: Pool, query: str = "", collection: str | None = None
) -> list[LabDocument]:
    """Every document whose title or filename holds `query`, by title, whatever its groups."""
    where, params = ["(d.title ILIKE %s OR d.filename ILIKE %s)"], [_like(query), _like(query)]
    if collection:
        where.append("d.collection_id = %s")
        params.append(collection)
    async with pool.connection() as connection:
        cursor = await connection.execute(
            f"SELECT d.id, d.title, d.collection_id FROM documents d "
            f"WHERE {' AND '.join(where)} ORDER BY d.title, d.id LIMIT {DOCUMENT_LIMIT}",
            params,
        )
        rows = await cursor.fetchall()
    return [
        LabDocument(str(doc_id), title or "", collection_id)
        for doc_id, title, collection_id in rows
    ]


async def get_document(pool: Pool, doc_id: str) -> tuple[LabDocument, int] | None:
    """The document and how far into its text any index's chunks reach."""
    if not doc_id.isdigit():
        return None
    async with pool.connection() as connection:
        cursor = await connection.execute(
            "SELECT d.id, d.title, d.collection_id, "
            "coalesce((SELECT max(c.char_end) FROM chunks c WHERE c.document_id = d.id), 0) "
            "FROM documents d WHERE d.id = %s",
            (int(doc_id),),
        )
        row = await cursor.fetchone()
    if row is None:
        return None
    found, title, collection, length = row
    return LabDocument(str(found), title or "", collection), int(length)


async def index_chunks(pool: Pool, index_id: int, doc_id: str) -> list[IndexChunk]:
    async with pool.connection() as connection:
        cursor = await connection.execute(
            "SELECT ordinal, text, context, section_path, char_start, char_end, token_count, "
            "cut_distance FROM chunks WHERE index_id = %s AND document_id = %s ORDER BY ordinal",
            (index_id, int(doc_id)),
        )
        rows = await cursor.fetchall()
    return [
        IndexChunk(
            ordinal, text, context, tuple(path or ()), start or 0, end or 0, tokens, distance
        )
        for ordinal, text, context, path, start, end, tokens, distance in rows
    ]


def chunk_stats(chunks: Sequence[IndexChunk]) -> dict[str, Any]:
    tokens = [chunk.token_count for chunk in chunks if chunk.token_count is not None]
    return {
        "count": len(chunks),
        "avg_tokens": sum(tokens) / len(tokens) if tokens else None,
        "min_tokens": min(tokens, default=None),
        "max_tokens": max(tokens, default=None),
    }


class LabRetrievers:
    """A retriever per index, built as the app's (`make_retriever`), each with its own BM25
    cache, kept while the server runs."""

    def __init__(
        self, settings: Settings, pool: Pool, embedder: Embedder, reranker: Reranker | None
    ) -> None:
        self._settings = settings
        self._pool = pool
        self._embedder = embedder
        self._reranker = reranker
        # Least recently compared first.
        self._sparse: OrderedDict[int, SparseCache] = OrderedDict()

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def pool(self) -> Pool:
        return self._pool

    @property
    def embedder(self) -> Embedder:
        """The configured embedder: what a new index is built with."""
        return self._embedder

    @property
    def dimension(self) -> int:
        """Of the configured embedder: what a new index is built with."""
        return self._embedder.dimension

    def retriever(self, index: IndexInfo) -> HybridRetriever:
        store = PgVectorStore(self._pool, index)
        sparse = self._sparse.get(index.id)
        if sparse is None:
            sparse = SparseCache(store, bm25_root(self._settings), check_seconds=0)
            self._sparse[index.id] = sparse
            while len(self._sparse) > SPARSE_CACHED:
                self._sparse.popitem(last=False)
        else:
            self._sparse.move_to_end(index.id)
        return make_retriever(self._settings, self._embedder, store, sparse, self._reranker)

    @property
    def sparse_cached(self) -> tuple[int, ...]:
        """The indexes whose BM25 is kept, least recently compared first."""
        return tuple(self._sparse)

    def forget(self, index_id: int) -> None:
        self._sparse.pop(index_id, None)
