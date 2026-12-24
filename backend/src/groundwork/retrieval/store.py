"""The chunk store: where one index's chunks, vectors and documents live.

`PgVectorStore` is the store the app runs on. `MemoryStore` keeps everything in a list, for tests
that need no database; the contract tests in tests/unit/test_store.py run against both.
"""

from collections.abc import Iterable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, fields
from typing import Any, Protocol

from groundwork.domain.models import (
    Access,
    Chunk,
    CollectionInfo,
    Document,
    DocumentChanges,
    DocumentMeta,
    DocumentQuery,
    DocumentSort,
    LibraryFacets,
    SearchFilters,
    document_format,
    normalized_format,
)
from groundwork.retrieval.indexes import IndexInfo, Publication


@dataclass(frozen=True)
class DenseHit:
    chunk: Chunk
    document: Document
    similarity: float


def normalized_groups(groups: Sequence[str]) -> tuple[str, ...]:
    """Sorted and without duplicates, as the documents table stores them."""
    return tuple(sorted(set(groups)))


def _tags(meta: DocumentMeta) -> dict[str, Any]:
    values = {field.name: getattr(meta, field.name) for field in fields(DocumentMeta)}
    values["metadata"] = dict(meta.metadata)
    values["access_groups"] = normalized_groups(meta.access_groups)
    return values


@dataclass(frozen=True)
class CorpusDocument:
    """A document stored by a corpus sync. Its collection and key identify it."""

    document: Document
    key: str
    content_hash: str
    # Whether this index holds its chunks: another index may hold them instead.
    in_index: bool

    def is_current(self, content_hash: str, meta: DocumentMeta) -> bool:
        """Whether it was stored from these bytes and tags, access groups included."""
        return self.content_hash == content_hash and _tags(self.document) == _tags(meta)


def matches(document: Document, filters: SearchFilters | None) -> bool:
    """Whether a document passes the filters, for stores that filter in Python."""
    if filters is None:
        return True
    if filters.collections and document.collection_id not in filters.collections:
        return False
    if filters.doc_types and document.doc_type not in filters.doc_types:
        return False
    if filters.date_from or filters.date_to:
        if document.doc_date is None:
            return False
        if filters.date_from and document.doc_date < filters.date_from:
            return False
        if filters.date_to and document.doc_date > filters.date_to:
            return False
    return all(document.metadata.get(key) == value for key, value in filters.metadata.items())


def matches_query(document: Document, query: DocumentQuery) -> bool:
    """Whether a document passes a library query's filters, for stores that filter in Python."""
    if query.collections and document.collection_id not in query.collections:
        return False
    if query.doc_types and document.doc_type not in query.doc_types:
        return False
    if query.access_groups and set(query.access_groups).isdisjoint(document.access_groups):
        return False
    if query.owner_id is not None and document.owner_id != query.owner_id:
        return False
    if query.date_from or query.date_to:
        if document.doc_date is None:
            return False
        if query.date_from and document.doc_date < query.date_from:
            return False
        if query.date_to and document.doc_date > query.date_to:
            return False
    formats = {normalized_format(value) for value in query.formats}
    if formats and document_format(document.filename) not in formats:
        return False
    text = query.text.casefold()
    return text in document.title.casefold() or text in document.filename.casefold()


def sort_documents(
    items: Iterable[tuple[Document, int]], sort: DocumentSort
) -> list[tuple[Document, int]]:
    """In a library query's order, for stores that sort in Python. Ties go by id, in the same
    direction; undated documents go last either way round."""
    field = sort.lstrip("-")
    descending = sort.startswith("-")

    def key(item: tuple[Document, int]) -> tuple[Any, int]:
        document = item[0]
        value: Any
        if field == "title":
            value = document.title.casefold()
        elif field == "ingested_at":
            value = document.ingested_at
        else:
            value = document.doc_date
        return value, int(document.doc_id)

    listed = list(items)
    if field != "doc_date":
        return sorted(listed, key=key, reverse=descending)
    dated = [item for item in listed if item[0].doc_date is not None]
    undated = [item for item in listed if item[0].doc_date is None]
    return sorted(dated, key=key, reverse=descending) + sorted(
        undated, key=lambda item: int(item[0].doc_id), reverse=descending
    )


def facets_of(documents: Iterable[Document]) -> LibraryFacets:
    """The filter values these documents have, each sorted."""
    listed = list(documents)
    return LibraryFacets(
        collections=sorted({d.collection_id for d in listed}),
        doc_types=sorted({d.doc_type for d in listed}),
        formats=sorted({document_format(d.filename) for d in listed} - {""}),
        access_groups=sorted({group for d in listed for group in d.access_groups}),
        owners=sorted({d.owner_id for d in listed if d.owner_id is not None}),
    )


class DuplicateDocumentError(ValueError):
    """Another stored document already has these bytes, collection, groups and owner."""


class ChunkStore(Protocol):
    """One index's chunks. A document counts as indexed once its chunks are stored: `add` writes
    them all in one transaction, so there is no half-indexed document to find."""

    @property
    def index(self) -> IndexInfo: ...

    async def find_document(self, content_hash: str, meta: DocumentMeta) -> str | None:
        """The id of the document with these bytes, collection, groups and owner, if this index
        holds its chunks: an upload if there is one, else a corpus document."""
        ...

    async def find_upload(self, content_hash: str, meta: DocumentMeta) -> str | None:
        """As `find_document`, but never a corpus document."""
        ...

    async def add(
        self,
        meta: DocumentMeta,
        content_hash: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        *,
        publish: bool = False,
    ) -> Document:
        """Store an upload and its chunks, which get their ids here: the chunk at position i
        becomes `<doc_id>:<i>`. One stored before keeps its tags, and its chunks in this index are
        replaced. The same transaction records that the index has writes to publish, or with
        `publish` publishes them."""
        ...

    async def add_chunks(
        self, doc_id: str, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
    ) -> Document | None:
        """Store this index's chunks of a document that is stored already, upload or corpus
        document, with its tags as they are now: an index build fills a new index this way. The
        chunks of this index are replaced; the document and other indexes are left alone. The
        same transaction records that the index has writes to publish. None, and nothing stored,
        if the document is gone."""
        ...

    async def add_corpus_document(
        self,
        meta: DocumentMeta,
        content_hash: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        *,
        manifest_key: str,
    ) -> Document | None:
        """As `add`, but the corpus document of this collection and key. One stored from other
        bytes or tags is removed from every index in the same transaction. An upload never becomes
        a corpus document, nor the other way round.

        None if this index holds an upload with the same bytes, collection, groups and owner. The
        upload stands in: nothing is stored, and the corpus document is removed as a changed one
        is if it has chunks in this index or was stored from other bytes or tags."""
        ...

    async def corpus_documents(self) -> list[CorpusDocument]:
        """Every corpus document, including those only other indexes hold chunks of."""
        ...

    async def remove_corpus_documents(self, doc_ids: Sequence[str]) -> None:
        """Remove corpus documents from every index, in one transaction that also records that
        each index which held one has writes to publish. Ids of uploads are ignored."""
        ...

    def syncing(self) -> AbstractAsyncContextManager[None]:
        """Held for the length of a corpus sync: another one waits, whichever index it is for."""
        ...

    async def search(
        self,
        query_embedding: Sequence[float],
        n: int,
        filters: SearchFilters | None = None,
        *,
        access: Access,
    ) -> list[DenseHit]:
        """The n nearest chunks that `access` may read and the filters keep. A filter that
        leaves fewer than n chunks returns all of them."""
        ...

    async def get(
        self, chunk_ids: Sequence[str], *, access: Access
    ) -> dict[str, tuple[Chunk, Document]]:
        """The chunks among `chunk_ids` that `access` may read. The ACL is checked here again,
        though the ids come from a search that checked it: defence in depth."""
        ...

    async def all_passages(self) -> list[tuple[Chunk, Document]]:
        """Every chunk with its document, in document then chunk order."""
        ...

    async def matching_ids(self, filters: SearchFilters) -> set[str]: ...

    async def documents(self, *, access: Access) -> list[tuple[Document, int]]:
        """Each document `access` may read with chunks in this index, with its chunk count, by
        title."""
        ...

    async def library_page(
        self, query: DocumentQuery, *, access: Access
    ) -> tuple[list[tuple[Document, int]], int]:
        """One page of the documents `access` may read with chunks in this index that pass the
        query, each with its chunk count, and how many pass it in all."""
        ...

    async def library_facets(self, *, access: Access) -> LibraryFacets:
        """The filter values of the documents `access` may read with chunks in this index."""
        ...

    async def collections(self) -> list[CollectionInfo]:
        """Every collection, by id."""
        ...

    async def document(self, doc_id: str, *, access: Access) -> tuple[Document, int] | None:
        """The document, with its chunk count, if `access` may read it and this index holds it."""
        ...

    async def sections(self, doc_id: str, *, access: Access) -> list[tuple[int, tuple[str, ...]]]:
        """Each of the document's chunks in this index, in order: its number and heading path,
        without its text. Empty if `access` may not read the document or there is none."""
        ...

    async def document_indexes(self, doc_id: str) -> list[str]:
        """The names of every index holding chunks of the document."""
        ...

    async def update_document(self, doc_id: str, changes: DocumentChanges) -> Document:
        """Change an upload's tags, its chunks' copies of them included, in one transaction that
        also records that each index holding it has writes to publish. Raises
        DuplicateDocumentError when the new groups make it another stored upload, and LookupError
        for a corpus document, which only a corpus sync changes."""
        ...

    async def delete_document(self, doc_id: str) -> None:
        """Delete an upload and its chunks in every index, in one transaction that also records
        that each index which held it has writes to publish. A corpus document's id is ignored:
        only a corpus sync removes those."""
        ...

    async def storage_path_in_use(self, storage_path: str) -> bool:
        """Whether any document still names this file."""
        ...

    async def is_corpus_document(self, doc_id: str) -> bool:
        """Whether a corpus sync stored it, rather than an upload."""
        ...

    async def count_chunks(self) -> int: ...

    async def count_documents(self) -> int: ...

    async def count_document_chunks(self, doc_id: str) -> int: ...

    async def publication(self) -> Publication:
        """The last publication: what a saved BM25 index must match to be loaded."""
        ...

    async def publish(self) -> int | None:
        """Move the generation, so that BM25 finds what was written to the index since the last
        publication, whichever process wrote it. Returns the new generation, or None if there
        was nothing to publish."""
        ...

    async def publish_all(self) -> dict[str, int]:
        """As `publish`, for every index with writes to publish, not only this one. The new
        generation of each, by index name."""
        ...

    async def vacuum(self) -> None:
        """Clear out the chunks removed and replaced since the last time, in every index. Until
        then a dense search with no filters may meet them in place of others and return too few.
        Other reads and writes go on meanwhile."""
        ...
