"""Core domain types, independent of the API and storage layers."""

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal

# Every user is in this group, so its documents are readable by all.
EVERYONE = "everyone"


# Keyword-only, so Document can add required fields after the defaults here.
@dataclass(frozen=True, kw_only=True)
class DocumentMeta:
    """What is known about a file before ingestion.

    `doc_type` is free text ("10-K", "runbook", "novel"), set by the collection's manifest or the
    uploader. `metadata` holds what only some collections have, such as a filing's ticker, as
    strings so a search can filter on them by equality.
    """

    title: str
    collection_id: str
    doc_type: str
    doc_date: date | None
    filename: str
    metadata: Mapping[str, str] = field(default_factory=dict)
    access_groups: tuple[str, ...] = (EVERYONE,)
    owner_id: str | None = None
    # The original file, relative to DATA_DIR, for download. None when it was not kept.
    storage_path: str | None = None


@dataclass(frozen=True, kw_only=True)
class Document(DocumentMeta):
    """A stored file. `doc_id` is the store's id for it; the same bytes stored in two collections,
    or for two sets of groups, are two documents."""

    doc_id: str
    ingested_at: datetime


# A file's suffix after its last dot, lowercase. pgvector_store.py computes the same in SQL.
_SUFFIX = re.compile(r"\.([^./]+)$")
# Suffixes that name the same format as another.
_FORMAT_ALIASES = {"htm": "html"}


def normalized_format(value: str) -> str:
    """A format as the library names it: lowercase, without a dot, `htm` as `html`."""
    value = value.strip().lower().lstrip(".")
    return _FORMAT_ALIASES.get(value, value)


def document_format(filename: str) -> str:
    """The file's format from its name, such as `md` or `html`; empty without a suffix."""
    found = _SUFFIX.search(filename)
    return normalized_format(found.group(1)) if found else ""


DocumentSort = Literal["title", "-title", "ingested_at", "-ingested_at", "doc_date", "-doc_date"]


@dataclass(frozen=True)
class DocumentQuery:
    """One page of the library. An empty tuple or None places no limit on that field."""

    collections: tuple[str, ...] = ()
    doc_types: tuple[str, ...] = ()
    # Documents shared with any of these groups.
    access_groups: tuple[str, ...] = ()
    # Documents this user uploaded.
    owner_id: str | None = None
    # Inclusive. A document without a date never matches a date range.
    date_from: date | None = None
    date_to: date | None = None
    # As `document_format` gives them.
    formats: tuple[str, ...] = ()
    # Case-insensitive, anywhere in the title or file name.
    text: str = ""
    # Undated documents sort last either way round; ties go by id.
    sort: DocumentSort = "title"
    offset: int = 0
    limit: int = 500


@dataclass(frozen=True)
class LibraryFacets:
    """The values the library's filters offer, each sorted, from the documents one user may
    read only: a value that only other documents have would tell that they exist."""

    collections: list[str]
    doc_types: list[str]
    formats: list[str]
    access_groups: list[str]
    owners: list[str]


@dataclass(frozen=True)
class CollectionInfo:
    id: str
    name: str
    description: str | None
    # Holds corpus documents, which change only through the corpora (D30).
    protected: bool


@dataclass(frozen=True)
class DocumentChanges:
    """An edit to a stored document's tags. None leaves a field as it is."""

    title: str | None = None
    doc_type: str | None = None
    doc_date: date | None = None
    access_groups: tuple[str, ...] | None = None


def content_hash(raw: bytes) -> str:
    """The sha256 of a file's bytes, so a file uploaded twice is indexed once."""
    return hashlib.sha256(raw).hexdigest()


def make_chunk_id(doc_id: str, position: int) -> str:
    """A chunk's id within its index: its document's id and its position in the document."""
    return f"{doc_id}:{position}"


def parse_chunk_id(chunk_id: str) -> tuple[str, int]:
    doc_id, _, position = chunk_id.rpartition(":")
    return doc_id, int(position)


@dataclass(frozen=True)
class SearchFilters:
    """Restricts a search. An empty tuple means no restriction on that field."""

    collections: tuple[str, ...] = ()
    doc_types: tuple[str, ...] = ()
    # Inclusive. A document without a date never matches a date range.
    date_from: date | None = None
    date_to: date | None = None
    # Every key must have exactly this value in the document's metadata.
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Access:
    """Which documents a search may return: those sharing at least one access group with
    `groups`. Every read path takes one, so a caller cannot forget it. `UNRESTRICTED` (no groups
    to check) is for the evaluation and command-line scripts; a request always carries its
    user's groups."""

    groups: frozenset[str] | None

    @classmethod
    def of(cls, groups: Iterable[str]) -> "Access":
        return cls(frozenset(groups))

    def allows(self, document_groups: Iterable[str]) -> bool:
        return self.groups is None or not self.groups.isdisjoint(document_groups)


UNRESTRICTED = Access(None)


@dataclass(frozen=True)
class Chunk:
    """A passage of a document. `char_start` and `char_end` index the loaded document text."""

    chunk_id: str
    doc_id: str
    text: str
    # The headings the chunk sits under, outermost first. Empty when it is under none.
    section_path: tuple[str, ...]
    page: int | None
    char_start: int
    char_end: int
    # The semantic chunker's cosine distance between the sentences either side of the cut that
    # started this chunk. None for window chunks, a section's first chunk, and a chunk split off
    # an oversized one by size alone.
    cut_distance: float | None = None
    # What the index's contextualizer put before the chunk for indexing (`chunks.context`): what
    # is embedded and searched is `indexed_text(chunk)`; what is cited stays `text`. None for no
    # context.
    context: str | None = None
    # The chunk's text in the embedder's tokens, when it was counted.
    token_count: int | None = None


def chunk_header(chunk: Chunk, document: Document) -> str:
    """The document's title and the chunk's headings: "AAPL 10-K 2025 · Item 7"."""
    return " · ".join((document.title, *chunk.section_path))


def indexed_text(chunk: Chunk) -> str:
    """The text embedded and indexed for BM25, which is not the text shown to users: the chunk's
    context on its own line, then its text.

    Filings say "the Company", so without the header context a chunk has no link to the company
    that a question names, and the same passage from three filings looks alike to both
    retrievers.
    """
    return chunk.text if chunk.context is None else f"{chunk.context}\n{chunk.text}"


def section_label(chunk: Chunk) -> str | None:
    """The heading path as one line, such as "Install > Linux", or None under no heading."""
    return " > ".join(chunk.section_path) or None


@dataclass(frozen=True)
class ScoredPassage:
    """A retrieved chunk. Ranks start at 1; None means that retriever did not return it, or that
    the passage was not re-ranked."""

    chunk: Chunk
    document: Document
    dense_rank: int | None
    sparse_rank: int | None
    rrf_score: float
    dense_similarity: float | None
    rerank_rank: int | None = None
    # Raw cross-encoder output: comparable only within one search, not across questions or models.
    rerank_score: float | None = None
