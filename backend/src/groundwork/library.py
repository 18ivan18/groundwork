"""The document library (#44, #45): who may see, download, edit and delete which document.

- Seeing is reading: a document is visible to the groups it is shared with, and to admins, who
  read everything. Anything a user may not see is "not found", never "forbidden", so its id
  reveals nothing.
- Editing and deleting are for the document's owner, or an admin. Groups can be set only to the
  editor's own (or to the owner alone, when none are given).
- Corpus documents change only through their manifests (a corpus sync), so nobody edits or
  deletes them here, admins included: the next sync would undo it.

A change is published, so every API worker rebuilds BM25 and stops returning the old document or
its old groups. A delete also cancels the document's unfinished ingestion and
removes the stored file once no document names it.
"""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from groundwork.domain.models import (
    CollectionInfo,
    Document,
    DocumentChanges,
    DocumentQuery,
    DocumentSort,
    LibraryFacets,
)
from groundwork.domain.users import User
from groundwork.ingestion.jobs import RUNNING, Job, JobQueue
from groundwork.ingestion.uploads import UPLOADS_FOLDER, upload_groups
from groundwork.retrieval.store import ChunkStore

logger = logging.getLogger(__name__)

Sort = DocumentSort


class DocumentNotFoundError(LookupError):
    """No such document, or one this user may not see or change."""


class CorpusDocumentError(PermissionError):
    """Corpus documents change only through their manifests."""

    def __init__(self, title: str) -> None:
        super().__init__(
            f"{title} is a corpus document: it changes only through the corpora, not here."
        )


@dataclass(frozen=True)
class LibraryQuery:
    """A page of the library as a user asks for it: `DocumentQuery`, with `mine` for "only what I
    uploaded"."""

    documents: DocumentQuery = field(default_factory=DocumentQuery)
    mine: bool = False


@dataclass(frozen=True)
class DocumentDetail:
    document: Document
    chunks: int
    indexes: list[str]
    jobs: list[Job]
    can_edit: bool
    can_delete: bool


class LibraryService:
    def __init__(self, store: ChunkStore, jobs: JobQueue, *, data_dir: Path) -> None:
        self._store = store
        self._jobs = jobs
        self._data_dir = data_dir

    async def page(self, user: User, query: LibraryQuery) -> tuple[list[tuple[Document, int]], int]:
        """One page of the documents the user may see, and how many there are in all."""
        documents = query.documents
        if query.mine:
            if documents.owner_id not in (None, user.user_id):
                # Uploaded by someone else and by this user: nothing is both.
                return [], 0
            documents = replace(documents, owner_id=user.user_id)
        return await self._store.library_page(documents, access=user.access)

    async def facets(self, user: User) -> LibraryFacets:
        """The filter values of the documents the user may see, and of no others (rule 8)."""
        return await self._store.library_facets(access=user.access)

    async def collections(self) -> list[CollectionInfo]:
        """Every collection: their names say nothing about which documents exist."""
        return await self._store.collections()

    async def chunk_count(self, doc_id: str) -> int:
        return await self._store.count_document_chunks(doc_id)

    async def _visible(self, user: User, doc_id: str) -> tuple[Document, int]:
        found = await self._store.document(doc_id, access=user.access)
        if found is None:
            raise DocumentNotFoundError(doc_id)
        return found

    @staticmethod
    def _may_change(user: User, document: Document) -> bool:
        return user.is_admin or (
            document.owner_id is not None and document.owner_id == user.user_id
        )

    async def detail(self, user: User, doc_id: str) -> DocumentDetail:
        document, chunks = await self._visible(user, doc_id)
        may_change = self._may_change(user, document) and not (
            await self._store.is_corpus_document(doc_id)
        )
        return DocumentDetail(
            document=document,
            chunks=chunks,
            indexes=await self._store.document_indexes(doc_id),
            jobs=await self._jobs.list(doc_id=doc_id, limit=20),
            can_edit=may_change,
            can_delete=may_change,
        )

    async def file(self, user: User, doc_id: str) -> tuple[Path, Document]:
        """The stored original. DocumentNotFoundError when it was not kept or is gone."""
        document, _ = await self._visible(user, doc_id)
        if document.storage_path is None:
            raise DocumentNotFoundError(doc_id)
        root = self._data_dir.resolve()
        path = (root / document.storage_path).resolve()
        # storage_path is written by this code, but a path out of DATA_DIR is never served.
        if not path.is_relative_to(root) or not await asyncio.to_thread(path.is_file):
            raise DocumentNotFoundError(doc_id)
        return path, document

    async def update(self, user: User, doc_id: str, changes: DocumentChanges) -> Document:
        """Raises ForbiddenGroupsError for a group the editor is not in, CorpusDocumentError for a
        corpus document, and DuplicateDocumentError when the new groups would make it a copy of
        another document."""
        document, _ = await self._visible(user, doc_id)
        if not self._may_change(user, document):
            raise DocumentNotFoundError(doc_id)
        if await self._store.is_corpus_document(doc_id):
            raise CorpusDocumentError(document.title)
        if changes.access_groups is not None:
            changes = replace(
                changes,
                access_groups=upload_groups(
                    user, changes.access_groups, kept=document.access_groups
                ),
            )
        updated = await self._store.update_document(doc_id, changes)
        await self._store.publish_all()
        return updated

    async def delete(self, user: User, doc_ids: Sequence[str]) -> tuple[list[str], list[str]]:
        """Delete what the user may; returns (deleted, not found). Raises CorpusDocumentError
        before deleting anything if one is a corpus document."""
        targets: list[Document] = []
        missing: list[str] = []
        for doc_id in dict.fromkeys(doc_ids):
            try:
                document, _ = await self._visible(user, doc_id)
            except DocumentNotFoundError:
                missing.append(doc_id)
                continue
            if not self._may_change(user, document):
                missing.append(doc_id)
            elif await self._store.is_corpus_document(doc_id):
                raise CorpusDocumentError(document.title)
            else:
                targets.append(document)
        for document in targets:
            await self._cancel_ingestion(document)
            await self._store.delete_document(document.doc_id)
            await self._remove_file(document)
        if targets:
            await self._store.publish_all()
        return [document.doc_id for document in targets], missing

    async def _cancel_ingestion(self, document: Document) -> None:
        """Unfinished jobs for the same file and owner: re-ingesting it must not bring it back."""
        active = await self._jobs.list(
            owner_id=document.owner_id, statuses=("queued", *RUNNING), limit=10_000
        )
        for job in active:
            if job.payload.get("path") == document.storage_path:
                await self._jobs.cancel(job.job_id)

    async def _remove_file(self, document: Document) -> None:
        path = document.storage_path
        # Only uploads: the corpora under raw/ are the repository's files.
        if path is None or not path.startswith(f"{UPLOADS_FOLDER}/"):
            return
        if not await self._store.storage_path_in_use(path):
            (self._data_dir / path).unlink(missing_ok=True)
            logger.info("Removed %s", path)
