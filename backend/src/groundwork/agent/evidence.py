"""What an agent run may cite: every passage a tool returned, numbered once for the whole run.

The numbers are ours, not the model's: a passage keeps the number it got first, and the final
answer's citations are checked against them by the same validator as a plain answer's.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

from groundwork.domain.models import Access, Chunk, Document, ScoredPassage
from groundwork.qa.citations import ValidatedAnswer, validate
from groundwork.qa.prompt import INSUFFICIENT_EVIDENCE
from groundwork.qa.service import Refusal, Source
from groundwork.retrieval.store import ChunkStore


@dataclass(frozen=True)
class PassageRef:
    """A numbered passage without its text, as a paused run keeps it. A chunk id can come to name
    other text once a document is replaced or another index is activated, so the hash says whether
    it still names this passage."""

    chunk_id: str
    text_sha256: str


def _ref(passage: ScoredPassage) -> PassageRef:
    text = passage.chunk.text
    return PassageRef(passage.chunk.chunk_id, hashlib.sha256(text.encode()).hexdigest())


class Evidence:
    def __init__(self) -> None:
        self._numbers: dict[str, int] = {}
        self._refs: list[PassageRef] = []
        # None: a restored passage that the user can no longer read.
        self._passages: list[ScoredPassage | None] = []

    @classmethod
    async def restore(
        cls, refs: Sequence[PassageRef], store: ChunkStore, *, access: Access
    ) -> "Evidence":
        """The passages behind `refs`, read again with the user's access as it is now. One that
        was deleted, changed or taken from the user keeps its number and can't be cited."""
        found = await store.get([ref.chunk_id for ref in refs], access=access) if refs else {}
        evidence = cls()
        for ref in refs:
            passage = None
            if ref.chunk_id in found:
                candidate = unranked(*found[ref.chunk_id])
                passage = candidate if _ref(candidate) == ref else None
            evidence._append(ref, passage)
        return evidence

    def _append(self, ref: PassageRef, passage: ScoredPassage | None) -> None:
        self._refs.append(ref)
        self._passages.append(passage)
        if passage is not None:
            self._numbers[ref.chunk_id] = len(self._refs)

    def add(self, passage: ScoredPassage) -> int:
        """The passage's number, from 1; the one it has when a tool returned it before."""
        chunk_id = passage.chunk.chunk_id
        if chunk_id not in self._numbers:
            self._append(_ref(passage), passage)
        return self._numbers[chunk_id]

    def get(self, number: int) -> ScoredPassage | None:
        return self._passages[number - 1] if 1 <= number <= len(self._passages) else None

    @property
    def refs(self) -> tuple[PassageRef, ...]:
        return tuple(self._refs)

    @property
    def passages(self) -> tuple[ScoredPassage, ...]:
        """Those the user can read."""
        return tuple(passage for passage in self._passages if passage is not None)

    def describe(self) -> list[str]:
        """One line per passage, for the working state: its number, id and document."""
        return [
            f"[{number}] {passage.chunk.chunk_id}: {passage.document.title}"
            for number, passage in enumerate(self._passages, start=1)
            if passage is not None
        ]

    def check(self, reply: str) -> ValidatedAnswer:
        gone = [n for n, passage in enumerate(self._passages, start=1) if passage is None]
        return validate(reply, len(self._passages), unreadable=gone)


def unranked(chunk: Chunk, document: Document) -> ScoredPassage:
    """A passage read by its id, not found by a search."""
    return ScoredPassage(
        chunk=chunk,
        document=document,
        dense_rank=None,
        sparse_rank=None,
        rrf_score=0.0,
        dense_similarity=None,
    )


@dataclass(frozen=True)
class CheckedReply:
    """The model's last message once checked: `text` cites `sources` 1..n, or is empty with a
    refusal."""

    text: str
    sources: tuple[Source, ...]
    refusal: Refusal | None = None


def check_reply(reply: str, evidence: Evidence, *, uncited_allowed: bool) -> CheckedReply:
    """Citations of passages no tool returned are dropped and the rest renumbered. A reply left
    with none is discarded, unless `uncited_allowed`: a ticket draft or a list of documents has
    no passage to cite."""
    if INSUFFICIENT_EVIDENCE in reply:
        return CheckedReply("", (), "model")
    checked = evidence.check(reply)
    if not checked.cited_ids_in_order and not (uncited_allowed and checked.text):
        return CheckedReply("", (), "no_citations")
    sources = tuple(
        Source(new, passage)
        for new, old in enumerate(checked.cited_ids_in_order, start=1)
        if (passage := evidence.get(old)) is not None
    )
    return CheckedReply(checked.text, sources)
