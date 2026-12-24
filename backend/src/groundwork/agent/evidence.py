"""What an agent run may cite: every passage a tool returned, numbered once for the whole run.

The numbers are ours, not the model's: a passage keeps the number it got first, and the final
answer's citations are checked against them by the same validator as a plain answer's.
"""

from dataclasses import dataclass

from groundwork.domain.models import ScoredPassage
from groundwork.qa.citations import validate
from groundwork.qa.prompt import INSUFFICIENT_EVIDENCE
from groundwork.qa.service import Refusal, Source


class Evidence:
    def __init__(self) -> None:
        self._numbers: dict[str, int] = {}
        self._passages: list[ScoredPassage] = []

    def add(self, passage: ScoredPassage) -> int:
        """The passage's number, from 1; the one it has when a tool returned it before."""
        chunk_id = passage.chunk.chunk_id
        if chunk_id not in self._numbers:
            self._passages.append(passage)
            self._numbers[chunk_id] = len(self._passages)
        return self._numbers[chunk_id]

    @property
    def passages(self) -> tuple[ScoredPassage, ...]:
        return tuple(self._passages)

    def describe(self) -> list[str]:
        """One line per passage, for the working state: its number, id and document."""
        return [
            f"[{number}] {passage.chunk.chunk_id}: {passage.document.title}"
            for number, passage in enumerate(self._passages, start=1)
        ]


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
    numbered = evidence.passages
    checked = validate(reply, len(numbered))
    if not checked.cited_ids_in_order and not (uncited_allowed and checked.text):
        return CheckedReply("", (), "no_citations")
    sources = tuple(
        Source(new, numbered[old - 1])
        for new, old in enumerate(checked.cited_ids_in_order, start=1)
    )
    return CheckedReply(checked.text, sources)
