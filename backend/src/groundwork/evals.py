"""The evaluation's files, as the lab reads them (M7): scored runs, judged claims and the labels a
person gave them.

The scripts in eval/ write the files and stay the source of truth; the lab only reads them, from
EVAL_DIR. Labels go the other way: the lab stores them in `eval_labels`, and
`eval/run_judge.py labels` exports them to eval/judge_labels.jsonl, which is what the calibration
reads. A missing directory is an evaluation that was never run: nothing to show.
"""

import hashlib
import json
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from groundwork.db.pool import Pool

Verdict = Literal["supported", "partial", "unsupported"]
VERDICTS: tuple[Verdict, ...] = get_args(Verdict)

# The handoff's taxonomy (section 6, M7): every wrong answer gets one, by hand.
FailureLabel = Literal[
    "corpus_missing",
    "bad_chunking",
    "retrieval_miss",
    "reranking_miss",
    "context_noise",
    "generation_error",
    "unfaithful_claim",
    "bad_citation",
    "failed_to_abstain",
]
FAILURE_LABELS: tuple[FailureLabel, ...] = get_args(FailureLabel)

LabelKind = Literal["claim", "failure"]

# How many claims a person labels before the judge's numbers may be used.
CALIBRATION_CLAIMS = 30


@dataclass(frozen=True)
class CitedPassage:
    id: int
    title: str
    section: str
    text: str


@dataclass(frozen=True)
class JudgedClaim:
    """One claim of one answer, with the judge's verdict on it."""

    run: str
    question_id: str
    question: str
    claim: str
    citations: tuple[int, ...]
    passages: tuple[CitedPassage, ...]
    label: Verdict
    reason: str
    # The cited passages the judge says support the claim.
    supporting: tuple[int, ...]

    @property
    def key(self) -> tuple[str, str, str]:
        """What a person's label is stored under."""
        return self.run, self.question_id, self.claim


def _to_label(claims: Iterable[JudgedClaim]) -> list[JudgedClaim]:
    """What a person can label: claims that cite something (the others need no judge), and each
    once, even where an answer states it twice."""
    first: dict[tuple[str, str, str], JudgedClaim] = {}
    for claim in claims:
        if claim.citations:
            first.setdefault(claim.key, claim)
    return list(first.values())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def judged_claims(path: Path) -> list[JudgedClaim]:
    """Every claim in a judge run (eval/judge_runs/<run>.jsonl). The newest record of a question
    counts."""
    latest = {r["id"]: r for r in read_jsonl(path) if r["type"] == "judged"}
    return [
        JudgedClaim(
            run=path.stem,
            question_id=record["id"],
            question=record["question"],
            claim=claim["claim"],
            citations=tuple(claim["citations"]),
            passages=tuple(
                CitedPassage(p["id"], p["title"], p["section"], p["text"])
                for p in record["passages"]
                if p["id"] in claim["citations"]
            ),
            label=claim["label"],
            reason=claim["reason"],
            supporting=tuple(claim["supporting"]),
        )
        for record in latest.values()
        for claim in record["claims"]
    ]


def _order(claim: JudgedClaim) -> str:
    key = json.dumps([claim.run, claim.question_id, claim.claim])
    return hashlib.sha256(key.encode()).hexdigest()


def calibration_sample(
    claims: Iterable[JudgedClaim],
    size: int = CALIBRATION_CLAIMS,
    labelled: Collection[tuple[str, str, str]] = (),
) -> list[JudgedClaim]:
    """The claims a person labels, the same ones every time for the same judge runs. A new run may
    change the ones still to label, but the `labelled` ones stay, so no work leaves the queue.

    Up to half are ones the judge did not call supported: they are rare, and a sample without
    them would say nothing about whether the judge catches a bad claim. The order does not tell
    which are which, so it can't bias the label."""
    ordered = sorted(_to_label(claims), key=_order)
    kept = [c for c in ordered if c.key in labelled]
    rest = [c for c in ordered if c.key not in labelled]
    room = max(0, size - len(kept))
    wanted = max(0, size // 2 - sum(c.label != "supported" for c in kept))
    doubtful = [c for c in rest if c.label != "supported"][: min(room, wanted)]
    supported = [c for c in rest if c.label == "supported"][: room - len(doubtful)]
    return sorted([*kept, *doubtful, *supported], key=_order)


@dataclass(frozen=True)
class Label:
    kind: LabelKind
    run: str
    question_id: str
    # Empty for a failure: its label is about the whole answer.
    claim: str
    label: str
    note: str
    labelled_by: str

    @property
    def key(self) -> tuple[str, str, str]:
        return self.run, self.question_id, self.claim


class LabelStore:
    """`eval_labels`. One label per claim or failure: a new one replaces the old."""

    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def save(self, label: Label) -> None:
        async with self._pool.connection() as connection, connection.transaction():
            # Two saves of one item at once must not leave two labels.
            await connection.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (json.dumps([label.kind, *label.key]),),
            )
            await connection.execute(
                "DELETE FROM eval_labels WHERE kind = %s AND run_id = %s AND question_id = %s "
                "AND coalesce(claim, '') = %s",
                (label.kind, *label.key),
            )
            await connection.execute(
                "INSERT INTO eval_labels (kind, run_id, question_id, claim, label, note, "
                "labelled_by) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (label.kind, *label.key, label.label, label.note, label.labelled_by),
            )

    async def all(self, kind: LabelKind) -> list[Label]:
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT run_id, question_id, coalesce(claim, ''), label, coalesce(note, ''), "
                "coalesce(labelled_by, '') FROM eval_labels WHERE kind = %s ORDER BY id",
                (kind,),
            )
            rows = await cursor.fetchall()
        return [Label(kind, *row) for row in rows]


@dataclass(frozen=True)
class Agreement:
    """The judge against a person, on the claims both labelled."""

    total: int
    agreed: int
    # (the person's label, the judge's label) -> how many claims.
    confusion: dict[tuple[str, str], int]

    @property
    def share(self) -> float | None:
        return self.agreed / self.total if self.total else None

    @property
    def kappa(self) -> float | None:
        """Cohen's kappa: agreement beyond what the two label mixes give by chance. None when
        both used one label only, where chance agreement is already 1."""
        if not self.total:
            return None
        chance = sum(
            sum(n for (person, _), n in self.confusion.items() if person == label)
            * sum(n for (_, judge), n in self.confusion.items() if judge == label)
            for label in VERDICTS
        ) / (self.total**2)
        return None if chance == 1 else (self.agreed / self.total - chance) / (1 - chance)


def agreement(claims: Iterable[JudgedClaim], labels: Sequence[Label]) -> Agreement:
    by_key = {label.key: label.label for label in labels if label.kind == "claim"}
    confusion: dict[tuple[str, str], int] = {}
    for claim in _to_label(claims):
        person = by_key.get(claim.key)
        if person is not None:
            pair = (person, claim.label)
            confusion[pair] = confusion.get(pair, 0) + 1
    total = sum(confusion.values())
    agreed = sum(n for (person, judge), n in confusion.items() if person == judge)
    return Agreement(total, agreed, confusion)
