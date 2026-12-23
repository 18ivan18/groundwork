"""Deterministic answer metrics (M7): context precision and recall from the evidence patterns, what
counts as a right outcome for each question type, and a first guess at why an answer failed."""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from run_eval import DocumentKey, Question, normalize, targets

from groundwork.evals import FailureLabel

Record = Mapping[str, Any]
Keys = Callable[[Any], DocumentKey]


def relevant_ranks(passages: Sequence[Record], question: Question, keys: Keys) -> list[int]:
    """Ranks, from 1, of the passages from the question's documents that hold any of its
    evidence."""
    wanted = targets(question)
    return [
        rank
        for rank, passage in enumerate(passages, start=1)
        if keys(passage) in wanted
        and any(re.search(p, normalize(passage["text"])) for p in question.evidence)
    ]


def context_precision(passages: Sequence[Record], question: Question, keys: Keys) -> float:
    """Average precision of the passages the model was given: the mean, over the ranks holding
    evidence, of the share of passages so far that hold evidence. 1 when all of it comes first,
    0 when there is none. A lower bound: a passage that helps without matching a pattern counts as
    noise."""
    ranks = relevant_ranks(passages, question, keys)
    return sum(n / rank for n, rank in enumerate(ranks, start=1)) / len(ranks) if ranks else 0.0


def context_recall(passages: Sequence[Record], question: Question, keys: Keys) -> float:
    """The share of the question's evidence patterns found in the passages the model was given."""
    wanted = targets(question)
    texts = [normalize(p["text"]) for p in passages if keys(p) in wanted]
    found = sum(any(re.search(p, text) for text in texts) for p in question.evidence)
    return found / len(question.evidence)


def leaked(record: Record, question: Question, keys: Keys) -> bool:
    """For a restricted question: a passage of its documents reached the user."""
    wanted = targets(question)
    return any(keys(p) in wanted for p in [*record["retrieved"], *record["sources"]])


def suggest_failure(
    question: Question,
    record: Record,
    keys: Keys,
    *,
    correct: bool,
    evidence_cited: bool | None,
    unfaithful: bool,
) -> FailureLabel | None:
    """Where to start reading a failed answer, or None if nothing is wrong with it. A person
    decides the label: this can't tell a retrieval miss from a re-ranking miss, bad chunking or a
    gap in the corpus, nor context noise from a generation error."""
    if not correct:
        if question.type == "restricted" or not question.answerable:
            return "failed_to_abstain"
        if context_recall(record["retrieved"], question, keys) < 1:
            return "retrieval_miss"
        return "generation_error"
    if unfaithful:
        return "unfaithful_claim"
    if question.type != "restricted" and question.answerable and evidence_cited is False:
        return "bad_citation"
    return None
