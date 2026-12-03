from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from run_eval import DocumentKeys
from run_followup_eval import (
    FOLLOWUPS,
    FollowUp,
    Outcome,
    Ranks,
    as_question,
    keyword_hits,
    load_followups,
    ranks,
    recall_at,
    report,
)

from groundwork.domain.models import Chunk, Document, DocumentMeta, ScoredPassage
from groundwork.ingestion.corpus import CorpusEntry
from groundwork.qa.rewrite import Turn

FILES = {"policy-2026": "policy-2026.md", "policy-2024": "policy-2024.md", "other": "other.md"}
KEYS = DocumentKeys(
    [
        CorpusEntry(
            Path(filename),
            key,
            DocumentMeta(
                title="t", collection_id="nw", doc_type="md", doc_date=None, filename=filename
            ),
        )
        for key, filename in FILES.items()
    ]
)

ITEM = FollowUp(
    id="fu-x",
    collection="nw",
    history=(Turn("user", "How long do I have?"), Turn("assistant", "30 days [1].")),
    question="And for meals?",
    documents=("policy-2026",),
    evidence=("€55 per day",),
    keywords=("meal", "per day|daily"),
)


def passage(text: str, key: str) -> ScoredPassage:
    document = Document(
        title="t",
        collection_id="nw",
        doc_type="md",
        doc_date=date(2026, 1, 1),
        filename=FILES[key],
        doc_id=key,
        ingested_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    return ScoredPassage(Chunk(f"{key}:0", key, text, (), None, 0, 1), document, 1, 1, 0.1, 0.5)


def test_ranks_finds_the_first_passage_of_the_document_and_the_first_with_evidence() -> None:
    passages = [
        passage("Meals: up to €55 per day.", "other"),
        passage("Submit claims within 30 days.", "policy-2026"),
        passage("You can claim up to €55 per\nday for meals.", "policy-2026"),
    ]

    found = ranks(passages, ITEM, KEYS)

    assert found.document == 2
    # Whitespace in the passage is collapsed before matching, as in the retrieval eval.
    assert found.evidence == 3


def test_ranks_are_none_when_nothing_matches() -> None:
    found = ranks([passage("Something else.", "other")], ITEM, KEYS)

    assert found.document is None
    assert found.evidence is None


def test_recall_at_counts_ranks_within_k() -> None:
    assert recall_at([1, 4, None, 2], 1) == 0.25
    assert recall_at([1, 4, None, 2], 3) == 0.5
    assert recall_at([1, 4, None, 2], 6) == 0.75
    assert recall_at([], 6) == 0.0


def test_keyword_hits_are_case_insensitive_patterns() -> None:
    assert keyword_hits("How much can I claim for MEALS daily?", ITEM.keywords) == 2
    assert keyword_hits("And for meals?", ITEM.keywords) == 1


def test_an_item_becomes_a_question_for_validation() -> None:
    question = as_question(ITEM)

    assert question.id == "fu-x"
    assert question.documents == ("policy-2026",)
    assert question.evidence == ("€55 per day",)


def test_the_follow_up_set_has_ten_items_with_history() -> None:
    items = load_followups(FOLLOWUPS)

    assert len(items) == 10
    assert len({item.collection for item in items}) >= 3
    assert all(item.history and item.history[-1].role == "assistant" for item in items)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    line = FOLLOWUPS.read_text().splitlines()[0]
    path = tmp_path / "f.jsonl"
    path.write_text(f"{line}\n{line}\n")

    with pytest.raises(ValueError, match="twice"):
        load_followups(path)


def test_report_compares_raw_and_rewritten_recall() -> None:
    outcomes = [
        Outcome(ITEM, "How much can I claim for meals per day?", Ranks(None, None), Ranks(1, 1)),
        Outcome(ITEM, "And for meals?", Ranks(2, 5), Ranks(2, 5)),
    ]

    text = report(outcomes, header="Model `m`.", k_values=(1, 6))

    assert "| Raw follow-up | 0/2 | 1/2 | 0/2 | 1/2 |" in text
    assert "| Rewritten | 1/2 | 2/2 | 1/2 | 2/2 |" in text
    assert "How much can I claim for meals per day?" in text
    assert "Model `m`." in text
    # The second rewrite is the follow-up itself: the report says it was unchanged.
    assert "(unchanged)" in text
