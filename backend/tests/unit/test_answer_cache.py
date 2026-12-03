from datetime import date
from typing import Any

import pytest

from groundwork.domain.models import SearchFilters
from groundwork.qa.cache import cache_key, normalise_question

BASE: dict[str, Any] = {
    "groups": ["everyone", "finance"],
    "question": "What is the travel allowance?",
    "index_id": 1,
    "generation": 7,
    "prompt_version": "answer/v4",
    "model": "llama-3.3-70b",
    "filters": None,
    "top_k": 6,
}


def key(**changes: Any) -> str:
    return cache_key(**(BASE | changes))


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is the travel allowance?", "what is the travel allowance"),
        ("  what IS the   travel\tallowance ?? ", "what is the travel allowance"),
        ("What is the travel allowance.", "what is the travel allowance"),
        ("R&D in 2026?", "r&d in 2026"),
        ("Is it 3.5%?", "is it 3.5%"),
    ],
)
def test_normalise_question_folds_case_whitespace_and_trailing_punctuation(
    question: str, expected: str
) -> None:
    assert normalise_question(question) == expected


def test_key_is_a_sha256_hex_digest() -> None:
    value = key()
    assert len(value) == 64
    assert int(value, 16) >= 0


def test_key_is_equal_for_trivially_different_spellings() -> None:
    assert key(question="  what is the TRAVEL allowance ") == key()


def test_key_ignores_group_order_and_duplicates() -> None:
    assert key(groups=["finance", "everyone", "finance"]) == key()


def test_alice_cannot_get_hanas_cached_answer() -> None:
    # Different groups see different documents, so they must never share an answer.
    alice = key(groups=["everyone", "engineering"])
    hana = key(groups=["everyone", "hr"])
    assert alice != hana


def test_group_names_cannot_run_together() -> None:
    assert key(groups=["ab", "c"]) != key(groups=["a", "bc"])


def test_publishing_the_index_invalidates_the_key() -> None:
    assert key(generation=8) != key()


@pytest.mark.parametrize(
    "change",
    [
        {"index_id": 2},
        {"prompt_version": "answer/v5"},
        {"model": "qwen3-32b"},
        {"question": "What is the meal allowance?"},
        {"top_k": 10},
        {"filters": SearchFilters(collections=("sec-10k",))},
    ],
)
def test_every_part_is_in_the_key(change: dict[str, Any]) -> None:
    assert key(**change) != key()


def test_questions_differing_only_in_a_year_do_not_share_a_key() -> None:
    assert key(question="R&D in 2001") != key(question="R&D in 2026")


def test_questions_differing_only_in_a_number_do_not_share_a_key() -> None:
    assert key(question="Is the limit 3.5%?") != key(question="Is the limit 35%?")


FILTERS = SearchFilters(
    collections=("sec-10k", "engineering"),
    doc_types=("runbook", "10-K"),
    date_from=date(2024, 1, 1),
    date_to=date(2024, 12, 31),
    metadata={"ticker": "ACME", "year": "2024"},
)


@pytest.mark.parametrize(
    "other",
    [
        SearchFilters(collections=("sec-10k",)),
        SearchFilters(doc_types=("runbook",)),
        SearchFilters(date_from=date(2024, 1, 1)),
        SearchFilters(date_to=date(2024, 1, 1)),
        SearchFilters(metadata={"ticker": "ACME"}),
        SearchFilters(metadata={"ticker": "OTHER"}),
    ],
)
def test_different_filters_do_not_share_a_key(other: SearchFilters) -> None:
    assert key(filters=other) != key(filters=FILTERS)
    assert key(filters=other) != key()


def test_the_same_filters_in_another_order_share_a_key() -> None:
    reordered = SearchFilters(
        collections=("engineering", "sec-10k"),
        doc_types=("10-K", "runbook"),
        date_from=date(2024, 1, 1),
        date_to=date(2024, 12, 31),
        metadata={"year": "2024", "ticker": "ACME"},
    )
    assert key(filters=reordered) == key(filters=FILTERS)


def test_empty_filters_are_no_filters() -> None:
    assert key(filters=SearchFilters()) == key()
