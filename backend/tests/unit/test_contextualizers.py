"""Contextualizers: what is prepended to a chunk for indexing, and the embedder's token budget."""

from datetime import UTC, datetime

import pytest

from groundwork.domain.models import Chunk, Document
from groundwork.ingestion.contextualizers import (
    ContextBudgetError,
    ContextCost,
    build_contextualizer,
    check_budget,
    indexed_text,
)
from groundwork.ingestion.structure.base import Section
from groundwork.retrieval.embedder import FakeEmbedder

TEXT = (
    "Credential rotation\n"
    "Staging credentials are rotated every 90 days by the platform team.\n"
    "Escalation\n"
    "Page the on-call engineer when a rotation fails twice."
)
SECTIONS = [
    Section(("Credential rotation",), 0, 89),
    Section(("Escalation",), 89, len(TEXT)),
]
DOCUMENT = Document(
    title="Runbook: rotate staging credentials",
    collection_id="northwind",
    doc_type="runbook",
    doc_date=None,
    filename="runbook.md",
    doc_id="doc-1",
    ingested_at=datetime(2026, 12, 1, tzinfo=UTC),
)


def chunk(position: int, start: int, end: int, path: tuple[str, ...]) -> Chunk:
    return Chunk(f"doc-1:{position}", "doc-1", TEXT[start:end], path, None, start, end)


CHUNKS = [
    chunk(0, 20, 89, ("Credential rotation",)),
    chunk(1, 100, len(TEXT), ("Escalation",)),
]


async def test_none_adds_no_context() -> None:
    contextualizer = build_contextualizer("none", {})

    contexts = await contextualizer.contextualize(DOCUMENT, TEXT, SECTIONS, CHUNKS)

    assert contexts == [None, None]
    assert contextualizer.name == "none"
    assert contextualizer.params == {}
    assert contextualizer.cost == ContextCost()


async def test_header_is_the_title_and_heading_path() -> None:
    contextualizer = build_contextualizer("header", {})

    contexts = await contextualizer.contextualize(DOCUMENT, TEXT, SECTIONS, CHUNKS)

    assert contexts == [
        "Runbook: rotate staging credentials · Credential rotation",
        "Runbook: rotate staging credentials · Escalation",
    ]
    assert contextualizer.cost == ContextCost()


def test_unknown_names_and_params_are_refused() -> None:
    with pytest.raises(ValueError, match="contextualizer"):
        build_contextualizer("summary", {})
    with pytest.raises(ValueError, match="colour"):
        build_contextualizer("header", {"colour": "blue"})


def test_indexed_text_puts_the_context_on_its_own_line_before_the_chunk() -> None:
    assert indexed_text("Runbook · Escalation", "Page the on-call.") == (
        "Runbook · Escalation\nPage the on-call."
    )
    assert indexed_text(None, "Page the on-call.") == "Page the on-call."


def test_context_and_chunk_within_the_embedder_limit_pass_the_budget() -> None:
    counter = FakeEmbedder()  # one token per word
    chunk_text = " ".join(["word"] * 400)

    check_budget("Runbook · Escalation", chunk_text, counter, limit=512)
    check_budget(None, " ".join(["word"] * 512), counter, limit=512)


def test_text_over_the_embedder_limit_raises() -> None:
    counter = FakeEmbedder()

    with pytest.raises(ContextBudgetError, match="513 tokens"):
        check_budget("one", " ".join(["word"] * 512), counter, limit=512)
