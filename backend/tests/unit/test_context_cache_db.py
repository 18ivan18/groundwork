"""The LLM contextualizer's cache on Postgres (`chunk_contexts`)."""

import uuid
from datetime import UTC, datetime

import pytest

from groundwork.db.pool import Pool
from groundwork.domain.models import Chunk, Document
from groundwork.ingestion.contextualizers import ContextCache, Contextualizer, build_contextualizer
from groundwork.ingestion.structure.base import Section
from groundwork.llm.fake import FakeLLM, as_task
from groundwork.prompts.loader import Prompt
from groundwork.retrieval.embedder import FakeEmbedder

pytestmark = pytest.mark.db

PROMPT = Prompt("contextualize", 1, "test", "Situate the chunk within the document.")


def a_document() -> tuple[Document, str, list[Section], list[Chunk]]:
    # chunk_contexts is not emptied between tests, so every test indexes text of its own.
    text = f"Rotation\nStaging credentials rotate every 90 days ({uuid.uuid4()})."
    document = Document(
        title="Runbook",
        collection_id="northwind",
        doc_type="runbook",
        doc_date=None,
        filename="runbook.md",
        doc_id="doc-1",
        ingested_at=datetime(2026, 12, 1, tzinfo=UTC),
    )
    chunk = Chunk("doc-1:0", "doc-1", text[9:], ("Rotation",), None, 9, len(text))
    return document, text, [Section(("Rotation",), 0, len(text))], [chunk]


async def test_a_missing_key_is_a_miss_and_the_first_context_stored_is_kept(pool: Pool) -> None:
    cache = ContextCache(pool)
    key = uuid.uuid4().hex

    assert await cache.get(key) is None
    await cache.put(key, "First.", model="m", prompt_version="p-1", input_tokens=3, output_tokens=1)
    await cache.put(
        key, "Second.", model="m", prompt_version="p-1", input_tokens=None, output_tokens=None
    )

    assert await cache.get(key) == "First."


async def test_contextualizing_a_document_again_costs_no_llm_call(pool: Pool) -> None:
    document, text, sections, chunks = a_document()
    # Scripted for one call: a second would raise.
    fake = FakeLLM(["The runbook's rotation schedule."])

    def contextualizer() -> Contextualizer:
        return build_contextualizer(
            "llm",
            {},
            llm=as_task(fake, "contextualize"),
            prompt=PROMPT,
            cache=ContextCache(pool),
            counter=FakeEmbedder(),
        )

    first = contextualizer()
    await first.contextualize(document, text, sections, chunks)
    again = contextualizer()
    contexts = await again.contextualize(document, text, sections, chunks)

    assert contexts == ["The runbook's rotation schedule."]
    assert first.cost.llm_calls == 1
    assert again.cost.llm_calls == 0
    assert again.cost.cache_hits == 1
    assert len(fake.calls) == 1
