"""Building an index (M6): the index's own chunker and contextualizer, its build stats, and the
`build_index` job."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from build_helpers import META, PROMPT, contextualize_task, corpus, replies

from groundwork.domain.models import UNRESTRICTED, Document
from groundwork.ingestion.chunking import chunk_document
from groundwork.ingestion.contextualizers import MemoryContextCache
from groundwork.ingestion.index_build import (
    BuildFailed,
    SourceDocument,
    build_index,
    corpus_sources,
)
from groundwork.ingestion.loaders import LoadedDocument
from groundwork.ingestion.pipeline import ContextLLM, IndexPipeline, index_pipeline
from groundwork.ingestion.structure import detector_for
from groundwork.llm.fake import FakeLLM
from groundwork.retrieval.embedder import FakeEmbedder
from groundwork.retrieval.indexes import window_spec
from groundwork.retrieval.memory_store import MemoryStore, memory_index
from groundwork.retrieval.sparse import build_sparse

TEXT = (
    "Item 1. Business\n\n"
    + "ACME Corp sells anvils to coyotes in the desert. " * 30
    + "\n\nItem 7. Management's Discussion and Analysis\n\n"
    + "Revenue grew because roadrunners kept escaping. " * 30
)


class RecordingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:  # type: ignore[override]
        self.texts.extend(texts)
        return super().embed_documents(texts)


async def test_the_window_header_index_prepares_what_ingestion_always_has() -> None:
    """The CI retrieval gate depends on it: the same chunks, the title-and-headings header as
    the context, and the header and the chunk embedded."""
    embedder = RecordingEmbedder()
    spec = window_spec(100, 10, "fake", embedder.dimension)
    loaded = LoadedDocument(TEXT)

    prepared = await index_pipeline(spec, embedder).prepare(loaded, META, "doc")

    sections = detector_for(META.doc_type, META.filename)(loaded)
    before = chunk_document("doc", TEXT, sections, embedder, chunk_tokens=100, chunk_overlap=10)
    assert len(before) > 2
    assert [replace(c, context=None, token_count=None) for c in prepared.chunks] == before
    document = Document(**vars(META), doc_id="doc", ingested_at=datetime.now(UTC))
    headers = [" · ".join((document.title, *chunk.section_path)) for chunk in before]
    assert [chunk.context for chunk in prepared.chunks] == headers
    assert headers[0] == "ACME Corp · Form 10-K · Item 1 — Business"
    assert embedder.texts == [f"{h}\n{c.text}" for h, c in zip(headers, before, strict=True)]
    assert prepared.embeddings == FakeEmbedder().embed_documents(embedder.texts)
    assert [chunk.token_count for chunk in prepared.chunks] == [
        len(chunk.text.split()) for chunk in before
    ]


# --- build_index: any document source, any store ---------------------------------------------


def memory_store() -> MemoryStore:
    return MemoryStore(memory_index(FakeEmbedder().dimension))


def header_pipeline(embedder: FakeEmbedder | None = None) -> IndexPipeline:
    embedder = embedder or FakeEmbedder()
    return index_pipeline(window_spec(40, 5, "fake", embedder.dimension), embedder)


def llm_pipeline(fake: FakeLLM, cache: MemoryContextCache) -> IndexPipeline:
    embedder = FakeEmbedder()
    spec = replace(
        window_spec(40, 5, "fake", embedder.dimension), name="llm", contextualizer="header+llm"
    )
    context_llm = ContextLLM(contextualize_task(fake), PROMPT, cache)
    return index_pipeline(spec, embedder, context_llm=context_llm)


async def test_a_build_stores_every_document_with_its_contexts_and_publishes(
    tmp_path: Path,
) -> None:
    store = memory_store()
    progress: list[tuple[int, int]] = []

    async def report(done: int, total: int) -> None:
        progress.append((done, total))

    stats = await build_index(
        corpus_sources(corpus(tmp_path)), header_pipeline(), store, on_progress=report
    )

    assert (stats.documents, stats.skipped) == (2, 0)
    assert stats.chunks == await store.count_chunks() > 2
    assert stats.seconds >= stats.embedding_seconds > 0
    assert progress == [(0, 2), (1, 2), (2, 2)]
    publication = await store.publication()
    assert (publication.generation, publication.written_since) == (1, False)
    passages = await store.all_passages()
    assert {chunk.context for chunk, _ in passages} == {
        "Zebrafish rotation runbook",
        "Escalation policy",
    }
    assert all(chunk.token_count == len(chunk.text.split()) for chunk, _ in passages)
    # BM25 indexes the context: the title's word is in no chunk's text.
    hits = (await build_sparse(store)).search("zebrafish", 5, access=UNRESTRICTED)
    titles = {chunk.chunk_id: document.title for chunk, document in passages}
    assert hits and {titles[chunk_id] for chunk_id, _ in hits} == {"Zebrafish rotation runbook"}


async def test_build_stats_have_the_layout_the_lab_reads(tmp_path: Path) -> None:
    stats = await build_index(corpus_sources(corpus(tmp_path)), header_pipeline(), memory_store())

    recorded = stats.to_json()

    assert recorded["documents"] == 2 and recorded["chunks"] == stats.chunks
    assert set(recorded) >= {"seconds", "embedding_seconds", "skipped", "chunking", "context"}
    assert recorded["chunking"]["sentences_embedded"] == 0
    assert recorded["context"]["llm_calls"] == 0 and recorded["context"]["cost_usd"] == 0.0
    json.dumps(recorded)


async def test_llm_contexts_are_stored_and_a_rebuild_costs_no_llm_call(tmp_path: Path) -> None:
    sources = corpus_sources(corpus(tmp_path))
    cache = MemoryContextCache()
    first = replies(100)
    store = memory_store()

    stats = await build_index(sources, llm_pipeline(first, cache), store)

    assert len(first.calls) == stats.chunks == stats.context.llm_calls
    assert stats.context.input_tokens == 100 * stats.chunks
    assert stats.context.cost_usd > 0
    contexts = [chunk.context or "" for chunk, _ in await store.all_passages()]
    assert all(
        context.startswith(("Zebrafish rotation runbook\n", "Escalation policy\n"))
        and context.split("\n")[1].startswith("Situating context")
        for context in contexts
    )

    again = replies(0)
    rebuilt = memory_store()
    stats = await build_index(sources, llm_pipeline(again, cache), rebuilt)

    assert again.calls == []
    assert (stats.context.llm_calls, stats.context.cache_hits) == (0, stats.chunks)
    assert [chunk.context for chunk, _ in await rebuilt.all_passages()] == contexts


async def test_a_chunk_over_the_embedders_limit_fails_the_build_and_publishes_nothing(
    tmp_path: Path,
) -> None:
    store = memory_store()
    small = FakeEmbedder(max_input_tokens=20)

    with pytest.raises(BuildFailed, match="over the embedder's limit of 20") as failed:
        await build_index(corpus_sources(corpus(tmp_path)), header_pipeline(small), store)

    assert "northwind/" in str(failed.value)
    assert (await store.publication()).generation == 0


async def test_files_that_are_gone_changed_or_hold_no_text_are_skipped(tmp_path: Path) -> None:
    entries = corpus(tmp_path)
    short = tmp_path / "short.txt"
    short.write_text("Too short.")
    sources = [
        *corpus_sources(entries),
        SourceDocument(tmp_path / "gone.txt", META),
        SourceDocument(entries[0].path, META, content_hash="not the file's hash"),
        SourceDocument(short, replace(META, filename="short.txt")),
    ]

    stats = await build_index(sources, header_pipeline(), memory_store())

    assert (stats.documents, stats.skipped) == (2, 3)
