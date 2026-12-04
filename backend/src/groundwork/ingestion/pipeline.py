"""Ingestion steps from a file to the index, shared by corpus sync, uploads, index builds and the
evals.

Every index says how it is built (`IndexSpec`): its chunker and its contextualizer. An
`IndexPipeline` is those two with the embedder, and everything written to an index goes through
its own pipeline, so an upload to a semantic index is chunked semantically, and one to an index
with LLM contexts gets an LLM context.
"""

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from groundwork.domain.models import Chunk, Document, DocumentMeta, content_hash, indexed_text
from groundwork.ingestion.chunkers import Chunker, build_chunker
from groundwork.ingestion.contextualizers import (
    ContextStore,
    Contextualizer,
    build_contextualizer,
    check_budget,
)
from groundwork.ingestion.loaders import LoadedDocument, load_file, loader_for
from groundwork.ingestion.structure import Section, detector_for
from groundwork.llm.resilient import ResilientLLM
from groundwork.prompts.loader import Prompt
from groundwork.retrieval.embedder import Embedder
from groundwork.retrieval.indexes import IndexSpec
from groundwork.retrieval.store import ChunkStore

# Chunks per embedding call. Only progress reporting needs batches: the embedder batches again
# inside each call.
EMBED_BATCH = 64

# The contextualizers that call the `contextualize` task's LLM.
LLM_CONTEXTUALIZERS = frozenset({"llm", "header+llm"})

# Receives the share of chunks embedded so far, from 0.0 to 1.0. Called in the embedding thread;
# an exception it raises stops the embedding.
ProgressCallback = Callable[[float], None]


class PipelineError(ValueError):
    """An index's spec can't be built here: unknown or bad parameters, or an LLM contextualizer
    with no LLM. The message is safe to show."""


@dataclass(frozen=True)
class ContextLLM:
    """What an LLM contextualizer needs: the `contextualize` task's LLM, its prompt and the cache
    of contexts already written."""

    llm: ResilientLLM
    prompt: Prompt
    cache: ContextStore


@dataclass(frozen=True)
class IngestResult:
    # None when the file had too little text to index.
    doc_id: str | None
    chunks: int
    skipped: bool


@dataclass(frozen=True)
class PreparedDocument:
    """A document chunked, contextualized and embedded, ready to store. `chunks` is empty if it
    had too little text to index; each carries its context and token count. Ids in `document`
    and `chunks` are placeholders until the store assigns its own."""

    document: Document
    chunks: list[Chunk]
    embeddings: list[list[float]]
    embedding_seconds: float = 0.0


@dataclass(frozen=True)
class IndexPipeline:
    """One index's way from a loaded document to chunks to store."""

    chunker: Chunker
    contextualizer: Contextualizer
    embedder: Embedder

    def chunk(
        self, loaded: LoadedDocument, meta: DocumentMeta, doc_id: str
    ) -> tuple[list[Chunk], list[Section]]:
        """The document's chunks, without contexts, and the sections they were cut from."""
        sections = detector_for(meta.doc_type, meta.filename)(loaded)
        chunks = self.chunker.chunk(
            doc_id, loaded.text, sections, self.embedder, page_spans=loaded.page_spans
        )
        return chunks, sections

    async def prepare(
        self,
        loaded: LoadedDocument,
        meta: DocumentMeta,
        doc_id: str,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> PreparedDocument:
        """Chunk, contextualize and embed a loaded file: every step before it is stored.

        Raises ContextBudgetError when a chunk with its context is longer than the embedder
        reads. `on_progress` is called with 0.0 once the contexts are written, then after each
        embedding batch."""
        chunks, sections = await asyncio.to_thread(self.chunk, loaded, meta, doc_id)
        tags = {field.name: getattr(meta, field.name) for field in fields(DocumentMeta)}
        document = Document(**tags, doc_id=doc_id, ingested_at=datetime.now(UTC))
        if not chunks:
            return PreparedDocument(document, [], [])
        contexts = await self.contextualizer.contextualize(document, loaded.text, sections, chunks)
        embedder = self.embedder
        for chunk, context in zip(chunks, contexts, strict=True):
            check_budget(context, chunk.text, embedder, embedder.max_input_tokens)
        chunks = [
            replace(chunk, context=context, token_count=embedder.count(chunk.text))
            for chunk, context in zip(chunks, contexts, strict=True)
        ]
        started = time.perf_counter()
        embeddings = await asyncio.to_thread(_embed, embedder, chunks, on_progress)
        return PreparedDocument(document, chunks, embeddings, time.perf_counter() - started)


def _embed(
    embedder: Embedder, chunks: Sequence[Chunk], on_progress: ProgressCallback | None
) -> list[list[float]]:
    texts = [indexed_text(chunk) for chunk in chunks]
    embeddings: list[list[float]] = []
    if on_progress:
        on_progress(0.0)
    for start in range(0, len(texts), EMBED_BATCH):
        embeddings.extend(embedder.embed_documents(texts[start : start + EMBED_BATCH]))
        if on_progress:
            on_progress(len(embeddings) / len(texts))
    return embeddings


def index_pipeline(
    spec: IndexSpec,
    embedder: Embedder,
    *,
    context_llm: ContextLLM | None = None,
    window_defaults: Mapping[str, Any] | None = None,
) -> IndexPipeline:
    """The pipeline an index's spec describes. `window_defaults` fills in a window index that
    names no parameters, as indexes made before M6 in tests do. Raises PipelineError."""
    params: Mapping[str, Any] = spec.chunker_params
    if spec.chunker == "window" and not params and window_defaults is not None:
        params = window_defaults
    if spec.contextualizer in LLM_CONTEXTUALIZERS and context_llm is None:
        raise PipelineError(
            f"Index {spec.name} writes contexts with an LLM, and none is available: give a "
            "provider of the contextualize task in conf/models.yaml an API key."
        )
    try:
        chunker = build_chunker(spec.chunker, params, embedder=embedder)
        contextualizer = build_contextualizer(
            spec.contextualizer,
            spec.contextualizer_params,
            llm=context_llm.llm if context_llm else None,
            prompt=context_llm.prompt if context_llm else None,
            cache=context_llm.cache if context_llm else None,
            counter=embedder,
        )
    except ValueError as error:
        raise PipelineError(f"Index {spec.name} can't be built: {error}") from error
    return IndexPipeline(chunker, contextualizer, embedder)


def chunk_file(path: Path, meta: DocumentMeta, doc_id: str, pipeline: IndexPipeline) -> list[Chunk]:
    """The file's chunks under the pipeline's chunker, without contexts."""
    return pipeline.chunk(load_file(path), meta, doc_id)[0]


async def ingest_file(
    path: Path, meta: DocumentMeta, pipeline: IndexPipeline, store: ChunkStore
) -> IngestResult:
    """Chunk, embed and store a file, unless the store already holds it. It gets no manifest key,
    so a corpus sync leaves it alone. Does not publish: the caller does that once, after its last
    file."""
    raw = path.read_bytes()
    digest = content_hash(raw)
    if doc_id := await store.find_document(digest, meta):
        return IngestResult(doc_id=doc_id, chunks=0, skipped=True)

    prepared = await pipeline.prepare(loader_for(path.name)(raw), meta, digest)
    if not prepared.chunks:
        return IngestResult(doc_id=None, chunks=0, skipped=False)
    document = await store.add(meta, digest, prepared.chunks, prepared.embeddings)
    return IngestResult(doc_id=document.doc_id, chunks=len(prepared.chunks), skipped=False)
