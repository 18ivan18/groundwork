"""Fixed-size windows that end on sentence or paragraph boundaries, with overlap."""

from collections.abc import Mapping, Sequence
from typing import Any

from groundwork.domain.models import Chunk
from groundwork.ingestion.chunkers.base import (
    MAX_CHUNK_TOKENS,
    ChunkingCost,
    check_keys,
    integer,
)
from groundwork.ingestion.chunking import TokenCounter, chunk_document
from groundwork.ingestion.loaders.base import PageSpan
from groundwork.ingestion.structure import Section


class WindowChunker:
    name = "window"

    def __init__(self, params: Mapping[str, Any]) -> None:
        check_keys(self.name, params, {"chunk_tokens", "chunk_overlap"})
        self.chunk_tokens = integer(params, "chunk_tokens", minimum=1, maximum=MAX_CHUNK_TOKENS)
        self.chunk_overlap = integer(params, "chunk_overlap", minimum=0)
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("chunk_overlap must be smaller than chunk_tokens")
        self.params: Mapping[str, Any] = {
            "chunk_tokens": self.chunk_tokens,
            "chunk_overlap": self.chunk_overlap,
        }
        # Windowing embeds nothing.
        self.cost = ChunkingCost()

    def chunk(
        self,
        doc_id: str,
        text: str,
        sections: Sequence[Section],
        counter: TokenCounter,
        *,
        page_spans: Sequence[PageSpan] = (),
    ) -> list[Chunk]:
        return chunk_document(
            doc_id,
            text,
            sections,
            counter,
            chunk_tokens=self.chunk_tokens,
            chunk_overlap=self.chunk_overlap,
            page_spans=page_spans,
        )
