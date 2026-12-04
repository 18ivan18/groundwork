"""The contextualizers that need no model: none at all, and the document's title with the chunk's
heading path (today's header, the 0.76 -> 0.86 gain in the handoff)."""

from collections.abc import Mapping, Sequence
from typing import Any

from groundwork.domain.models import Chunk, Document, chunk_header
from groundwork.ingestion.contextualizers.base import ContextCost, Contextualizer
from groundwork.ingestion.structure.base import Section


class NoContext:
    name = "none"

    def __init__(self) -> None:
        self.params: Mapping[str, Any] = {}
        self.cost = ContextCost()

    async def contextualize(
        self, document: Document, text: str, sections: Sequence[Section], chunks: Sequence[Chunk]
    ) -> list[str | None]:
        return [None] * len(chunks)


class HeaderContext:
    name = "header"

    def __init__(self) -> None:
        self.params: Mapping[str, Any] = {}
        self.cost = ContextCost()

    async def contextualize(
        self, document: Document, text: str, sections: Sequence[Section], chunks: Sequence[Chunk]
    ) -> list[str | None]:
        return [chunk_header(chunk, document) for chunk in chunks]


class HeaderAndContext:
    """The header, then another contextualizer's context on the next line (header+llm)."""

    def __init__(self, inner: Contextualizer) -> None:
        self.name = f"header+{inner.name}"
        self.inner = inner
        self.params: Mapping[str, Any] = inner.params

    @property
    def cost(self) -> ContextCost:
        return self.inner.cost

    async def contextualize(
        self, document: Document, text: str, sections: Sequence[Section], chunks: Sequence[Chunk]
    ) -> list[str | None]:
        contexts = await self.inner.contextualize(document, text, sections, chunks)
        return [
            chunk_header(chunk, document)
            if context is None
            else f"{chunk_header(chunk, document)}\n{context}"
            for chunk, context in zip(chunks, contexts, strict=True)
        ]
