"""The contextualizers that need no model: none at all, and the document's title with the chunk's
heading path (today's header, the 0.76 -> 0.86 gain in the handoff)."""

from collections.abc import Mapping, Sequence
from typing import Any

from groundwork.domain.models import Chunk, Document, chunk_header
from groundwork.ingestion.contextualizers.base import ContextCost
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
