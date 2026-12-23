"""What every contextualizer shares: the protocol, its cost, and the embedder's token budget.

A contextualizer writes the text put before a chunk for indexing, stored in `chunks.context`. The
chunk's own text stays as it is, so citations quote the document verbatim; only the embedding and
the BM25 index see the context.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from groundwork.domain.models import Chunk, Document
from groundwork.ingestion.chunking import TokenCounter
from groundwork.ingestion.structure.base import Section


@dataclass(frozen=True)
class ContextCost:
    """What writing contexts spent, cumulative. Only the LLM contextualizer spends anything."""

    llm_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0


class Contextualizer(Protocol):
    # "none" | "header" | "llm" | "header+llm"
    name: str
    # Exactly what goes in indexes.contextualizer_params, defaults filled in.
    params: Mapping[str, Any]

    @property
    def cost(self) -> ContextCost:
        """What this contextualizer has spent since it was built."""
        ...

    async def contextualize(
        self, document: Document, text: str, sections: Sequence[Section], chunks: Sequence[Chunk]
    ) -> list[str | None]:
        """One context per chunk, in order; None for no context. `text` is the loaded document
        text the chunks' offsets index."""
        ...


class ContextBudgetError(ValueError):
    """A chunk with its context is longer than the embedder reads: the rest would be cut off
    silently, so the index would not hold what it claims to."""


def indexed_text(context: str | None, chunk_text: str) -> str:
    """The text embedded and indexed for BM25: the context on its own line, then the chunk."""
    return chunk_text if context is None else f"{context}\n{chunk_text}"


def check_budget(context: str | None, chunk_text: str, counter: TokenCounter, limit: int) -> None:
    """Raises ContextBudgetError when the context and the chunk together exceed `limit` tokens,
    the embedder's input limit."""
    tokens = counter.count(indexed_text(context, chunk_text))
    if tokens > limit:
        raise ContextBudgetError(
            f"A chunk with its context is {tokens} tokens, over the embedder's limit of {limit}: "
            "use a smaller chunk size or a shorter context."
        )
