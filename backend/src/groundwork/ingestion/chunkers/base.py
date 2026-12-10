"""What every chunker offers, and the checks its parameters share."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from groundwork.domain.models import Chunk
from groundwork.ingestion.chunking import TokenCounter
from groundwork.ingestion.loaders.base import PageSpan
from groundwork.ingestion.structure import Section


@dataclass(frozen=True)
class ChunkingCost:
    """What chunking itself spent. Only the semantic chunker spends anything: one embedding per
    sentence."""

    sentences_embedded: int = 0
    embedding_tokens: int = 0
    seconds: float = 0.0

    def __add__(self, other: "ChunkingCost") -> "ChunkingCost":
        return ChunkingCost(
            self.sentences_embedded + other.sentences_embedded,
            self.embedding_tokens + other.embedding_tokens,
            self.seconds + other.seconds,
        )


class Chunker(Protocol):
    """Splits a document into chunks, never across a section boundary."""

    # "window" or "semantic".
    name: str
    # Exactly what an index stores as its chunker parameters, defaults filled in.
    params: Mapping[str, Any]
    # Cumulative since construction.
    cost: ChunkingCost

    def chunk(
        self,
        doc_id: str,
        text: str,
        sections: Sequence[Section],
        counter: TokenCounter,
        *,
        page_spans: Sequence[PageSpan] = (),
    ) -> list[Chunk]: ...


def check_keys(name: str, params: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"unknown {name} chunker parameters: {', '.join(sorted(unknown))}")


# The largest chunk size any chunker accepts. The embedder's limit is lower, and the build checks
# each chunk against it; this only stops absurd values early.
MAX_CHUNK_TOKENS = 8192


def integer(
    params: Mapping[str, Any], key: str, *, minimum: int, maximum: int | None = None
) -> int:
    if key not in params:
        raise ValueError(f"missing chunker parameter {key}")
    value = params[key]
    # bool is an int subclass; True is not a chunk size.
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{key} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{key} must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{key} must be at most {maximum}, got {value}")
    return value
