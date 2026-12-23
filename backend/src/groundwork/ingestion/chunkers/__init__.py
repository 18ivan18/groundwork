"""Chunking strategies an index can be built with."""

from collections.abc import Mapping
from typing import Any

from groundwork.ingestion.chunkers.base import Chunker, ChunkingCost
from groundwork.ingestion.chunkers.semantic import SemanticChunker
from groundwork.ingestion.chunkers.window import WindowChunker
from groundwork.retrieval.embedder import Embedder

__all__ = ["Chunker", "ChunkingCost", "SemanticChunker", "WindowChunker", "build_chunker"]


def build_chunker(
    name: str, params: Mapping[str, Any], *, embedder: Embedder | None = None
) -> Chunker:
    """The chunker an index's spec names. Raises ValueError on an unknown name or bad
    parameters."""
    if name == "window":
        return WindowChunker(params)
    if name == "semantic":
        if embedder is None:
            raise ValueError("the semantic chunker needs an embedder")
        return SemanticChunker(params, embedder)
    raise ValueError(f"unknown chunker {name!r}")
