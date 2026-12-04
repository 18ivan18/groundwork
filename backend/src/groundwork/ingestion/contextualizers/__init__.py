"""Contextualizers: the text put before each chunk for indexing (M6).

    contextualizer = build_contextualizer("header", {})
    contexts = await contextualizer.contextualize(document, text, sections, chunks)
    check_budget(contexts[0], chunks[0].text, embedder, embedder.max_input_tokens)
"""

from collections.abc import Mapping
from typing import Any

from groundwork.ingestion.contextualizers.base import (
    ContextBudgetError,
    ContextCost,
    Contextualizer,
    check_budget,
    indexed_text,
)
from groundwork.ingestion.contextualizers.simple import HeaderContext, NoContext

NAMES = ("none", "header", "llm", "header+llm")

__all__ = [
    "NAMES",
    "ContextBudgetError",
    "ContextCost",
    "Contextualizer",
    "build_contextualizer",
    "check_budget",
    "indexed_text",
]


def _no_params(name: str, params: Mapping[str, Any]) -> None:
    if params:
        raise ValueError(f"The {name} contextualizer takes no parameters: {', '.join(params)}")


def build_contextualizer(name: str, params: Mapping[str, Any]) -> Contextualizer:
    """The named contextualizer. ValueError on an unknown name or bad parameters."""
    if name == "none":
        _no_params(name, params)
        return NoContext()
    if name == "header":
        _no_params(name, params)
        return HeaderContext()
    raise ValueError(f"Unknown contextualizer {name!r}: choose one of {', '.join(NAMES)}")
