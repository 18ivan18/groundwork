"""Contextualizers: the text put before each chunk for indexing (M6).

contextualizer = build_contextualizer(
    "header+llm", {"max_context_tokens": 80}, llm=llm, prompt=prompt, cache=cache,
    counter=embedder,
)
contexts = await contextualizer.contextualize(document, text, sections, chunks)
for chunk, context in zip(chunks, contexts):
    check_budget(context, chunk.text, embedder, embedder.max_input_tokens)
"""

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from groundwork.ingestion.chunking import TokenCounter
from groundwork.ingestion.contextualizers.base import (
    ContextBudgetError,
    ContextCost,
    Contextualizer,
    check_budget,
    indexed_text,
)
from groundwork.ingestion.contextualizers.cache import (
    ContextCache,
    ContextStore,
    MemoryContextCache,
    context_key,
    document_hash,
)
from groundwork.ingestion.contextualizers.llm import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_MAX_DOCUMENT_TOKENS,
    LLMContextualizer,
)
from groundwork.ingestion.contextualizers.simple import HeaderAndContext, HeaderContext, NoContext
from groundwork.llm.resilient import ResilientLLM
from groundwork.prompts.loader import Prompt

NAMES = ("none", "header", "llm", "header+llm")
# The contextualizers that call the `contextualize` task's LLM.
LLM_NAMES = frozenset({"llm", "header+llm"})
# The prompt the LLM contextualizer uses (prompts/contextualize/).
PROMPT_NAME = "contextualize"

__all__ = [
    "LLM_NAMES",
    "NAMES",
    "PROMPT_NAME",
    "ContextBudgetError",
    "ContextCache",
    "ContextCost",
    "ContextStore",
    "Contextualizer",
    "MemoryContextCache",
    "build_contextualizer",
    "check_budget",
    "check_params",
    "context_key",
    "document_hash",
    "indexed_text",
]

_LLM_PARAMS = {"max_context_tokens", "max_document_tokens", "requests_per_minute"}


def _no_params(name: str, params: Mapping[str, Any]) -> None:
    if params:
        raise ValueError(f"The {name} contextualizer takes no parameters: {', '.join(params)}")


def _positive_int(params: Mapping[str, Any], name: str, default: int) -> int:
    value = params.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive whole number, not {value!r}")
    return value


def _rate(params: Mapping[str, Any]) -> float | None:
    value = params.get("requests_per_minute")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ValueError(f"requests_per_minute must be a positive number or null, not {value!r}")
    return value


def check_params(name: str, params: Mapping[str, Any]) -> None:
    """Raises ValueError, with a message that is safe to show, unless `name` is a contextualizer
    and `params` are valid for it. `build_contextualizer` runs the same check, so this is how
    to check a spec without the LLM it would need."""
    if name in ("none", "header"):
        _no_params(name, params)
        return
    if name not in LLM_NAMES:
        raise ValueError(f"Unknown contextualizer {name!r}: choose one of {', '.join(NAMES)}")
    unknown = set(params) - _LLM_PARAMS
    if unknown:
        raise ValueError(f"Unknown parameters for the {name} contextualizer: {sorted(unknown)}")
    _positive_int(params, "max_context_tokens", DEFAULT_MAX_CONTEXT_TOKENS)
    _positive_int(params, "max_document_tokens", DEFAULT_MAX_DOCUMENT_TOKENS)
    _rate(params)


def build_contextualizer(
    name: str,
    params: Mapping[str, Any],
    *,
    llm: ResilientLLM | None = None,
    prompt: Prompt | None = None,
    cache: ContextStore | None = None,
    counter: TokenCounter | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Contextualizer:
    """The named contextualizer. ValueError on an unknown name or bad parameters (see
    `check_params`), or when `llm` or `header+llm` lacks the LLM, the prompt or the token
    counter. Without a cache, contexts are cached in memory for this contextualizer only."""
    check_params(name, params)
    if name == "none":
        return NoContext()
    if name == "header":
        return HeaderContext()
    if llm is None or prompt is None or counter is None:
        raise ValueError(f"The {name} contextualizer needs an LLM, a prompt and a token counter")
    contextualizer = LLMContextualizer(
        llm,
        prompt,
        cache if cache is not None else MemoryContextCache(),
        counter,
        max_context_tokens=_positive_int(params, "max_context_tokens", DEFAULT_MAX_CONTEXT_TOKENS),
        max_document_tokens=_positive_int(
            params, "max_document_tokens", DEFAULT_MAX_DOCUMENT_TOKENS
        ),
        requests_per_minute=_rate(params),
        sleep=sleep,
        clock=clock,
    )
    return contextualizer if name == "llm" else HeaderAndContext(contextualizer)
