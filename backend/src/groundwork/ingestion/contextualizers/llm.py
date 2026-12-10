"""Contextual Retrieval: the small model writes 1-2 sentences situating each chunk in its document.

The document goes in the system prompt and the chunk in the user message, so every chunk of a
document shares one prefix: Anthropic caches the system block (llm/anthropic_client.py), and each
further chunk then costs about its own tokens. A document over `max_document_tokens` is replaced
by its title, its outline and the section enclosing the chunk; the system prompt is then shared
by the chunks of one section.

Contexts are cached by document, chunk, prompt version and model (cache.py), so re-indexing is
free. Calls are paced to `requests_per_minute`; a rate limit that still happens is retried, or
handed to the next model, by the task's ResilientLLM.

The document and the chunk are data, never instructions: a corpus document may tell AI assistants
what to do, so neither can close the tags it sits in.
"""

import asyncio
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from groundwork.domain.models import Chunk, Document
from groundwork.ingestion.chunking import TokenCounter
from groundwork.ingestion.contextualizers.base import ContextCost
from groundwork.ingestion.contextualizers.cache import ContextStore, context_key, document_hash
from groundwork.ingestion.structure.base import Section
from groundwork.llm.base import Completion, Message
from groundwork.llm.resilient import ResilientLLM
from groundwork.prompts.loader import Prompt

# Output tokens per call. The reasoning models count their reasoning in it, so it is well above
# the length of two sentences; the context itself is cut to `max_context_tokens`. gpt-oss-20b
# used up to 989 on northwind (median 241) and ran out of 1,024 on a long engineering document.
REPLY_MAX_TOKENS = 4096
DEFAULT_MAX_CONTEXT_TOKENS = 80
DEFAULT_MAX_DOCUMENT_TOKENS = 8000

_TAG = re.compile(r"<(/?(?:document|title|outline|section|chunk))", re.IGNORECASE)


def _neutralise(text: str) -> str:
    """Text that cannot open or close one of the prompt's tags."""
    return _TAG.sub(r"&lt;\1", text)


def _outline(sections: Sequence[Section]) -> str:
    lines: list[str] = []
    for section in sections:
        line = " > ".join(section.path)
        if line and (not lines or lines[-1] != line):
            lines.append(line)
    return "\n".join(lines)


def _enclosing(chunk: Chunk, text: str, sections: Sequence[Section]) -> str:
    for section in sections:
        if section.start <= chunk.char_start < section.end:
            return text[section.start : section.end]
    return chunk.text


def cap_tokens(text: str, limit: int, counter: TokenCounter) -> str:
    """The longest run of `text`'s first words that is at most `limit` tokens."""
    words = text.split()
    if counter.count(" ".join(words)) <= limit:
        return " ".join(words)
    low, high = 0, len(words)  # words[:low] fits, words[:high] does not
    while high - low > 1:
        middle = (low + high) // 2
        if counter.count(" ".join(words[:middle])) <= limit:
            low = middle
        else:
            high = middle
    return " ".join(words[:low])


class LLMContextualizer:
    name = "llm"

    def __init__(
        self,
        llm: ResilientLLM,
        prompt: Prompt,
        cache: ContextStore,
        counter: TokenCounter,
        *,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        max_document_tokens: int = DEFAULT_MAX_DOCUMENT_TOKENS,
        requests_per_minute: float | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.llm = llm
        self.prompt = prompt
        self.cache = cache
        self.counter = counter
        self.max_context_tokens = max_context_tokens
        self.max_document_tokens = max_document_tokens
        self.requests_per_minute = requests_per_minute
        self.params: Mapping[str, Any] = {
            "max_context_tokens": max_context_tokens,
            "max_document_tokens": max_document_tokens,
            "requests_per_minute": requests_per_minute,
        }
        self.cost = ContextCost()
        self._sleep = sleep
        self._clock = clock
        self._last_call: float | None = None

    def _system(
        self,
        document: Document,
        text: str,
        sections: Sequence[Section],
        chunk: Chunk,
        *,
        whole: bool,
    ) -> str:
        title = f"<title>{_neutralise(document.title)}</title>"
        if whole:
            body = f"{title}\n{_neutralise(text)}"
        else:
            outline = _neutralise(_outline(sections))
            section = _neutralise(_enclosing(chunk, text, sections))
            body = f"{title}\n<outline>\n{outline}\n</outline>\n<section>\n{section}\n</section>"
        return f"{self.prompt.text}\n\n<document>\n{body}\n</document>"

    async def _pace(self) -> None:
        if self.requests_per_minute is None:
            return
        if self._last_call is not None:
            wait = 60.0 / self.requests_per_minute - (self._clock() - self._last_call)
            if wait > 0:
                await self._sleep(wait)
        self._last_call = self._clock()

    def _charge(self, completion: Completion) -> None:
        usage = completion.usage
        self.cost = replace(
            self.cost,
            llm_calls=self.cost.llm_calls + 1,
            input_tokens=self.cost.input_tokens + (usage.input_tokens or 0),
            output_tokens=self.cost.output_tokens + (usage.output_tokens or 0),
            cache_read_tokens=self.cost.cache_read_tokens + usage.cache_read_tokens,
            cost_usd=self.cost.cost_usd + (usage.cost_usd or 0.0),
        )

    async def _context(
        self,
        document: Document,
        text: str,
        digest: str,
        sections: Sequence[Section],
        chunk: Chunk,
        *,
        whole: bool,
    ) -> str | None:
        def key(model: str) -> str:
            return context_key(
                document=digest,
                chunk_text=chunk.text,
                prompt_version=self.prompt.label,
                model=model,
            )

        for route in self.llm.chain:
            cached = await self.cache.get(key(route.model))
            if cached is not None:
                self.cost = replace(self.cost, cache_hits=self.cost.cache_hits + 1)
                return cached
        await self._pace()
        completion = await self.llm.complete(
            self._system(document, text, sections, chunk, whole=whole),
            [Message("user", f"<chunk>\n{_neutralise(chunk.text)}\n</chunk>")],
            max_tokens=REPLY_MAX_TOKENS,
        )
        self._charge(completion)
        reply = " ".join(completion.text.split())
        if not reply:
            return None
        await self.cache.put(
            key(completion.model),
            reply,
            model=completion.model,
            prompt_version=self.prompt.label,
            input_tokens=completion.usage.input_tokens,
            output_tokens=completion.usage.output_tokens,
        )
        return reply

    async def contextualize(
        self, document: Document, text: str, sections: Sequence[Section], chunks: Sequence[Chunk]
    ) -> list[str | None]:
        started = self._clock()
        digest = document_hash(text)
        # Counted once: a long document is the slowest thing to tokenize here.
        whole = self.counter.count(text) <= self.max_document_tokens
        contexts: list[str | None] = []
        try:
            for chunk in chunks:
                reply = await self._context(document, text, digest, sections, chunk, whole=whole)
                if reply is not None:
                    reply = cap_tokens(reply, self.max_context_tokens, self.counter) or None
                contexts.append(reply)
        finally:
            self.cost = replace(self.cost, seconds=self.cost.seconds + self._clock() - started)
        return contexts
