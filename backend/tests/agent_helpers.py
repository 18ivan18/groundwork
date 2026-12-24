"""A scripted search and scripted model replies, for tests of the agent."""

import asyncio
from collections.abc import Sequence
from datetime import UTC, date, datetime
from typing import Any

from groundwork.domain.models import Access, Chunk, Document, ScoredPassage
from groundwork.domain.models import SearchFilters as Filters
from groundwork.llm.base import Completion, ToolUseBlock
from groundwork.llm.fake import tool_call
from groundwork.retrieval.hybrid import SearchResult

EVERYONE = Access.of(["everyone"])


def make_passage(chunk_id: str, text: str = "Hotel limit: €150.") -> ScoredPassage:
    doc_id = chunk_id.split(":")[0]
    document = Document(
        title=f"Policy {doc_id}",
        collection_id="northwind",
        doc_type="policy",
        doc_date=date(2026, 3, 1),
        filename="policy.md",
        metadata={},
        doc_id=doc_id,
        ingested_at=datetime(2026, 3, 2, tzinfo=UTC),
    )
    return ScoredPassage(Chunk(chunk_id, doc_id, text, (), None, 0, 1), document, 1, 1, 0.1, 0.9)


class ScriptedRetriever:
    """Passages by query. A query can be made slow, to finish after one asked later."""

    def __init__(
        self, found: dict[str, list[ScoredPassage]], slow: Sequence[str] = (), delay: float = 0.03
    ) -> None:
        self.found = found
        self.slow = slow
        self.delay = delay
        self.filters: list[Filters | None] = []
        self.running = 0
        self.most_at_once = 0

    async def retrieve(
        self, query: str, k: int, filters: Filters | None = None, *, access: Access
    ) -> SearchResult:
        self.filters.append(filters)
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        await asyncio.sleep(self.delay if query in self.slow else 0)
        self.running -= 1
        return SearchResult(self.found.get(query, [])[:k], 0.9)


def search(query: str, call_id: str = "call-1", **arguments: Any) -> Completion:
    return tool_call("search_docs", call_id, query=query, **arguments)


def calls(*blocks: ToolUseBlock) -> Completion:
    return Completion(blocks, "tool_use")
