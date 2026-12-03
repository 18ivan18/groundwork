"""The answer cache: an exact-match cache of first-turn answers, in Postgres.

The key holds everything that decides an answer: who is asking (their groups, which decide the
documents they can see), the question, its filters and how many passages are retrieved, the
active index and its generation, the prompt version and the model. Publishing the index moves
its generation, so every older entry stops matching.

There is no semantic cache on purpose: "R&D in 2001" and "R&D in 2026" are nearly the same
vector and must not share an answer. Normalising only folds case, whitespace and trailing
punctuation, so two questions differing in any word or number never share a key.
"""

import hashlib
import json
import re
from collections.abc import Iterable
from typing import Any

from psycopg.types.json import Jsonb

from groundwork.db.pool import Pool
from groundwork.domain.models import SearchFilters

_WHITESPACE = re.compile(r"\s+")
# Only at the very end, so "3.5%" and "R&D" keep their punctuation.
_TRAILING_PUNCTUATION = re.compile(r"[\s?!.]+$")


def normalise_question(question: str) -> str:
    """Lower case, single spaces, no trailing ?, ! or full stops."""
    folded = _WHITESPACE.sub(" ", question.casefold()).strip()
    return _TRAILING_PUNCTUATION.sub("", folded)


def normalise_filters(filters: SearchFilters | None) -> list[Any]:
    """The filters as JSON-ready values, in a fixed order: collections, document types and
    metadata sorted, so their order does not matter. No filters are the same as empty ones."""
    filters = filters or SearchFilters()
    return [
        sorted(set(filters.collections)),
        sorted(set(filters.doc_types)),
        filters.date_from.isoformat() if filters.date_from else None,
        filters.date_to.isoformat() if filters.date_to else None,
        sorted(filters.metadata.items()),
    ]


def cache_key(
    *,
    groups: Iterable[str],
    question: str,
    index_id: int,
    generation: int,
    prompt_version: str,
    model: str,
    top_k: int,
    filters: SearchFilters | None = None,
) -> str:
    """The sha256 hex digest of every part that decides the answer. Groups are sorted and
    de-duplicated, so their order does not matter; filters as `normalise_filters`. `top_k` is the
    number of passages retrieved, the default filled in, so asking for the default and asking
    for nothing share a key."""
    # JSON, so no part can run into the next: ["ab", "c"] and ["a", "bc"] stay apart.
    parts = json.dumps(
        [
            sorted(set(groups)),
            normalise_question(question),
            normalise_filters(filters),
            top_k,
            index_id,
            generation,
            prompt_version,
            model,
        ],
        ensure_ascii=False,
    )
    return hashlib.sha256(parts.encode()).hexdigest()


class AnswerCache:
    """Cached responses by key. The caller decides what is cached: first-turn questions only."""

    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def get(self, key: str) -> dict[str, Any] | None:
        """The cached response, counting the hit; None when there is none."""
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "UPDATE answer_cache SET hits = hits + 1 WHERE key = %s RETURNING response",
                (key,),
            )
            row = await cursor.fetchone()
        return dict(row[0]) if row else None

    async def put(self, key: str, response: dict[str, Any]) -> None:
        """Store a response. A second answer for the same key replaces the first and keeps its
        hit count."""
        async with self._pool.connection() as connection:
            await connection.execute(
                "INSERT INTO answer_cache (key, response) VALUES (%s, %s) "
                "ON CONFLICT (key) DO UPDATE SET response = EXCLUDED.response",
                (key, Jsonb(response)),
            )
