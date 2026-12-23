"""Contexts the LLM wrote, kept so that re-indexing a document costs no LLM call.

The key holds everything that decides a context: the document's text, the chunk's text, the
prompt version and the model. A new chunk size makes new chunks and so new keys; the same chunk
in another index (another contextualizer cap, another embedder) is a hit. What is kept is the
model's reply before it is cut to an index's context cap, so a different cap still hits.
"""

import hashlib
import json
from typing import Protocol

from groundwork.db.pool import Pool


def document_hash(text: str) -> str:
    """The sha256 of the loaded document text the model is shown."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def context_key(*, document: str, chunk_text: str, prompt_version: str, model: str) -> str:
    """The sha256 hex digest of the parts; `document` is the document's `document_hash`."""
    # JSON, so no part can run into the next.
    parts = json.dumps([document, chunk_text, prompt_version, model], ensure_ascii=False)
    return hashlib.sha256(parts.encode("utf-8")).hexdigest()


class ContextStore(Protocol):
    async def get(self, key: str) -> str | None: ...

    async def put(
        self,
        key: str,
        context: str,
        *,
        model: str,
        prompt_version: str,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> None: ...


class MemoryContextCache:
    """For tests and one-off runs: forgotten when the process ends."""

    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.entries.get(key)

    async def put(
        self,
        key: str,
        context: str,
        *,
        model: str,
        prompt_version: str,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> None:
        self.entries.setdefault(key, context)


class ContextCache:
    """The `chunk_contexts` table. The first context stored under a key is kept."""

    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def get(self, key: str) -> str | None:
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT context FROM chunk_contexts WHERE cache_key = %s", (key,)
            )
            row = await cursor.fetchone()
        return None if row is None else str(row[0])

    async def put(
        self,
        key: str,
        context: str,
        *,
        model: str,
        prompt_version: str,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> None:
        async with self._pool.connection() as connection:
            await connection.execute(
                """
                INSERT INTO chunk_contexts
                    (cache_key, context, model, prompt_version, input_tokens, output_tokens)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (cache_key) DO NOTHING
                """,
                (key, context, model, prompt_version, input_tokens, output_tokens),
            )
