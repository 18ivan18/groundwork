"""The active index follows across processes (#78): after one API worker activates an index, the
next search in every other worker uses it, with its own BM25."""

from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from api_helpers import add_document
from db_stack import DIMENSION, api_worker, stack_settings

from groundwork.config import Settings
from groundwork.db.pool import Pool
from groundwork.retrieval.indexes import IndexInfo, activate, ensure_index, window_spec
from groundwork.retrieval.pgvector_store import PgVectorStore

pytestmark = pytest.mark.db


@pytest.fixture
def settings(tmp_path: Path, database_url: str, monkeypatch: pytest.MonkeyPatch) -> Settings:
    return stack_settings(tmp_path, database_url, monkeypatch)


async def titles_found(client: httpx.AsyncClient) -> set[str]:
    response = await client.post("/api/ask", json={"question": "anvils"})
    assert response.status_code == 200, response.text
    return {passage["title"] for passage in response.json()["retrieved"]}


async def two_indexes(pool: Pool, settings: Settings) -> tuple[IndexInfo, IndexInfo]:
    spec = window_spec(400, 60, settings.embedding_model, DIMENSION)
    first = PgVectorStore(pool, await ensure_index(pool, spec))
    second = PgVectorStore(pool, await ensure_index(pool, replace(spec, name="second")))
    await add_document(first, "in the first", 1)
    await add_document(second, "in the second", 1)
    await activate(pool, first.index.id)
    return first.index, second.index


async def test_activating_an_index_moves_every_api_worker_to_it(
    settings: Settings, pool: Pool
) -> None:
    _, second = await two_indexes(pool, settings)

    async with api_worker(settings) as one, api_worker(settings) as other:
        assert await titles_found(other) == {"in the first"}

        await activate(pool, second.id)

        assert await titles_found(other) == {"in the second"}
        assert await titles_found(one) == {"in the second"}
        health = (await other.get("/api/health")).json()
        assert (health["active_index"], health["chunks"]) == ("second", 1)


async def test_bm25_follows_the_active_index(settings: Settings, pool: Pool) -> None:
    _, second = await two_indexes(pool, settings)

    async with api_worker(settings) as client:
        await titles_found(client)
        await activate(pool, second.id)

        response = await client.post("/api/ask", json={"question": "anvils"})

    [passage] = response.json()["retrieved"]
    assert passage["title"] == "in the second"
    assert passage["retrieval"]["sparse_rank"] == 1


async def test_an_index_of_another_embedder_is_never_searched(
    settings: Settings, pool: Pool
) -> None:
    """Activated behind the app's back (a script, say): the workers keep the index they have,
    since the configured model's vectors mean nothing in another model's space."""
    await two_indexes(pool, settings)
    spec = replace(window_spec(400, 60, "another/model", DIMENSION), name="foreign")
    foreign = PgVectorStore(pool, await ensure_index(pool, spec))
    await add_document(foreign, "foreign", 1)

    async with api_worker(settings) as client:
        await activate(pool, foreign.index.id)

        assert await titles_found(client) == {"in the first"}
