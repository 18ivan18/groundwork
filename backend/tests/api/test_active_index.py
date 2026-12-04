"""The active index follows across processes (#78): after one API worker activates an index, the
next search in every other worker uses it, with its own BM25."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from api_helpers import add_document
from pydantic import SecretStr

from groundwork import main
from groundwork.config import Settings
from groundwork.db.pool import Pool
from groundwork.llm.fake import FakeLLM, as_task
from groundwork.llm.routing import LLMRouter
from groundwork.main import create_app
from groundwork.retrieval.embedder import FakeEmbedder
from groundwork.retrieval.indexes import IndexInfo, activate, ensure_index, window_spec
from groundwork.retrieval.pgvector_store import PgVectorStore

pytestmark = pytest.mark.db

DIMENSION = FakeEmbedder().dimension


def fake_router(settings: Settings) -> LLMRouter:
    """No LLM is called: the relevance gate refuses every question first."""
    fake = FakeLLM([])
    return LLMRouter(
        {"answer": as_task(fake), "rewrite": as_task(fake, "rewrite")}, request_token_budget=10_000
    )


@pytest.fixture
def settings(tmp_path: Path, database_url: str, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setattr(main, "build_embedder", lambda settings: FakeEmbedder())
    monkeypatch.setattr(main, "build_router", fake_router)
    return Settings(
        _env_file=None,
        data_dir=tmp_path,
        database_url=database_url,
        llm_api_key=SecretStr("any"),
        reranker_model="",
        # Above any similarity: the gate refuses, and `retrieved` shows what search found.
        min_relevance=1.1,
    )


@asynccontextmanager
async def api_worker(settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    """One API worker: its own app, pool, BM25 cache and services, as in its own process."""
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"X-User": "admin"},
        ) as client,
    ):
        yield client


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
