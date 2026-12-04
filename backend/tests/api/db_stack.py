"""A whole API worker on the Postgres test database: its own app, pool, BM25 caches and services,
as in its own process. Shared by the API tests that need one. No model is downloaded and no LLM is
called: the embedder is fake, and the relevance gate refuses every question first."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from groundwork import main
from groundwork.config import Settings
from groundwork.llm.fake import FakeLLM, as_task
from groundwork.llm.routing import LLMRouter
from groundwork.main import create_app
from groundwork.retrieval.embedder import FakeEmbedder

DIMENSION = FakeEmbedder().dimension


def fake_router(settings: Settings) -> LLMRouter:
    fake = FakeLLM([])
    return LLMRouter(
        {"answer": as_task(fake), "rewrite": as_task(fake, "rewrite")}, request_token_budget=10_000
    )


def stack_settings(tmp_path: Path, database_url: str, monkeypatch: pytest.MonkeyPatch) -> Settings:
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
async def api_worker(
    settings: Settings, user: str | None = "admin"
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings)
    headers = {"X-User": user} if user else {}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers
        ) as client,
    ):
        yield client
