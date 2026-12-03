import asyncio

from api_helpers import add_document
from fastapi import FastAPI
from fastapi.testclient import TestClient

from groundwork.retrieval.memory_store import MemoryStore


def test_health_reports_configuration(app: FastAPI) -> None:
    response = TestClient(app).get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "llm_provider": "openai_compatible",
        "embedder": "BAAI/bge-small-en-v1.5",
        "documents": None,
        "chunks": None,
        "active_index": "memory",
    }


def test_health_counts_what_is_indexed(app: FastAPI, store: MemoryStore) -> None:
    asyncio.run(add_document(store, "ACME Corp · Form 10-K", 2))

    body = TestClient(app, headers={"X-User": "admin"}).get("/api/health").json()

    assert body["documents"] == 1
    assert body["chunks"] == 2


def test_health_hides_the_counts_from_everyone_but_an_admin(
    app: FastAPI, store: MemoryStore
) -> None:
    """The counts cover every user's documents, so they would reveal ones alice can't see."""
    asyncio.run(add_document(store, "Payroll", 2, access_groups=("finance",)))

    for headers in ({}, {"X-User": "alice"}, {"X-User": "nobody"}):
        body = TestClient(app, headers=headers).get("/api/health").json()
        assert (body["documents"], body["chunks"]) == (None, None), headers
