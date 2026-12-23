"""The chunking lab's API (#80): indexes, the chunk viewer and compare. Admin only: anyone else
gets exactly what an unknown route gives."""

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from db_stack import DIMENSION, api_worker, stack_settings
from psycopg.types.json import Jsonb

from groundwork.config import Settings
from groundwork.db.pool import Pool
from groundwork.domain.models import Chunk, DocumentMeta
from groundwork.ingestion.jobs import INGEST_DOCUMENT
from groundwork.ingestion.pg_jobs import PgJobQueue
from groundwork.retrieval.embedder import FakeEmbedder
from groundwork.retrieval.indexes import (
    IndexInfo,
    activate,
    ensure_index,
    fail_index,
    finish_index,
    get_index_by_id,
    window_spec,
)
from groundwork.retrieval.pgvector_store import PgVectorStore

pytestmark = pytest.mark.db

WINDOW = {"chunk_tokens": 320, "chunk_overlap": 40}
SEMANTIC = {
    "breakpoint": "percentile",
    "threshold": 95,
    "buffer": 1,
    "min_tokens": 50,
    "max_tokens": 400,
}


@pytest.fixture
def settings(tmp_path: Path, database_url: str, monkeypatch: pytest.MonkeyPatch) -> Settings:
    return stack_settings(tmp_path, database_url, monkeypatch)


async def add(
    store: PgVectorStore, title: str, texts: Sequence[str], groups: tuple[str, ...] = ("everyone",)
) -> str:
    meta = DocumentMeta(
        title=title,
        collection_id="northwind",
        doc_type="policy",
        doc_date=None,
        filename=f"{title}.md",
        access_groups=groups,
    )
    chunks, start = [], 0
    for text in texts:
        chunks.append(Chunk("x", "x", text, ("Pay",), None, start, start + len(text)))
        start += len(text) + 1
    document = await store.add(
        meta, f"hash-{title}", chunks, FakeEmbedder().embed_documents(list(texts))
    )
    return document.doc_id


async def active_and_other(pool: Pool, settings: Settings) -> tuple[IndexInfo, IndexInfo]:
    spec = window_spec(400, 60, settings.embedding_model, DIMENSION)
    active = await ensure_index(pool, spec)
    other = await ensure_index(pool, replace(spec, name="window-200"))
    await activate(pool, active.id)
    await finish_index(pool, other.id, {"seconds": 3.5})
    return active, other


LAB_REQUESTS: list[tuple[str, str, dict[str, Any] | None]] = [
    ("GET", "/api/lab/indexes", None),
    ("POST", "/api/lab/indexes", {"chunker": "window", "chunker_params": WINDOW}),
    ("POST", "/api/lab/indexes/1/activate", None),
    ("POST", "/api/lab/indexes/1/retire", None),
    ("DELETE", "/api/lab/indexes/1", None),
    ("GET", "/api/lab/documents", None),
    ("GET", "/api/lab/chunks?document_id=1&index=1", None),
    ("POST", "/api/lab/compare", {"question": "pay", "index_a": 1, "index_b": 2}),
]


@pytest.mark.parametrize("user", ["alice", "hana", "mallory", None])
@pytest.mark.parametrize(("method", "path", "body"), LAB_REQUESTS)
async def test_the_lab_does_not_exist_for_anyone_but_an_admin(
    settings: Settings,
    pool: Pool,
    user: str | None,
    method: str,
    path: str,
    body: dict[str, Any] | None,
) -> None:
    await active_and_other(pool, settings)
    async with api_worker(settings, user) as client:
        lab = await client.request(method, path, json=body)
        unknown = await client.request(method, "/api/lab/no-such-route", json=body)

    assert lab.status_code == unknown.status_code == 404
    assert lab.json() == unknown.json() == {"detail": "Not Found"}
    assert lab.headers["content-type"] == unknown.headers["content-type"]


async def test_indexes_are_listed_with_their_counts_and_build(
    settings: Settings, pool: Pool
) -> None:
    active, _ = await active_and_other(pool, settings)
    await add(PgVectorStore(pool, active), "handbook", ["Pay day is the 25th.", "Bonus rules."])

    async with api_worker(settings) as client:
        listed = (await client.get("/api/lab/indexes")).json()

    by_name = {item["name"]: item for item in listed}
    assert by_name[active.name] | {"created_at": None} == {
        "id": active.id,
        "name": active.name,
        "chunker": "window",
        "chunker_params": {"chunk_tokens": 400, "chunk_overlap": 60},
        "contextualizer": "header",
        "contextualizer_params": {},
        "embedder_model": settings.embedding_model,
        "dimension": DIMENSION,
        "status": "ready",
        "is_active": True,
        # The server published the document when it started.
        "generation": 1,
        "chunks": 2,
        "documents": 1,
        "missing_documents": 0,
        "created_at": None,
        "error": None,
        "build": {
            "seconds": None,
            "llm_cost_usd": None,
            "llm_input_tokens": None,
            "llm_output_tokens": None,
            "sentences_embedded": None,
        },
        "job_id": None,
    }
    assert by_name["window-200"]["build"]["seconds"] == 3.5
    assert by_name["window-200"]["is_active"] is False
    assert by_name["window-200"]["missing_documents"] == 1


async def test_the_build_shows_what_chunking_and_context_cost(
    settings: Settings, pool: Pool
) -> None:
    _, other = await active_and_other(pool, settings)
    stats = {
        "seconds": 40.0,
        "chunking": {"sentences_embedded": 900, "embedding_tokens": 20000, "seconds": 4.0},
        "context": {"cost_usd": 0.12, "input_tokens": 50000, "output_tokens": 4000},
    }
    await finish_index(pool, other.id, stats)

    async with api_worker(settings) as client:
        listed = (await client.get("/api/lab/indexes")).json()

    [built] = [item for item in listed if item["id"] == other.id]
    assert built["build"] == {
        "seconds": 40.0,
        "llm_cost_usd": 0.12,
        "llm_input_tokens": 50000,
        "llm_output_tokens": 4000,
        "sentences_embedded": 900,
    }


async def test_creating_an_index_queues_its_build(settings: Settings, pool: Pool) -> None:
    await active_and_other(pool, settings)
    body = {
        "chunker": "semantic",
        "chunker_params": SEMANTIC,
        "contextualizer": "header+llm",
        "contextualizer_params": {"max_context_tokens": 80},
    }

    async with api_worker(settings) as client:
        response = await client.post("/api/lab/indexes", json=body)
        listed = (await client.get("/api/lab/indexes")).json()

    assert response.status_code == 202, response.text
    created = response.json()
    assert (created["status"], created["is_active"], created["chunks"]) == ("building", False, 0)
    assert (created["embedder_model"], created["dimension"]) == (
        settings.embedding_model,
        DIMENSION,
    )
    assert created["chunker_params"] == SEMANTIC
    job = await PgJobQueue(pool).get(created["job_id"])
    assert job is not None
    assert (job.kind, dict(job.payload), job.owner_id) == (
        "build_index",
        {"index_id": created["id"]},
        "admin",
    )
    assert [item["job_id"] for item in listed if item["id"] == created["id"]] == [job.job_id]


async def test_an_index_gets_a_name_from_its_spec_or_the_one_given(
    settings: Settings, pool: Pool
) -> None:
    await active_and_other(pool, settings)
    window = {"chunker": "window", "chunker_params": WINDOW, "contextualizer": "header"}

    async with api_worker(settings) as client:
        named = await client.post("/api/lab/indexes", json=window | {"name": "my-window"})
        derived = await client.post("/api/lab/indexes", json=window)
        again = await client.post("/api/lab/indexes", json=window)

    assert named.json()["name"] == "my-window"
    assert derived.json()["name"] == "window-320-o40-header-bge-small"
    # The same spec again is the same index, and its build is not queued twice.
    assert (again.json()["id"], again.json()["job_id"]) == (
        derived.json()["id"],
        derived.json()["job_id"],
    )


async def build_jobs(pool: Pool, index_id: int) -> list[str]:
    async with pool.connection() as connection:
        cursor = await connection.execute(
            "SELECT status FROM jobs WHERE kind = 'build_index' "
            "AND (payload->>'index_id')::int = %s ORDER BY created_at",
            (index_id,),
        )
        return [row[0] for row in await cursor.fetchall()]


@pytest.mark.parametrize("stopped", ["dead", "failed", "cancelled"])
async def test_the_same_spec_restarts_a_build_whose_job_stopped(
    settings: Settings, pool: Pool, stopped: str
) -> None:
    await active_and_other(pool, settings)
    body = {"chunker": "window", "chunker_params": WINDOW}

    async with api_worker(settings) as client:
        first = (await client.post("/api/lab/indexes", json=body)).json()
        # The job stopped and nothing has failed the index yet: it is still building.
        async with pool.connection() as connection:
            await connection.execute(
                "UPDATE jobs SET status = %s WHERE id = %s", (stopped, first["job_id"])
            )
        again = await client.post("/api/lab/indexes", json=body)

    assert again.status_code == 202
    assert (again.json()["id"], again.json()["status"]) == (first["id"], "building")
    assert again.json()["job_id"] != first["job_id"]
    assert await build_jobs(pool, first["id"]) == [stopped, "queued"]


async def test_the_same_spec_restarts_a_failed_build(settings: Settings, pool: Pool) -> None:
    await active_and_other(pool, settings)
    body = {"chunker": "window", "chunker_params": WINDOW}

    async with api_worker(settings) as client:
        first = (await client.post("/api/lab/indexes", json=body)).json()
        async with pool.connection() as connection:
            await connection.execute(
                "UPDATE jobs SET status = 'dead' WHERE id = %s", (first["job_id"],)
            )
        await fail_index(pool, first["id"], "The build stopped: its worker died.")
        again = (await client.post("/api/lab/indexes", json=body)).json()

    assert (again["status"], again["error"]) == ("building", None)
    assert await build_jobs(pool, first["id"]) == ["dead", "queued"]


async def test_two_creates_at_once_queue_one_rebuild(settings: Settings, pool: Pool) -> None:
    _, other = await active_and_other(pool, settings)
    await fail_index(pool, other.id, "The embedder ran out of memory.")
    body = {"chunker": "window", "chunker_params": {"chunk_tokens": 200, "chunk_overlap": 60}}
    body |= {"name": other.name}
    # window-200 was made with 400/60 by active_and_other: give it the spec it is asked for.
    async with pool.connection() as connection:
        await connection.execute(
            "UPDATE indexes SET chunker_params = %s WHERE id = %s",
            (Jsonb(body["chunker_params"]), other.id),
        )

    async with api_worker(settings) as client:
        responses = await asyncio.gather(
            *[client.post("/api/lab/indexes", json=body) for _ in range(4)]
        )

    assert [r.status_code for r in responses] == [202] * 4, [r.text for r in responses]
    assert await build_jobs(pool, other.id) == ["queued"]
    assert len({r.json()["job_id"] for r in responses}) == 1


async def test_a_name_taken_by_another_spec_is_a_conflict(settings: Settings, pool: Pool) -> None:
    await active_and_other(pool, settings)
    body = {"chunker": "window", "chunker_params": WINDOW, "name": "window-200"}

    async with api_worker(settings) as client:
        response = await client.post("/api/lab/indexes", json=body)

    assert response.status_code == 409


@pytest.mark.parametrize(
    "body",
    [
        {"chunker": "fixed", "chunker_params": WINDOW},
        {"chunker": "window", "chunker_params": {"chunk_tokens": 0, "chunk_overlap": 0}},
        {"chunker": "window", "chunker_params": {"chunk_tokens": 100, "chunk_overlap": 100}},
        {"chunker": "window", "chunker_params": WINDOW | {"size": 3}},
        {"chunker": "semantic", "chunker_params": SEMANTIC | {"breakpoint": "gradient"}},
        {"chunker": "semantic", "chunker_params": SEMANTIC | {"buffer": 2}},
        {"chunker": "semantic", "chunker_params": SEMANTIC | {"min_tokens": 500}},
        {"chunker": "window", "chunker_params": WINDOW, "contextualizer": "summary"},
        {
            "chunker": "window",
            "chunker_params": WINDOW,
            "contextualizer": "header",
            "contextualizer_params": {"max_context_tokens": 80},
        },
    ],
)
async def test_bad_parameters_are_refused(
    settings: Settings, pool: Pool, body: dict[str, Any]
) -> None:
    await active_and_other(pool, settings)

    async with api_worker(settings) as client:
        response = await client.post("/api/lab/indexes", json=body)
        listed = (await client.get("/api/lab/indexes")).json()

    assert response.status_code == 422
    assert len(listed) == 2


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            {"chunker": "window", "chunker_params": {"chunk_tokens": 100, "chunk_overlap": 100}},
            "chunk_overlap must be smaller than chunk_tokens",
        ),
        (
            {"chunker": "semantic", "chunker_params": SEMANTIC | {"buffer": 2}},
            "buffer must be at most 1, got 2",
        ),
        (
            {
                "chunker": "window",
                "chunker_params": WINDOW,
                "contextualizer": "llm",
                "contextualizer_params": {"max_context_tokens": 0},
            },
            "max_context_tokens must be a positive whole number, not 0",
        ),
    ],
)
async def test_parameters_are_checked_by_the_builders_and_their_message_returned(
    settings: Settings, pool: Pool, body: dict[str, Any], message: str
) -> None:
    await active_and_other(pool, settings)

    async with api_worker(settings) as client:
        response = await client.post("/api/lab/indexes", json=body)

    assert response.status_code == 422
    assert response.json() == {"detail": message}


async def test_activating_a_ready_index_moves_the_app_to_it(settings: Settings, pool: Pool) -> None:
    active, other = await active_and_other(pool, settings)

    async with api_worker(settings) as client:
        response = await client.post(f"/api/lab/indexes/{other.id}/activate")
        health = (await client.get("/api/health")).json()

    assert response.status_code == 200
    assert (response.json()["id"], response.json()["is_active"]) == (other.id, True)
    assert health["active_index"] == "window-200"
    previous = await get_index_by_id(pool, active.id)
    assert previous is not None and not previous.is_active


async def test_an_index_that_lacks_documents_is_not_activated_but_rebuilt(
    settings: Settings, pool: Pool
) -> None:
    """Uploads go to the active index only: activating one built before them would take them out
    of search and the library."""
    active, other = await active_and_other(pool, settings)
    await add(PgVectorStore(pool, active), "uploaded since", ["Pay day is the 25th."])

    async with api_worker(settings) as client:
        refused = await client.post(f"/api/lab/indexes/{other.id}/activate")
        rebuilt = await client.post(
            "/api/lab/indexes",
            json={
                "chunker": other.spec.chunker,
                "chunker_params": dict(other.spec.chunker_params),
                "name": other.name,
            },
        )
        health = (await client.get("/api/health")).json()

    assert refused.status_code == 409
    assert "lacks 1 of the active index's documents" in refused.json()["detail"]
    assert health["active_index"] == active.name
    assert (rebuilt.json()["id"], rebuilt.json()["status"]) == (other.id, "building")
    assert len(await build_jobs(pool, other.id)) == 1


async def test_a_document_the_build_skipped_does_not_hold_an_index_back(
    settings: Settings, pool: Pool
) -> None:
    active, other = await active_and_other(pool, settings)
    doc_id = await add(PgVectorStore(pool, active), "its file is gone", ["Pay day."])
    await finish_index(pool, other.id, {"skipped_ids": [doc_id]})

    async with api_worker(settings) as client:
        response = await client.post(f"/api/lab/indexes/{other.id}/activate")

    assert response.status_code == 200


async def test_an_index_is_not_activated_while_an_upload_is_indexed(
    settings: Settings, pool: Pool
) -> None:
    """The upload is being written to the index active when its job started."""
    _, other = await active_and_other(pool, settings)
    queue = PgJobQueue(pool)
    await queue.enqueue(INGEST_DOCUMENT, {}, owner_id=None)
    assert await queue.claim("worker") is not None

    async with api_worker(settings) as client:
        response = await client.post(f"/api/lab/indexes/{other.id}/activate")

    assert response.status_code == 409
    assert "An upload is being indexed" in response.json()["detail"]


async def test_an_index_of_another_embedder_cannot_be_activated(
    settings: Settings, pool: Pool
) -> None:
    active, _ = await active_and_other(pool, settings)
    spec = window_spec(400, 60, "another/model", DIMENSION)
    foreign = await ensure_index(pool, spec)
    await finish_index(pool, foreign.id, {})

    async with api_worker(settings) as client:
        response = await client.post(f"/api/lab/indexes/{foreign.id}/activate")
        health = (await client.get("/api/health")).json()

    assert response.status_code == 409
    assert "another/model" in response.json()["detail"]
    assert health["active_index"] == active.name


@pytest.mark.parametrize("state", ["building", "failed", "retired"])
async def test_only_a_ready_index_can_be_activated(
    settings: Settings, pool: Pool, state: str
) -> None:
    await active_and_other(pool, settings)
    spec = replace(window_spec(400, 60, settings.embedding_model, DIMENSION), name=state)
    index = await ensure_index(pool, spec)
    if state == "failed":
        await fail_index(pool, index.id, "boom")
    if state == "retired":
        await finish_index(pool, index.id, {})
    async with api_worker(settings) as client:
        if state == "retired":
            await client.post(f"/api/lab/indexes/{index.id}/retire")
        response = await client.post(f"/api/lab/indexes/{index.id}/activate")

    assert response.status_code == 409


async def test_the_active_index_cannot_be_retired_or_deleted(
    settings: Settings, pool: Pool
) -> None:
    active, _ = await active_and_other(pool, settings)

    async with api_worker(settings) as client:
        retire = await client.post(f"/api/lab/indexes/{active.id}/retire")
        delete = await client.delete(f"/api/lab/indexes/{active.id}")

    assert (retire.status_code, delete.status_code) == (409, 409)


async def test_an_index_is_deleted_only_once_retired(settings: Settings, pool: Pool) -> None:
    _, other = await active_and_other(pool, settings)
    await add(PgVectorStore(pool, other), "handbook", ["Pay day is the 25th."])

    async with api_worker(settings) as client:
        ready = await client.delete(f"/api/lab/indexes/{other.id}")
        retired = await client.post(f"/api/lab/indexes/{other.id}/retire")
        deleted = await client.delete(f"/api/lab/indexes/{other.id}")
        missing = await client.delete(f"/api/lab/indexes/{other.id}")

    assert ready.status_code == 409
    assert (retired.status_code, retired.json()["status"]) == (200, "retired")
    assert deleted.status_code == 204
    assert missing.status_code == 404
    assert await get_index_by_id(pool, other.id) is None


async def test_a_failed_index_can_be_deleted(settings: Settings, pool: Pool) -> None:
    _, other = await active_and_other(pool, settings)
    await fail_index(pool, other.id, "The embedder ran out of memory.")

    async with api_worker(settings) as client:
        listed = (await client.get("/api/lab/indexes")).json()
        deleted = await client.delete(f"/api/lab/indexes/{other.id}")

    [failed] = [item for item in listed if item["id"] == other.id]
    assert (failed["status"], failed["error"]) == ("failed", "The embedder ran out of memory.")
    assert deleted.status_code == 204


async def test_unknown_indexes_are_404(settings: Settings, pool: Pool) -> None:
    await active_and_other(pool, settings)

    async with api_worker(settings) as client:
        responses = [
            await client.post("/api/lab/indexes/999/activate"),
            await client.post("/api/lab/indexes/999/retire"),
            await client.delete("/api/lab/indexes/999"),
        ]

    assert [r.status_code for r in responses] == [404, 404, 404]


def titles(response: httpx.Response) -> list[str]:
    assert response.status_code == 200, response.text
    return [item["title"] for item in response.json()]


async def test_the_document_picker_finds_every_document(settings: Settings, pool: Pool) -> None:
    active, other = await active_and_other(pool, settings)
    await add(PgVectorStore(pool, active), "handbook", ["Pay day is the 25th."])
    await add(PgVectorStore(pool, other), "salary bands", ["Bands for 2026."], ("hr",))
    await add(PgVectorStore(pool, other), "filip's slip", ["Pay slip."], ("private:filip",))

    async with api_worker(settings) as client:
        every = await client.get("/api/lab/documents")
        some = await client.get("/api/lab/documents", params={"q": "SALARY"})
        none = await client.get("/api/lab/documents", params={"collection": "sec-10k"})

    assert titles(every) == ["filip's slip", "handbook", "salary bands"]
    assert titles(some) == ["salary bands"]
    assert titles(none) == []


async def test_the_chunk_viewer_shows_a_document_under_two_indexes(
    settings: Settings, pool: Pool
) -> None:
    active, other = await active_and_other(pool, settings)
    doc_id = await add(PgVectorStore(pool, active), "handbook", ["Pay day is the 25th.", "Bonus."])
    await add(PgVectorStore(pool, other), "handbook", ["Pay day is the 25th. Bonus."])
    async with pool.connection() as connection:
        await connection.execute(
            "UPDATE chunks SET token_count = 4 + ordinal * 2, cut_distance = 0.4, "
            "context = 'Where pay is set.' "
            "WHERE index_id = %s",
            (active.id,),
        )

    async with api_worker(settings) as client:
        response = await client.get(
            "/api/lab/chunks", params={"document_id": doc_id, "index": [active.id, other.id]}
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["document"] == {
        "id": doc_id,
        "title": "handbook",
        "collection": "northwind",
        "length": 27,
    }
    first, second = body["indexes"]
    assert (first["index_id"], first["name"]) == (active.id, active.name)
    assert first["chunks"][1] == {
        "ordinal": 1,
        "text": "Bonus.",
        "context": "Where pay is set.",
        "section_path": ["Pay"],
        "char_start": 21,
        "char_end": 27,
        "token_count": 6,
        "cut_distance": pytest.approx(0.4),
    }
    assert first["stats"] == {"count": 2, "avg_tokens": 5.0, "min_tokens": 4, "max_tokens": 6}
    assert [c["text"] for c in second["chunks"]] == ["Pay day is the 25th. Bonus."]
    assert second["stats"] == {
        "count": 1,
        "avg_tokens": None,
        "min_tokens": None,
        "max_tokens": None,
    }


@pytest.mark.parametrize(
    "params", [{"document_id": "999", "index": 1}, {"document_id": "abc", "index": 1}]
)
async def test_the_chunk_viewer_404s_an_unknown_document(
    settings: Settings, pool: Pool, params: dict[str, Any]
) -> None:
    active, _ = await active_and_other(pool, settings)
    params = params | {"index": active.id}

    async with api_worker(settings) as client:
        response = await client.get("/api/lab/chunks", params=params)

    assert response.status_code == 404


async def test_the_chunk_viewer_404s_an_unknown_index(settings: Settings, pool: Pool) -> None:
    active, _ = await active_and_other(pool, settings)
    doc_id = await add(PgVectorStore(pool, active), "handbook", ["Pay day is the 25th."])

    async with api_worker(settings) as client:
        response = await client.get(
            "/api/lab/chunks", params={"document_id": doc_id, "index": [active.id, 999]}
        )

    assert response.status_code == 404


async def restricted_library(pool: Pool, settings: Settings) -> tuple[IndexInfo, IndexInfo]:
    """Both indexes hold an open handbook and HR's salary bands, which match the question best."""
    active, other = await active_and_other(pool, settings)
    for index in (active, other):
        store = PgVectorStore(pool, index)
        await add(store, "handbook", ["The handbook mentions pay once."])
        await add(store, "salary bands", ["Pay bands: pay pay pay for 2026."], ("hr",))
    return active, other


def compare_body(a: IndexInfo, b: IndexInfo, **fields: Any) -> dict[str, Any]:
    return {"question": "pay bands", "index_a": a.id, "index_b": b.id, "mode": "hybrid"} | fields


@pytest.mark.parametrize("mode", ["reranked", "hybrid", "dense", "sparse"])
async def test_compare_searches_with_the_chosen_user_s_access(
    settings: Settings, pool: Pool, mode: str
) -> None:
    active, other = await restricted_library(pool, settings)

    async with api_worker(settings) as client:
        as_alice = await client.post(
            "/api/lab/compare", json=compare_body(active, other, as_user="alice", mode=mode)
        )
        as_hana = await client.post(
            "/api/lab/compare", json=compare_body(active, other, as_user="hana", mode=mode)
        )

    assert as_alice.status_code == 200, as_alice.text
    for side in ("a", "b"):
        alice = {p["title"] for p in as_alice.json()[side]["passages"]}
        hana = {p["title"] for p in as_hana.json()[side]["passages"]}
        assert alice == {"handbook"}
        assert hana == {"handbook", "salary bands"}


async def test_compare_shows_each_passage_s_positions_and_evidence(
    settings: Settings, pool: Pool
) -> None:
    active, other = await restricted_library(pool, settings)
    body = compare_body(active, other, as_user="hana", evidence=r"Pay bands:\s+pay")

    async with api_worker(settings) as client:
        response = await client.post("/api/lab/compare", json=body)

    side = response.json()["a"]
    assert (side["index_id"], side["name"]) == (active.id, active.name)
    assert side["latency_ms"] >= 0 and side["best_similarity"] is not None
    bands = next(p for p in side["passages"] if p["title"] == "salary bands")
    assert bands["evidence"] is True
    assert side["evidence_rank"] == bands["rank"]
    assert bands["sparse_rank"] == 1 and bands["dense_rank"] is not None
    assert bands["rerank_rank"] is None
    assert bands["section"] == "Pay"
    assert (bands["char_start"], bands["excerpt"]) == (0, "Pay bands: pay pay pay for 2026.")
    assert response.json()["b"]["index_id"] == other.id


async def test_compare_refuses_an_unknown_user_and_a_bad_pattern(
    settings: Settings, pool: Pool
) -> None:
    active, other = await restricted_library(pool, settings)

    async with api_worker(settings) as client:
        nobody = await client.post(
            "/api/lab/compare", json=compare_body(active, other, as_user="mallory")
        )
        pattern = await client.post(
            "/api/lab/compare", json=compare_body(active, other, as_user="alice", evidence="(")
        )

    assert (nobody.status_code, pattern.status_code) == (422, 422)


async def test_compare_needs_both_indexes_on_the_configured_embedder(
    settings: Settings, pool: Pool
) -> None:
    active, _ = await restricted_library(pool, settings)
    foreign = await ensure_index(pool, window_spec(400, 60, "another/model", DIMENSION))

    async with api_worker(settings) as client:
        mixed = await client.post(
            "/api/lab/compare", json=compare_body(active, foreign, as_user="alice")
        )
        missing = await client.post(
            "/api/lab/compare", json=compare_body(active, replace(active, id=999), as_user="alice")
        )

    assert (mixed.status_code, missing.status_code) == (409, 404)
