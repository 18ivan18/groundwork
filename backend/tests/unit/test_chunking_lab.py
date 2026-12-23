"""The chunking lab runner (M6): its matrix, the indexes it builds in the eval database, and its
report."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import run_answer_eval
import run_chunking_lab as lab
import yaml
from build_helpers import contextualize_task
from collection_builder import doc, write_collection
from pydantic import ValidationError

from groundwork.config import Settings
from groundwork.db.databases import WrongDatabaseError, eval_database_url, open_eval_database
from groundwork.db.pool import Pool, open_pool
from groundwork.ingestion.corpora_bundle import LOCAL_CORPORA_ENV
from groundwork.llm.base import RateLimitError
from groundwork.llm.fake import FakeLLM
from groundwork.llm.routing import LLMRouter
from groundwork.retrieval.embedder import FakeEmbedder
from groundwork.retrieval.indexes import (
    IndexListing,
    IndexSpec,
    activate,
    ensure_index,
    list_indexes,
)

MATRIX = {
    "collections": ["engineering", "northwind"],
    "configs": [
        {
            "name": "base",
            "baseline": True,
            "chunker": "window",
            "chunker_params": {"chunk_tokens": 400, "chunk_overlap": 60},
        },
        {
            "name": "sem",
            "chunker": "semantic",
            "chunker_params": {
                "breakpoint": "percentile",
                "threshold": 95,
                "buffer": 1,
                "min_tokens": 64,
                "max_tokens": 320,
            },
        },
        {
            "name": "sem-llm",
            "best_of": ["sem"],
            "contextualizer": "header+llm",
            "contextualizer_params": {"max_context_tokens": 80},
            "collections": ["northwind"],
        },
    ],
}


def write_matrix(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "matrix.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_a_matrix_lists_each_configuration_with_its_collections(tmp_path: Path) -> None:
    matrix = lab.load_matrix(write_matrix(tmp_path, MATRIX))

    assert [config.name for config in matrix.configs] == ["base", "sem", "sem-llm"]
    assert matrix.baseline.name == "base"
    assert matrix.collections_of(matrix.config("base")) == ("engineering", "northwind")
    assert matrix.collections_of(matrix.config("sem-llm")) == ("northwind",)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m["configs"].append(dict(m["configs"][1])), "twice"),
        (lambda m: m["configs"][1].update(baseline=True), "one baseline"),
        (lambda m: m["configs"][2].update(best_of=["nope"]), "nope"),
        (lambda m: m["configs"][2].update(collections=["books"]), "books"),
        (lambda m: m["configs"][1].pop("chunker"), "chunker"),
    ],
)
def test_a_matrix_that_cannot_run_is_refused(tmp_path: Path, change: object, message: str) -> None:
    data = yaml.safe_load(yaml.safe_dump(MATRIX))
    change(data)  # type: ignore[operator]
    with pytest.raises((ValidationError, ValueError), match=message):
        lab.load_matrix(write_matrix(tmp_path, data))


def test_the_committed_matrix_runs_llm_contexts_on_northwind_and_engineering_only() -> None:
    matrix = lab.load_matrix(lab.MATRIX)

    assert matrix.baseline.name == "window-400-header"
    for config in matrix.configs:
        collections = set(matrix.collections_of(config))
        if "llm" in config.contextualizer:
            assert collections == {"northwind", "engineering"}
        else:
            assert collections == {"books", "engineering", "northwind", "sec-10k"}
    models = {matrix.config(name).embedder.model for name in matrix.embedder_comparison}
    assert models == {"BAAI/bge-small-en-v1.5", "Qwen/Qwen3-Embedding-0.6B"}


def test_a_configuration_is_an_index_named_after_it(tmp_path: Path) -> None:
    matrix = lab.load_matrix(write_matrix(tmp_path, MATRIX))

    spec = lab.index_spec(matrix.config("base"), dimension=384)

    assert spec == IndexSpec(
        name="base",
        chunker="window",
        chunker_params={"chunk_tokens": 400, "chunk_overlap": 60},
        contextualizer="header",
        contextualizer_params={},
        embedder_model="BAAI/bge-small-en-v1.5",
        dimension=384,
    )


def test_best_of_takes_the_chunking_of_the_best_configuration_it_names(tmp_path: Path) -> None:
    matrix = lab.load_matrix(write_matrix(tmp_path, MATRIX))

    resolved = matrix.resolve(matrix.config("sem-llm"), best="sem")
    spec = lab.index_spec(resolved, dimension=384)

    assert spec.chunker == "semantic"
    assert spec.chunker_params["threshold"] == 95
    assert spec.contextualizer == "header+llm"
    assert spec.name == "sem-llm"


# Running the lab: the eval database only, resumable, stopping on a rate limit.

QUESTIONS = [
    {
        "id": "n1",
        "collection": "northwind",
        "question": "How long is parental leave?",
        "type": "single",
        "documents": ["leave-md"],
        "evidence": ["twenty weeks"],
    },
    {
        "id": "e1",
        "collection": "engineering",
        "question": "How do I page the on call engineer?",
        "type": "single",
        "documents": ["paging-md"],
        "evidence": ["press the red button"],
    },
    {
        "id": "u1",
        "collection": "northwind",
        "question": "What is the boiling point of mercury?",
        "type": "unanswerable_off_topic",
        "absent": "mercury",
    },
]


class CountingEmbedder(FakeEmbedder):
    """Counts the document texts it embeds: none means nothing was built."""

    def __init__(self) -> None:
        super().__init__()
        self.documents = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents += len(texts)
        return super().embed_documents(texts)


@pytest.fixture
def lab_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, database_url: str) -> Path:
    """Local corpora of two collections, the questions, and the test database as the app's."""
    raw = tmp_path / "data" / "raw"
    write_collection(
        raw,
        "northwind",
        [doc("leave.md", title="Parental leave"), doc("travel.md", title="Travel")],
        texts={
            "leave.md": "Parental leave lasts twenty weeks for every parent. " * 20,
            "travel.md": "Book travel through the portal and keep receipts. " * 20,
        },
    )
    write_collection(
        raw,
        "engineering",
        [doc("paging.md", title="Paging")],
        texts={"paging.md": "To page the on call engineer, press the red button. " * 20},
    )
    (tmp_path / "questions.jsonl").write_text("\n".join(map(json.dumps, QUESTIONS)))
    monkeypatch.setattr(lab, "EVAL_DIR", tmp_path)
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(LOCAL_CORPORA_ENV, "local")
    monkeypatch.setenv("RERANKER_MODEL", "")
    return tmp_path


def small_matrix(*extra: dict[str, Any]) -> lab.Matrix:
    return lab.Matrix.model_validate(
        {
            "collections": ["engineering", "northwind"],
            "configs": [
                {
                    "name": "base",
                    "baseline": True,
                    "chunker": "window",
                    "chunker_params": {"chunk_tokens": 60, "chunk_overlap": 10},
                },
                {
                    "name": "small",
                    "chunker": "window",
                    "chunker_params": {"chunk_tokens": 30, "chunk_overlap": 5},
                },
                *extra,
            ],
            "sweeps": {"rrf_k": [10, 60], "rerank_candidates": [10]},
        }
    )


async def empty_eval(database_url: str) -> None:
    opened = await open_eval_database(database_url)
    await opened.close()


async def eval_indexes(database_url: str) -> dict[str, IndexListing]:
    opened = await open_pool(eval_database_url(database_url))
    try:
        return {listing.index.name: listing for listing in await list_indexes(opened)}
    finally:
        await opened.close()


async def app_data(pool: Pool) -> dict[str, list[Any]]:
    async with pool.connection() as connection:
        return {
            table: await (
                await connection.execute(f"SELECT t::text FROM {table} t ORDER BY 1")
            ).fetchall()
            for table in ("indexes", "documents", "chunks", "collections")
        }


async def run(
    env: Path,
    matrix: lab.Matrix,
    embedder: FakeEmbedder,
    monkeypatch: pytest.MonkeyPatch,
    **options: Any,
) -> list[dict[str, Any]]:
    monkeypatch.setattr(lab, "build_embedder", lambda settings: embedder)
    records = env / "runs.jsonl"
    await lab.run_lab(
        Settings(), matrix, records_path=records, report_path=env / "results.md", **options
    )
    return [json.loads(line) for line in records.read_text().splitlines()]


@pytest.mark.db
async def test_the_lab_builds_in_the_eval_database_and_never_touches_the_app_or_its_active_index(
    pool: Pool, lab_env: Path, database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = await ensure_index(
        pool, IndexSpec(name="base", chunker="window", embedder_model="fake", dimension=64)
    )
    await activate(pool, app.id)
    before = await app_data(pool)
    await empty_eval(database_url)

    records = await run(lab_env, small_matrix(), CountingEmbedder(), monkeypatch)

    assert await app_data(pool) == before
    built = await eval_indexes(database_url)
    assert set(built) == {"base", "small"}
    assert not any(listing.index.is_active for listing in built.values())
    assert {listing.index.status for listing in built.values()} == {"ready"}
    assert {r["name"] for r in records if r["type"] == "config"} == {"base", "small"}
    report = (lab_env / "results.md").read_text()
    assert "base" in report and "small" in report


@pytest.mark.db
async def test_the_lab_refuses_to_run_in_the_apps_database(pool: Pool, database_url: str) -> None:
    with pytest.raises(WrongDatabaseError):
        await lab.check_eval_database(pool, database_url)


@pytest.mark.db
async def test_an_index_built_with_the_same_spec_is_reused_not_rebuilt(
    pool: Pool, lab_env: Path, database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await empty_eval(database_url)
    await run(lab_env, small_matrix(), CountingEmbedder(), monkeypatch)
    first = await eval_indexes(database_url)

    again = CountingEmbedder()
    records = await run(lab_env, small_matrix(), again, monkeypatch)

    assert again.documents == 0
    assert await eval_indexes(database_url) == first
    latest = {r["name"]: r for r in records if r["type"] == "config"}
    assert latest["base"]["reused"] is True


@pytest.mark.db
async def test_only_and_collections_narrow_what_is_built_and_measured(
    pool: Pool, lab_env: Path, database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await empty_eval(database_url)

    records = await run(
        lab_env,
        small_matrix(),
        CountingEmbedder(),
        monkeypatch,
        only={"small"},
        collections={"northwind"},
    )

    assert set(await eval_indexes(database_url)) == {"small"}
    [record] = [r for r in records if r["type"] == "config"]
    assert set(record["ranks"]) == {"northwind"}


@pytest.mark.db
async def test_a_daily_rate_limit_stops_that_configuration_and_the_rest_still_run(
    pool: Pool, lab_env: Path, database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await empty_eval(database_url)
    capped = FakeLLM([RateLimitError("Rate limited", status=429, retry_after=3600.0)])
    router = LLMRouter(
        tasks={"contextualize": contextualize_task(capped)}, request_token_budget=10_000
    )
    llm_config = {
        "name": "llm",
        "chunker": "window",
        "chunker_params": {"chunk_tokens": 60, "chunk_overlap": 10},
        "contextualizer": "header+llm",
        "collections": ["northwind"],
    }

    records = await run(
        lab_env, small_matrix(llm_config), CountingEmbedder(), monkeypatch, router=router
    )

    latest = {r["name"]: r for r in records if r["type"] == "config"}
    assert "rate limit" in latest["llm"]["stopped"]
    assert latest["llm"]["ranks"] == {}
    assert latest["base"]["stopped"] is None
    assert (await eval_indexes(database_url))["llm"].index.status == "failed"


# The report


def config_record(name: str, ranks: dict[str, list[list[int | None]]], **fields: Any) -> dict:
    """A measured configuration whose three modes found the evidence at the same ranks."""
    record: dict[str, Any] = {
        "type": "config",
        "name": name,
        "chunker": "window",
        "chunker_params": {"chunk_tokens": 400, "chunk_overlap": 60},
        "contextualizer": "header",
        "contextualizer_params": {},
        "embedder": {"provider": "fastembed", "model": "BAAI/bge-small-en-v1.5"},
        "collections": list(ranks),
        "reused": False,
        "stopped": None,
        "build": {
            c: {
                "documents": 2,
                "chunks": 10,
                "seconds": 1.5,
                "embedding_seconds": 1.0,
                "chunking": {"sentences_embedded": 0},
                "context": {"llm_calls": 0, "cache_hits": 0, "cost_usd": 0.0},
            }
            for c in ranks
        },
        "ranks": {c: {m: r for m in ("dense", "hybrid", "reranked")} for c, r in ranks.items()},
        "latency_ms": {"dense": 12.0, "hybrid": 20.0, "reranked": 80.0},
        "gate": {"answerable": [0.7, 0.8], "off_topic": [0.4], "in_domain": [0.75]},
    }
    return record | fields


def report_matrix() -> lab.Matrix:
    return small_matrix(
        {
            "name": "llm",
            "chunker": "window",
            "chunker_params": {"chunk_tokens": 60, "chunk_overlap": 10},
            "contextualizer": "header+llm",
            "collections": ["northwind"],
        }
    )


def test_the_report_puts_each_collections_best_configuration_beside_the_baseline() -> None:
    records = [
        config_record("base", {"northwind": [[3], [None]], "engineering": [[1]]}),
        config_record("small", {"northwind": [[1], [2]], "engineering": [[2]]}),
    ]

    report = lab.render_report(report_matrix(), records, "corpora-v1")

    headline = report.split("## Headline")[1].split("\n## ")[0]
    # northwind: baseline S@1 0.00, S@6 0.50, MRR (1/3)/2; small S@1 0.50, S@6 1.00, MRR 0.75.
    assert "| northwind | 2 | 0.00 | 0.50 | 0.167 | small | 0.50 | 1.00 | 0.750 |" in headline
    # engineering: the baseline is best.
    assert "| engineering | 1 | 1.00 | 1.00 | 1.000 | base | 1.00 | 1.00 | 1.000 |" in headline


def test_the_report_shows_ingest_cost_and_why_a_configuration_stopped() -> None:
    llm_build = {
        "northwind": {
            "documents": 2,
            "chunks": 12,
            "seconds": 90.0,
            "embedding_seconds": 2.0,
            "chunking": {"sentences_embedded": 0},
            "context": {
                "llm_calls": 10,
                "cache_hits": 2,
                "input_tokens": 5000,
                "output_tokens": 400,
                "cost_usd": 0.0123,
            },
        }
    }
    records = [
        config_record("base", {"northwind": [[1]]}),
        config_record(
            "llm",
            {},
            build=llm_build,
            stopped="Stopped by a rate limit, retry after 3600s",
            collections=["northwind"],
        ),
    ]

    report = lab.render_report(report_matrix(), records, "corpora-v1")

    cost = report.split("## Ingest cost")[1].split("\n## ")[0]
    row = next(line for line in cost.splitlines() if line.startswith("| llm "))
    assert "| 12 | 90 |" in row
    assert "| 10 | 2 | 5,000 | 400 | $0.0123 |" in row
    assert "Stopped by a rate limit, retry after 3600s" in report


def test_a_partial_build_is_never_the_best_configuration_and_is_marked_partial() -> None:
    records = [
        config_record("base", {"northwind": [[2]]}),
        # Built northwind, then stopped on engineering: it scores best on northwind.
        config_record(
            "llm",
            {"northwind": [[1]]},
            stopped="The build failed: engineering/architecture-cgroups: LLMError",
            collections=["northwind", "engineering"],
        ),
    ]

    report = lab.render_report(report_matrix(), records, "corpora-v1")

    headline = report.split("## Headline")[1].split("\n## ")[0]
    assert "| northwind | 1 | 0.00 | 1.00 | 0.500 | base | 0.00 | 1.00 | 0.500 |" in headline
    assert "llm" not in headline.split("|---|")[1]
    cost = report.split("## Ingest cost")[1].split("\n## ")[0]
    assert "| partial |" in next(line for line in cost.splitlines() if line.startswith("| llm "))
    northwind = report.split("### northwind")[1].split("\n### ")[0]
    assert "| llm (partial) | 10 | reranked | 1.00 |" in northwind


def test_the_report_suggests_a_min_relevance_between_off_topic_and_answerable_scores() -> None:
    assert lab.suggest_min_relevance([0.70, 0.80], [0.40, 0.50]) == 0.6
    assert lab.suggest_min_relevance([0.45, 0.80], [0.50]) is None


def test_the_report_lists_the_sweeps() -> None:
    records = [
        config_record("base", {"northwind": [[1]]}),
        {
            "type": "sweep",
            "config": "base",
            "mode": "reranked",
            "rrf_k": 10,
            "candidates": 20,
            "ranks": {"northwind": [[2], [None]]},
        },
    ]

    report = lab.render_report(report_matrix(), records, "corpora-v1")

    sweeps = report.split("## Sweeps")[1].split("\n## ")[0]
    assert "| base | 10 | 20 | reranked | 2 | 0.00 | 0.50 | 0.250 |" in sweeps


@pytest.mark.db
async def test_the_answer_eval_asks_on_a_lab_index_once_it_is_ready(
    pool: Pool, lab_env: Path, database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await empty_eval(database_url)
    await run(lab_env, small_matrix(), CountingEmbedder(), monkeypatch)
    monkeypatch.setattr(run_answer_eval, "build_embedder", lambda settings: FakeEmbedder())

    async with run_answer_eval.open_eval_index(Settings(), "base") as opened:
        assert await opened.store.count_chunks() > 0
    with pytest.raises(SystemExit, match="no ready index"):
        async with run_answer_eval.open_eval_index(Settings(), "missing"):
            pass


# The held-out set


HELDOUT = [
    {
        "id": "h1",
        "collection": "northwind",
        "question": "Where do I book travel?",
        "type": "single",
        "documents": ["travel-md"],
        "evidence": ["through the portal"],
    }
]


@pytest.mark.db
async def test_the_held_out_set_is_scored_on_an_index_already_built_and_reported_apart(
    pool: Pool, lab_env: Path, database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await empty_eval(database_url)
    (lab_env / "heldout.jsonl").write_text("\n".join(map(json.dumps, HELDOUT)))
    await run(lab_env, small_matrix(), CountingEmbedder(), monkeypatch, sweeps=False)
    before = (lab_env / "results.md").read_text()

    again = CountingEmbedder()
    records = await run(lab_env, small_matrix(), again, monkeypatch, only={"base"}, heldout=True)

    assert again.documents == 0
    [held] = [r for r in records if r["type"] == "heldout"]
    assert held["name"] == "base"
    assert set(held["ranks"]) == {"northwind"}
    after = (lab_env / "results.md").read_text()
    section = after.split("## Held-out set (run once)")[1]
    assert "| base |" in section
    assert after.split("## Held-out set (run once)")[0].rstrip() == before.rstrip()


@pytest.mark.db
async def test_the_held_out_set_never_builds_an_index(
    pool: Pool, lab_env: Path, database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await empty_eval(database_url)
    (lab_env / "heldout.jsonl").write_text("\n".join(map(json.dumps, HELDOUT)))

    with pytest.raises(ValueError, match="not built"):
        await run(
            lab_env, small_matrix(), CountingEmbedder(), monkeypatch, only={"base"}, heldout=True
        )


def test_a_configuration_naming_no_embedder_uses_the_apps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence_transformers")
    monkeypatch.setenv("EMBEDDING_MODEL", "example/some-embedder")

    choice = lab.LabConfig(name="base", chunker="window").embedder

    assert (choice.provider, choice.model) == ("sentence_transformers", "example/some-embedder")


def test_a_model_s_size_is_its_files_in_the_cache_counted_once(tmp_path: Path) -> None:
    repo = tmp_path / "models--qdrant--bge-small-en-v1.5-onnx-q"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "abc").write_bytes(b"x" * 1000)
    (repo / "blobs" / "def").write_bytes(b"y" * 24)
    (repo / "snapshots" / "1").mkdir(parents=True)
    (repo / "snapshots" / "1" / "model.onnx").symlink_to(repo / "blobs" / "abc")
    (tmp_path / "models--other--model").mkdir()

    assert lab.model_size("BAAI/bge-small-en-v1.5", [tmp_path / "missing", tmp_path]) == 1024
    assert lab.model_size("Qwen/Qwen3-Embedding-0.6B", [tmp_path]) is None


def test_only_another_embedder_than_the_apps_adds_the_extra_s_packages() -> None:
    sizes = lab.footprint(["example/app-model", "example/other-model"], "example/app-model")

    assert sizes["models"]["example/app-model"] == "model not cached"
    assert sizes["models"]["example/other-model"].startswith("model not cached + ")
    assert sizes["models"]["example/other-model"].endswith(" of packages")
