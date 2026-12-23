"""The lab's evaluation routes (#89): admin only, reading what the eval scripts wrote, and storing
labels in Postgres."""

import json
from pathlib import Path
from typing import Any

import pytest
from db_stack import api_worker, stack_settings

from groundwork.config import Settings
from groundwork.db.pool import Pool
from groundwork.evals import LabelStore

pytestmark = pytest.mark.db

CLAIM = {
    "claim": "Pay day is the 25th.",
    "citations": [1],
    "label": "supported",
    "reason": "It says so.",
    "supporting": [1],
}
RESULT = {
    "id": "q1",
    "collection": "northwind",
    "type": "single",
    "question": "When is pay day?",
    "answer": "",
    "refusal": "model",
    "error": None,
    "correct": False,
    "missing_facts": ["25th"],
    "context_recall": 0.0,
    "context_precision": 0.0,
    "suggested_failure": "retrieval_miss",
}
REPORT = {
    "run": "nightly",
    "started_at": "2026-12-24T02:17:00+00:00",
    "index": "window-400",
    "prompt_version": "answer-5",
    "model": "m",
    "corpora_version": "corpora-v1",
    "asked": 2,
    "questions": 126,
    "correct": 1,
    "cost_usd": 0.01,
    "judged_claims": 1,
    "calibrated": False,
    "faithfulness": None,
    "citation_precision": None,
    "groups": [],
    "results": [RESULT, RESULT | {"id": "q2", "correct": True, "suggested_failure": None}],
}


@pytest.fixture
def settings(tmp_path: Path, database_url: str, monkeypatch: pytest.MonkeyPatch) -> Settings:
    eval_dir = tmp_path / "eval"
    (eval_dir / "reports").mkdir(parents=True)
    (eval_dir / "reports" / "nightly.json").write_text(json.dumps(REPORT))
    (eval_dir / "judge_runs").mkdir()
    judged = {
        "type": "judged",
        "id": "q2",
        "question": "When is pay day?",
        "passages": [{"id": 1, "title": "Handbook", "section": "Pay", "text": "The 25th."}],
        "claims": [CLAIM],
    }
    (eval_dir / "judge_runs" / "nightly.jsonl").write_text(json.dumps(judged) + "\n")
    base = stack_settings(tmp_path, database_url, monkeypatch)
    return base.model_copy(update={"eval_dir": eval_dir})


LABEL = {"kind": "claim", "run": "nightly", "question_id": "q2", "claim": CLAIM["claim"]}
REQUESTS: list[tuple[str, str, dict[str, Any] | None]] = [
    ("GET", "/api/lab/evals", None),
    ("GET", "/api/lab/evals/nightly", None),
    ("GET", "/api/lab/labels", None),
    ("POST", "/api/lab/labels", LABEL | {"label": "supported"}),
    ("GET", "/api/lab/prompts", None),
]


@pytest.mark.parametrize("user", ["alice", "hana", None])
@pytest.mark.parametrize(("method", "path", "body"), REQUESTS)
async def test_the_routes_do_not_exist_for_anyone_but_an_admin(
    settings: Settings,
    pool: Pool,
    user: str | None,
    method: str,
    path: str,
    body: dict[str, Any] | None,
) -> None:
    async with api_worker(settings, user) as client:
        response = await client.request(method, path, json=body)

    assert (response.status_code, response.json()) == (404, {"detail": "Not Found"})


async def test_a_run_shows_its_results_and_failure_labels(settings: Settings, pool: Pool) -> None:
    failure = {"kind": "failure", "run": "nightly", "question_id": "q1", "label": "bad_chunking"}
    async with api_worker(settings) as client:
        saved = await client.post("/api/lab/labels", json=failure | {"note": " cut in two "})
        [run] = (await client.get("/api/lab/evals")).json()
        detail = (await client.get("/api/lab/evals/nightly")).json()
        queue = (await client.get("/api/lab/labels")).json()

    assert saved.status_code == 204
    assert (run["run"], run["correct"], run["faithfulness"]) == ("nightly", 1, None)
    assert {r["id"]: r["label"] for r in detail["results"]} == {"q1": "bad_chunking", "q2": None}
    [item] = queue["failures"]
    assert (item["question_id"], item["label"], item["note"]) == (
        "q1",
        "bad_chunking",
        "cut in two",
    )


@pytest.mark.parametrize("run", ["missing", "..%2Freports%2Fnightly", ".hidden"])
async def test_an_unknown_run_is_a_404(settings: Settings, pool: Pool, run: str) -> None:
    async with api_worker(settings) as client:
        assert (await client.get(f"/api/lab/evals/{run}")).status_code == 404


async def test_the_judge_s_verdict_is_hidden_until_the_claim_is_labelled(
    settings: Settings, pool: Pool
) -> None:
    async with api_worker(settings) as client:
        before = await client.get("/api/lab/labels")
        await client.post("/api/lab/labels", json=LABEL | {"label": "partial"})
        await client.post("/api/lab/labels", json=LABEL | {"label": "unsupported"})
        after = (await client.get("/api/lab/labels")).json()

    [claim] = before.json()["claims"]
    assert claim["judge"] is None and claim["label"] is None
    assert "It says so" not in before.text and '"supported"' not in before.text
    [claim] = after["claims"]
    assert claim["label"] == "unsupported"
    assert claim["judge"] == {"label": "supported", "reason": "It says so."}
    # The second label replaced the first.
    [stored] = await LabelStore(pool).all("claim")
    assert (stored.label, stored.labelled_by) == ("unsupported", "admin")


async def test_only_what_is_in_the_queue_can_be_labelled(settings: Settings, pool: Pool) -> None:
    async with api_worker(settings) as client:
        unknown = await client.post(
            "/api/lab/labels", json=LABEL | {"claim": "Other.", "label": "supported"}
        )
        wrong_kind = await client.post("/api/lab/labels", json=LABEL | {"label": "bad_chunking"})

    assert (unknown.status_code, wrong_kind.status_code) == (404, 422)


async def test_without_evaluations_the_screens_are_empty(
    settings: Settings, pool: Pool, tmp_path: Path
) -> None:
    empty = settings.model_copy(update={"eval_dir": tmp_path / "nowhere"})
    async with api_worker(empty) as client:
        assert (await client.get("/api/lab/evals")).json() == []
        assert (await client.get("/api/lab/labels")).json() == {"claims": [], "failures": []}


async def test_prompts_list_every_version_newest_first(settings: Settings, pool: Pool) -> None:
    async with api_worker(settings) as client:
        families = {f["name"]: f["versions"] for f in (await client.get("/api/lab/prompts")).json()}

    assert {"answer", "judge-split", "judge-check"} <= set(families)
    versions = [v["version"] for v in families["answer"]]
    assert versions == sorted(versions, reverse=True) and versions[-1] == 1
