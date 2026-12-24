"""The lab's evaluation screens (#89): scored runs, hand labelling and the prompts.

Admin only, mounted behind `require_admin` like the rest of the lab: an answer run holds passages
of every collection, restricted ones included. The runs are files the eval scripts wrote
(groundwork/evals.py); only labels are written here.
"""

import asyncio
import json
import re
from collections.abc import Collection
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi import Path as PathParam

from groundwork.api.deps import AdminUser, ContainerDep, SettingsDep
from groundwork.api.schemas import (
    ErrorResponse,
    EvalRunDetail,
    EvalRunSummary,
    JudgeVerdict,
    LabelClaim,
    LabelFailure,
    LabelPassage,
    LabelQueue,
    LabelRequest,
    PromptFamily,
    PromptVersion,
)
from groundwork.evals import (
    FAILURE_LABELS,
    VERDICTS,
    JudgedClaim,
    Label,
    LabelStore,
    calibration_sample,
    judged_claims,
)
from groundwork.prompts.loader import all_prompts

router = APIRouter(prefix="/lab", tags=["lab"])

_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def get_labels(container: ContainerDep) -> LabelStore:
    if container.pool is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Labels need the database.")
    return LabelStore(container.pool)


LabelsDep = Annotated[LabelStore, Depends(get_labels)]


def _reports(eval_dir: Path) -> list[dict[str, Any]]:
    """Every scored run, newest first."""
    reports = [json.loads(p.read_text()) for p in (eval_dir / "reports").glob("*.json")]
    return sorted(reports, key=lambda report: str(report["started_at"]), reverse=True)


def _report(eval_dir: Path, run: str) -> dict[str, Any]:
    # The name becomes part of a path, so only a plain file name is looked up.
    path = eval_dir / "reports" / f"{run}.json"
    if not _RUN_NAME.match(run) or not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such run.")
    report: dict[str, Any] = json.loads(path.read_text())
    return report


def _sample(eval_dir: Path, labelled: Collection[tuple[str, str, str]]) -> list[JudgedClaim]:
    paths = sorted((eval_dir / "judge_runs").glob("*.jsonl"))
    claims = [claim for path in paths for claim in judged_claims(path)]
    return calibration_sample(claims, labelled=labelled)


@router.get(
    "/evals",
    summary="List the scored answer runs",
    description="What `eval/run_eval_report.py` wrote, newest first.",
)
async def runs(settings: SettingsDep) -> list[EvalRunSummary]:
    reports = await asyncio.to_thread(_reports, settings.eval_dir)
    return [EvalRunSummary.model_validate(report) for report in reports]


@router.get(
    "/evals/{run}",
    summary="One scored run with every question's outcome",
    description="Each failure with its computed suggestion and the label a person gave it.",
    responses={404: {"model": ErrorResponse, "description": "No such run."}},
)
async def run_detail(
    run: Annotated[str, PathParam(description="The run's name.")],
    settings: SettingsDep,
    labels: LabelsDep,
) -> EvalRunDetail:
    report = await asyncio.to_thread(_report, settings.eval_dir, run)
    by_question = {x.question_id: x.label for x in await labels.all("failure") if x.run == run}
    for result in report["results"]:
        result["label"] = by_question.get(result["id"])
    return EvalRunDetail.model_validate(report)


@router.get(
    "/labels",
    summary="What there is to label",
    description=(
        "The claims of the judge's calibration sample, and every failed answer. The judge's "
        "verdict comes only with claims already labelled, so it can't anchor the label."
    ),
)
async def label_queue(settings: SettingsDep, labels: LabelsDep) -> LabelQueue:
    claim_labels = {label.key: label for label in await labels.all("claim")}
    sample = await asyncio.to_thread(_sample, settings.eval_dir, claim_labels.keys())
    reports = await asyncio.to_thread(_reports, settings.eval_dir)
    failure_labels = {label.key: label for label in await labels.all("failure")}
    claims = []
    for claim in sample:
        mine = claim_labels.get(claim.key)
        claims.append(
            LabelClaim(
                run=claim.run,
                question_id=claim.question_id,
                question=claim.question,
                claim=claim.claim,
                passages=[
                    LabelPassage(id=p.id, title=p.title, section=p.section, text=p.text)
                    for p in claim.passages
                ],
                label=mine.label if mine else None,
                note=mine.note if mine else "",
                judge=JudgeVerdict(label=claim.label, reason=claim.reason) if mine else None,
            )
        )
    failures = []
    for report in reports:
        for result in report["results"]:
            if not result["suggested_failure"]:
                continue
            mine = failure_labels.get((report["run"], result["id"], ""))
            failures.append(
                LabelFailure(
                    run=report["run"],
                    question_id=result["id"],
                    question=result["question"],
                    collection=result["collection"],
                    type=result["type"],
                    answer=result["answer"],
                    refusal=result["refusal"],
                    missing_facts=result["missing_facts"],
                    context_recall=result["context_recall"],
                    suggested=result["suggested_failure"],
                    label=mine.label if mine else None,
                    note=mine.note if mine else "",
                )
            )
    return LabelQueue(claims=claims, failures=failures)


@router.post(
    "/labels",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Label a claim or a failure",
    description="Replaces the item's label if it has one.",
    responses={
        404: {"model": ErrorResponse, "description": "Nothing like it is there to label."},
        422: {"model": ErrorResponse, "description": "Not a label of this kind."},
    },
)
async def save_label(
    body: LabelRequest, settings: SettingsDep, labels: LabelsDep, admin: AdminUser
) -> None:
    allowed = VERDICTS if body.kind == "claim" else FAILURE_LABELS
    if body.label not in allowed:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"The label must be one of {', '.join(allowed)}."
        )
    if body.kind == "claim":
        labelled = {mine.key for mine in await labels.all("claim")}
        known = {c.key for c in await asyncio.to_thread(_sample, settings.eval_dir, labelled)}
    else:
        reports = await asyncio.to_thread(_reports, settings.eval_dir)
        known = {
            (r["run"], result["id"], "")
            for r in reports
            for result in r["results"]
            if result["suggested_failure"]
        }
    label = Label(
        kind=body.kind,
        run=body.run,
        question_id=body.question_id,
        claim=body.claim if body.kind == "claim" else "",
        label=body.label,
        note=body.note.strip(),
        labelled_by=admin.user_id,
    )
    if label.key not in known:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "There is no such item to label.")
    await labels.save(label)


@router.get(
    "/prompts",
    summary="Every prompt with all its versions",
    description="Read-only: a prompt changes through a pull request, as a new version.",
)
async def prompts(settings: SettingsDep) -> list[PromptFamily]:
    families: dict[str, list[PromptVersion]] = {}
    for prompt in await asyncio.to_thread(all_prompts, settings.prompts_dir):
        families.setdefault(prompt.name, []).append(
            PromptVersion(version=prompt.version, description=prompt.description, text=prompt.text)
        )
    return [
        PromptFamily(name=name, versions=sorted(v, key=lambda p: p.version, reverse=True))
        for name, v in sorted(families.items())
    ]
