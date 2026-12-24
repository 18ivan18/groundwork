"""Everything known about an answer run in one report (M7), offline.

    uv run python eval/run_eval_report.py                  # the newest answer run
    uv run python eval/run_eval_report.py --run <name>

Joins eval/answer_runs/<run>.jsonl with the questions, the judge's verdicts and the hand labels,
and writes eval/reports/<run>.json, which the lab's Evaluations screen reads, and
eval/evaluation_results.md. It calls no model.

The judge's numbers are left out until a person has labelled enough of its claims
(run_judge.py calibrate): an uncalibrated judge's score is not a measurement.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from answer_metrics import context_precision, context_recall, leaked, suggest_failure
from judge import citation_precision, faithfulness
from run_answer_eval import (
    RUNS_DIR,
    SourceKeys,
    latest_records,
    latest_run,
    read_run,
    run_corpora,
    score_record,
)
from run_eval import Question, eval_collections, load_questions
from run_judge import (
    JUDGE_DIR,
    LABELS,
    all_judged,
    calibration_report,
    is_calibrated,
    load_labels,
)

from groundwork.config import Settings
from groundwork.evals import Agreement, JudgedClaim, Label, agreement, judged_claims
from groundwork.ingestion.corpora_bundle import ensure_corpora
from groundwork.ingestion.corpus import corpus_entries

EVAL_DIR = Path(__file__).parent
REPORTS_DIR = EVAL_DIR / "reports"
RESULTS = EVAL_DIR / "evaluation_results.md"

Record = dict[str, Any]


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def question_result(
    question: Question,
    record: Record,
    keys: SourceKeys,
    claims: Sequence[JudgedClaim],
    *,
    calibrated: bool,
) -> Record:
    """One question's outcome, as the lab and the tables read it. An uncalibrated judge's verdicts
    are left out: they would show a person what the judge said of claims they have yet to label."""
    unfaithful = sum(c.label != "supported" for c in claims) if calibrated else None
    scored = score_record(question, "", record, keys)
    base: Record = {
        "id": question.id,
        "collection": question.collection,
        "type": question.type,
        "question": question.question,
        "answer": record.get("answer", ""),
        "refusal": record.get("refusal"),
        "error": record.get("error"),
        "context_precision": None,
        "context_recall": None,
        "correct": False,
        "missing_facts": list(scored.missing_facts),
        "unfaithful_claims": unfaithful,
        "suggested_failure": None,
        "cost_usd": scored.cost_usd,
    }
    if record["type"] == "error":
        return base
    if question.type == "restricted":
        correct = record["refusal"] is not None and not leaked(record, question, keys)
    elif question.answerable:
        correct = bool(scored.correct)
        base["context_precision"] = context_precision(record["retrieved"], question, keys)
        base["context_recall"] = context_recall(record["retrieved"], question, keys)
    else:
        correct = record["refusal"] is not None
    base["correct"] = correct
    base["suggested_failure"] = suggest_failure(
        question,
        record,
        keys,
        correct=correct,
        evidence_cited=scored.evidence_cited,
        unfaithful=bool(unfaithful),
    )
    return base


def group_rows(results: Sequence[Record]) -> list[Record]:
    """One row per collection and question type, in the questions' order."""
    groups: dict[tuple[str, str], list[Record]] = {}
    for result in results:
        groups.setdefault((result["collection"], result["type"]), []).append(result)
    return [
        {
            "collection": collection,
            "type": kind,
            "questions": len(group),
            "correct": sum(r["correct"] for r in group),
            "refused": sum(r["refusal"] is not None for r in group),
            "errors": sum(r["error"] is not None for r in group),
            "context_precision": _mean(
                [r["context_precision"] for r in group if r["context_precision"] is not None]
            ),
            "context_recall": _mean(
                [r["context_recall"] for r in group if r["context_recall"] is not None]
            ),
        }
        for (collection, kind), group in groups.items()
    ]


def build_report(
    name: str,
    header: Record,
    results: Sequence[Record],
    asked_of: int,
    claims: Sequence[JudgedClaim],
    calibration: Agreement,
) -> Record:
    judged = len({c.question_id for c in claims})
    calibrated = is_calibrated(calibration)
    costs = [r["cost_usd"] for r in results if r["cost_usd"] is not None]
    return {
        "run": name,
        "started_at": header["started_at"],
        "commit": header["commit"],
        "corpora_version": header.get("corpora_version"),
        # Runs recorded before M7 name no index.
        "index": header.get("index"),
        "prompt_version": header["prompt_version"],
        "model": header["model"],
        "asked": len(results),
        "questions": asked_of,
        "correct": sum(r["correct"] for r in results),
        "cost_usd": sum(costs) if costs else None,
        "judged_answers": judged,
        "judged_claims": len(claims),
        "calibrated": calibrated,
        "faithfulness": faithfulness(claims) if calibrated else None,
        "citation_precision": citation_precision(claims) if calibrated else None,
        "groups": group_rows(results),
        "results": list(results),
    }


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def groups_table(report: Record) -> str:
    lines = [
        "| Collection | Type | Asked | Right | Refused | Errors | Context precision "
        "| Context recall |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report["groups"]:
        lines.append(
            f"| {row['collection']} | {row['type']} | {row['questions']} | {row['correct']} "
            f"| {row['refused']} | {row['errors']} | {_number(row['context_precision'])} "
            f"| {_number(row['context_recall'])} |"
        )
    return "\n".join(lines)


def failures_table(report: Record, labels: Sequence[Label]) -> str:
    by_question = {label.question_id: label for label in labels if label.run == report["run"]}
    failed = [r for r in report["results"] if r["suggested_failure"] or r["error"]]
    if not failed:
        return "No failures."
    lines = [
        "| Question | Type | Outcome | Suggested start | Label, by hand |",
        "|---|---|---|---|---|",
    ]
    for r in failed:
        if r["error"]:
            outcome = "error"
        elif r["refusal"]:
            outcome = f"refused ({r['refusal']})"
        else:
            outcome = "answered" if r["correct"] else "wrong answer"
        label = by_question.get(r["id"])
        # A pipe ends a markdown table cell.
        text = r["question"].replace("|", "\\|")
        lines.append(
            f"| {r['id']}: {text} | {r['type']} | {outcome} "
            f"| {(r['suggested_failure'] or '—').replace('_', ' ')} "
            f"| {label.label.replace('_', ' ') if label else '*not labelled*'} |"
        )
    return "\n".join(lines)


def markdown(report: Record, calibration: Agreement, failure_labels: Sequence[Label]) -> str:
    judged = (
        f"{report['judged_claims']} claims of {report['judged_answers']} answers judged. "
        if report["judged_claims"]
        else "No answer of this run has been judged. "
    )
    if report["calibrated"]:
        judged += (
            f"**Faithfulness {_number(report['faithfulness'])}**, "
            f"**citation precision {_number(report['citation_precision'])}**."
        )
    else:
        judged += "The numbers are held back until the judge is calibrated (below)."
    cost = "unknown" if report["cost_usd"] is None else f"${report['cost_usd']:.4f}"
    return "\n\n".join(
        [
            "# Evaluation report",
            "Written by `eval/run_eval_report.py`. " + run_corpora(report),
            f"Run `{report['run']}`: model `{report['model']}`, prompt "
            f"`{report['prompt_version']}`, index `{report['index'] or 'not recorded'}`, commit "
            f"`{report['commit']}`. {report['asked']} of the {report['questions']} questions "
            f"asked, {report['correct']} with the right outcome, cost {cost}.",
            "**Right**: an answerable question's answer states every expected fact; an "
            "unanswerable or restricted one is refused, and no passage of a restricted document "
            "reached the user. **Context recall**: the share of a question's evidence among the "
            "passages the model was given. **Context precision**: how early that evidence comes "
            "(average precision).",
            "## By collection and question type",
            groups_table(report),
            "## Failures",
            "The suggestion is computed from the evidence patterns, and from the judge once it is "
            "calibrated; it can't tell a retrieval miss from a re-ranking miss, bad chunking or a "
            "gap in the corpus. The label is a person's.",
            failures_table(report, failure_labels),
            "## Faithfulness",
            judged,
            "## Judge calibration",
            calibration_report(calibration),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", help="The answer run. Default: the newest.")
    args = parser.parse_args()
    name = args.run or latest_run()
    if name is None:
        sys.exit("No answer runs yet.")
    records = read_run(RUNS_DIR / f"{name}.jsonl")
    if not records:
        sys.exit(f"There is no answer run {name}.")
    questions = load_questions(EVAL_DIR / "questions.jsonl")
    entries = corpus_entries(ensure_corpora(Settings()), eval_collections(questions))
    keys = SourceKeys(entries)
    claims = judged_claims(JUDGE_DIR / f"{name}.jsonl")
    latest = latest_records(records)
    # The judge is calibrated on every claim a person labelled, whichever run it is from.
    calibration = agreement(all_judged(), load_labels(LABELS["claim"]))
    results = [
        question_result(
            q,
            latest[q.id],
            keys,
            [c for c in claims if c.question_id == q.id],
            calibrated=is_calibrated(calibration),
        )
        for q in questions
        if q.id in latest
    ]
    report = build_report(name, records[0], results, len(questions), claims, calibration)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / f"{name}.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n"
    )
    text = markdown(report, calibration, load_labels(LABELS["failure"]))
    RESULTS.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
