"""Judge the answers of a recorded answer run, and calibrate the judge against a person.

Run from backend/:

    uv run python eval/run_judge.py judge --run 2026-12-03-answer-4 --limit 20   # calls the judge
    uv run python eval/run_judge.py labels       # exports the lab's labels to judge_labels.jsonl
    uv run python eval/run_judge.py calibrate    # offline: agreement and the confusion matrix

`judge` reads eval/answer_runs/<run>.jsonl, never asks the answer model anything, and appends one
record per answer to eval/judge_runs/<run>.jsonl. Answers already judged are skipped, so a run
stopped by a rate limit resumes where it stopped. Refusals make no claims and are left out.

`labels` needs the app's database, where the lab's Labelling screen stores them.
"""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from judge import Judge, citation_precision, faithfulness
from run_answer_eval import TokenPacer, append, git_commit, latest_records, read_run

from groundwork.config import Settings
from groundwork.db.pool import open_pool
from groundwork.evals import (
    CALIBRATION_CLAIMS,
    VERDICTS,
    Agreement,
    CitedPassage,
    JudgedClaim,
    Label,
    LabelStore,
    agreement,
    calibration_sample,
    judged_claims,
    read_jsonl,
)
from groundwork.llm.base import LLMError, RateLimitError
from groundwork.llm.routing import build_router, load_models
from groundwork.prompts.loader import load_prompt

EVAL_DIR = Path(__file__).parent
ANSWERS_DIR = EVAL_DIR / "answer_runs"
JUDGE_DIR = EVAL_DIR / "judge_runs"
LABELS = {"claim": EVAL_DIR / "judge_labels.jsonl", "failure": EVAL_DIR / "failure_labels.jsonl"}
DEFAULT_TOKENS_PER_MINUTE = 7000


def model_family(model: str) -> str:
    """ "openai/gpt-oss-120b" -> "openai"; "claude-sonnet-5-5" -> "claude"."""
    return model.split("/")[0] if "/" in model else model.split("-")[0]


def cited_passages(record: dict[str, Any]) -> list[CitedPassage]:
    passages = []
    for source in record["sources"]:
        # Runs recorded before M7 have no title.
        title = source.get("title") or source["filename"]
        if source.get("period_end"):
            title += f", dated {source['period_end']}"
        passages.append(CitedPassage(source["id"], title, source["section"] or "", source["text"]))
    return passages


async def judge_run(
    records: Sequence[dict[str, Any]], judge: Judge, path: Path, pacer: TokenPacer
) -> bool:
    """Judge each answered record not in `path` yet. False if a rate limit stopped it."""
    done = {r["id"] for r in read_jsonl(path) if r["type"] == "judged"}
    pending = [r for r in records if r["id"] not in done]
    for number, record in enumerate(pending, start=1):
        await asyncio.to_thread(pacer.wait)
        passages = cited_passages(record)
        try:
            judgement = await judge.judge(record["question"], record["answer"], passages)
        except RateLimitError as error:
            print(f"Stopped at {record['id']}: {error} Run `judge` again later to resume.")
            return False
        except LLMError as error:
            append(path, {"type": "error", "id": record["id"], "error": str(error)})
            pacer.record(None)
            print(f"[{number}/{len(pending)}] {record['id']}: error: {error}")
            continue
        append(
            path,
            {
                "type": "judged",
                "id": record["id"],
                "question": record["question"],
                "passages": [vars(p) for p in passages],
                **judgement.to_json(),
                "judged_at": datetime.now(UTC).isoformat(timespec="seconds"),
            },
        )
        pacer.record(judgement.input_tokens + judgement.output_tokens)
        labels = [c.label for c in judgement.claims]
        counts = ", ".join(f"{labels.count(v)} {v}" for v in VERDICTS if v in labels)
        print(f"[{number}/{len(pending)}] {record['id']}: {counts or 'no claims'}")
    return True


async def run_judging(args: argparse.Namespace) -> int:
    settings = Settings()
    source = ANSWERS_DIR / f"{args.run}.jsonl"
    records = read_run(source)
    if not records:
        sys.exit(f"There is no answer run {source}.")
    router = build_router(load_models(settings.models_file), settings)
    # One model per run, as in the answer eval, so the calibration is about that model.
    llm = router.for_task("judge").only_first()
    model = llm.chain[0].model
    answers = [r for r in latest_records(records).values() if r["type"] == "answer"]
    answers = [r for r in answers if r["refusal"] is None]
    families = {model_family(r["model"]) for r in answers if r.get("model")}
    families.add(model_family(records[0]["model"]))
    if model_family(model) in families:
        sys.exit(f"The judge {model} is of the answer model's own family: see D26.")
    path = JUDGE_DIR / f"{args.run}.jsonl"
    split = load_prompt("judge-split", directory=settings.prompts_dir)
    check = load_prompt("judge-check", directory=settings.prompts_dir)
    header = {
        "type": "run",
        "answer_run": args.run,
        "model": model,
        "prompts": [split.label, check.label],
        "commit": git_commit(),
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    recorded = read_jsonl(path)
    if not recorded:
        JUDGE_DIR.mkdir(exist_ok=True)
        append(path, header)
    elif any(recorded[0][key] != header[key] for key in ("model", "prompts")):
        sys.exit(f"{path.name} was judged by {recorded[0]['model']} with {recorded[0]['prompts']}.")
    judge = Judge(llm, split, check)
    finished = await judge_run(
        answers[: args.limit], judge, path, TokenPacer(args.tokens_per_minute)
    )
    print(f"Saved to {path}")
    return 0 if finished else 2


async def export_labels() -> None:
    pool = await open_pool(Settings().database_url)
    try:
        for kind, path in LABELS.items():
            labels = await LabelStore(pool).all("claim" if kind == "claim" else "failure")
            path.write_text(
                "".join(json.dumps(vars(label), ensure_ascii=False) + "\n" for label in labels)
            )
            print(f"{len(labels)} {kind} labels to {path}")
    finally:
        await pool.close()


def all_judged(run: str | None = None) -> list[JudgedClaim]:
    paths = [JUDGE_DIR / f"{run}.jsonl"] if run else sorted(JUDGE_DIR.glob("*.jsonl"))
    return [claim for path in paths for claim in judged_claims(path)]


def load_labels(path: Path) -> list[Label]:
    return [Label(**record) for record in read_jsonl(path)]


def is_calibrated(result: Agreement) -> bool:
    return result.total >= CALIBRATION_CLAIMS


def calibration_report(result: Agreement) -> str:
    if not result.total:
        return (
            "Not calibrated: no claim has a hand label yet. Label them in the lab "
            "(`/lab/labelling`), then run `run_judge.py labels`."
        )
    kappa = "undefined" if result.kappa is None else f"{result.kappa:.2f}"
    lines = [
        f"{result.agreed} of {result.total} claims labelled the same ({result.share:.0%}), "
        f"Cohen's kappa {kappa}."
        + ("" if is_calibrated(result) else f" Fewer than {CALIBRATION_CLAIMS}: not calibrated."),
        "",
        "| Person \\ judge | " + " | ".join(VERDICTS) + " |",
        "|---|" + "---|" * len(VERDICTS),
    ]
    for person in VERDICTS:
        cells = [str(result.confusion.get((person, judge), 0)) for judge in VERDICTS]
        lines.append(f"| {person} | {' | '.join(cells)} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["judge", "labels", "calibrate"])
    parser.add_argument("--run", help="The answer run to judge, by name.")
    parser.add_argument("--limit", type=int, help="Judge only the run's first answers.")
    parser.add_argument("--tokens-per-minute", type=int, default=DEFAULT_TOKENS_PER_MINUTE)
    args = parser.parse_args()
    if args.command == "judge":
        if not args.run:
            sys.exit("Name the answer run to judge: --run.")
        sys.exit(asyncio.run(run_judging(args)))
    if args.command == "labels":
        asyncio.run(export_labels())
        return
    claims = all_judged(args.run)
    labels = load_labels(LABELS["claim"])
    result = agreement(claims, labels)
    print(calibration_report(result))
    if is_calibrated(result):
        print(f"\nFaithfulness {faithfulness(claims):.2f} over {len(claims)} claims, ", end="")
        print(f"citation precision {citation_precision(claims):.2f}.")
    else:
        sample = calibration_sample(claims, labelled={label.key for label in labels})
        print(f"\n{len(sample)} claims are in the sample to label.")


if __name__ == "__main__":
    main()
