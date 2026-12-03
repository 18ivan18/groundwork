"""Measure the streamed chat over HTTP: latency, the answer cache, and highlights. Writes
eval/stream_results.md.

Start the API first, then run from backend/:

    uv run python eval/run_stream_eval.py --base-url http://localhost:8012

30 answerable first-turn questions from eval/questions.jsonl, spread over every collection and
including the contradiction questions, are asked as `admin` (who may read every collection), each
in a new conversation through `POST /api/conversations` and `.../ask/stream`, without filters, as
the chat sends them. Pass 1 asks them all; pass 2 asks them again in new conversations, so each
should come from the answer cache. Per answer it records the client-side time to the first token
and to `done` (from the moment the request is sent), the server's `timings_ms`, the model, the
prompt version, whether it was cached, the refusal, the answer and each cited source's highlighted
substrings.

Answers are kept in eval/stream_runs/<run>.jsonl, so a second run asks only for those missing. An
`error` event or a failed request stops the run; run it again later to resume. The hand check of
the highlights lives in eval/highlight_check.md; its verdict counts are summarised here.
"""

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from run_eval import Question, load_questions

EVAL_DIR = Path(__file__).parent
QUESTIONS = EVAL_DIR / "questions.jsonl"
RUNS_DIR = EVAL_DIR / "stream_runs"
RESULTS = EVAL_DIR / "stream_results.md"
HIGHLIGHT_CHECK = EVAL_DIR / "highlight_check.md"
SIZE = 30
ANSWERABLE = frozenset({"single", "multi_hop", "contradiction"})
# Always measured: the two questions whose documents contradict each other (an old policy).
REQUIRED = ("nw-15", "nw-16")
USER = "admin"
PASSES = (1, 2)
MAX_FAILURES = 3
VERDICTS = ("correct", "partial", "wrong", "missing")


# Choosing the questions


def pick_questions(
    questions: Sequence[Question], size: int = SIZE, required: Sequence[str] = REQUIRED
) -> list[Question]:
    """`size` answerable questions, the same ones every time: an equal share of each collection
    (the required ones first, the rest spaced evenly through its questions in file order). A
    collection with fewer questions than its share leaves the rest to the others."""
    pool = [q for q in questions if q.type in ANSWERABLE]
    by_collection: dict[str, list[Question]] = defaultdict(list)
    for question in pool:
        by_collection[question.collection].append(question)
    names = sorted(by_collection)
    if not names:
        return []

    quota = {name: 0 for name in names}
    left = min(size, len(pool))
    # One place at a time to each collection in turn, skipping those with no questions left.
    while left:
        for name in names:
            if left and quota[name] < len(by_collection[name]):
                quota[name] += 1
                left -= 1

    chosen: list[Question] = []
    for name in names:
        items = by_collection[name]
        must = [q for q in items if q.id in required]
        rest = [q for q in items if q.id not in required]
        wanted = max(quota[name] - len(must), 0)
        spaced = [rest[(i * len(rest)) // wanted] for i in range(wanted)] if wanted else []
        picked = {q.id for q in must + spaced}
        chosen.extend(q for q in items if q.id in picked)
    return chosen


# Server-sent events


@dataclass(frozen=True)
class Event:
    name: str
    data: dict[str, Any]


@dataclass
class SseParser:
    """Turns the lines of an event stream into events: `event:` names one, `data:` lines carry
    its JSON, a blank line ends it. Comments (`:`) and unknown fields are ignored."""

    _name: str = "message"
    _data: list[str] = field(default_factory=list)

    def feed(self, line: str) -> Event | None:
        line = line.rstrip("\r\n")
        if not line:
            if not self._data:
                self._name = "message"
                return None
            event = Event(self._name, json.loads("\n".join(self._data)))
            self._name, self._data = "message", []
            return event
        if line.startswith(":"):
            return None
        key, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if key == "event":
            self._name = value
        elif key == "data":
            self._data.append(value)
        return None


def parse_events(lines: Iterable[str]) -> Iterator[Event]:
    parser = SseParser()
    for line in [*lines, ""]:
        if (event := parser.feed(line)) is not None:
            yield event


# One answer


def highlighted(excerpt: str, spans: Iterable[Mapping[str, int]]) -> list[str]:
    return [excerpt[span["start"] : span["end"]] for span in spans]


def record_from(
    question: Question, run_pass: int, timeline: Sequence[tuple[float, Event]], total_ms: float
) -> dict[str, Any]:
    """The run-file record of one streamed answer: client times in milliseconds from the request
    being sent, then the `answer` event's fields that matter here."""
    first: dict[str, float] = {}
    tokens = 0
    for at, event in timeline:
        first.setdefault(event.name, at)
        tokens += event.name == "token"
    errors = [event.data for _, event in timeline if event.name == "error"]
    answers = [event.data for _, event in timeline if event.name == "answer"]
    answer = answers[-1] if answers else {}
    # What the reader first sees: the first token, or the whole answer when none streamed.
    first_text = first.get("token", first.get("answer"))
    return {
        "type": "ask",
        "pass": run_pass,
        "id": question.id,
        "collection": question.collection,
        "question_type": question.type,
        "question": question.question,
        "client_ms": {
            "retrieval": _ms(first.get("retrieval")),
            "first_token": _ms(first.get("token")),
            "first_text": _ms(first_text),
            "answer": _ms(first.get("answer")),
            "total": round(total_ms),
        },
        "tokens": tokens,
        "events": [event.name for _, event in timeline if event.name != "token"],
        "error": errors[0].get("message") if errors else None,
        "timings_ms": answer.get("timings_ms"),
        "model": answer.get("model"),
        "prompt_version": answer.get("prompt_version"),
        "cached": answer.get("cached"),
        "refusal": answer.get("refusal"),
        "insufficient_evidence": answer.get("insufficient_evidence"),
        "answer": answer.get("answer"),
        "sources": [
            {
                "id": source["id"],
                "doc_id": source["doc_id"],
                "title": source["title"],
                "collection_id": source["collection_id"],
                "chunk_id": source["chunk_id"],
                "excerpt": source["excerpt"],
                "highlights": source.get("highlights", []),
                "highlighted": highlighted(source["excerpt"], source.get("highlights", [])),
            }
            for source in answer.get("sources", [])
        ],
    }


def _ms(at: float | None) -> int | None:
    return None if at is None else round(at)


def ask(client: httpx.Client, question: Question, run_pass: int) -> dict[str, Any]:
    response = client.post("/api/conversations", json={})
    response.raise_for_status()
    conversation = response.json()["id"]
    timeline: list[tuple[float, Event]] = []
    parser = SseParser()
    start = time.perf_counter()
    with client.stream(
        "POST",
        f"/api/conversations/{conversation}/ask/stream",
        json={"question": question.question},
    ) as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            if (event := parser.feed(line)) is not None:
                timeline.append(((time.perf_counter() - start) * 1000, event))
    total = (time.perf_counter() - start) * 1000
    return record_from(question, run_pass, timeline, total)


# Scoring


def percentile(values: Sequence[float], share: float) -> float | None:
    """Nearest rank: the smallest value with at least `share` of the values at or below it."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(math.ceil(share * len(ordered)) - 1, 0)]


def median(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def count_verdicts(markdown: str) -> Counter[str]:
    """Verdicts in the hand-check tables: rows whose third cell is one of VERDICTS."""
    counts: Counter[str] = Counter()
    for line in markdown.splitlines():
        cells = [cell.strip().strip("*").lower() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[2] in VERDICTS:
            counts[cells[2]] += 1
    return counts


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:,.0f}"


def _latency_row(label: str, records: Sequence[Mapping[str, Any]], key: str) -> str:
    values = [r["client_ms"][key] for r in records if r["client_ms"][key] is not None]
    return (
        f"| {label} | {len(values)} | {_fmt(median(values))} | {_fmt(percentile(values, 0.9))} "
        f"| {_fmt(min(values) if values else None)} | {_fmt(max(values) if values else None)} |"
    )


def _server_row(label: str, records: Sequence[Mapping[str, Any]], key: str) -> str:
    values = [
        r["timings_ms"][key]
        for r in records
        if r.get("timings_ms") and r["timings_ms"].get(key) is not None
    ]
    return (
        f"| {label} | {len(values)} | {_fmt(median(values))} | {_fmt(percentile(values, 0.9))} "
        f"| {_fmt(min(values) if values else None)} | {_fmt(max(values) if values else None)} |"
    )


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def report(
    records: Sequence[Mapping[str, Any]], *, header: str, verdicts: Counter[str] | None = None
) -> str:
    failures = [r for r in records if failed(r)]
    first = [r for r in records if r["pass"] == 1 and not failed(r)]
    second = [r for r in records if r["pass"] == 2 and not failed(r)]
    uncached = [r for r in first if not r["cached"]]
    cached = [r for r in second if r["cached"]]
    columns = "| Measure | n | Median ms | p90 ms | Min ms | Max ms |\n|---|---|---|---|---|---|"
    latency = [
        columns,
        _latency_row("Pass 1 uncached: first text (client)", uncached, "first_text"),
        _latency_row("Pass 1 uncached: first token (client)", uncached, "first_token"),
        _latency_row("Pass 1 uncached: total (client)", uncached, "total"),
        _latency_row("Pass 2 cached: first text (client)", cached, "first_text"),
        _latency_row("Pass 2 cached: total (client)", cached, "total"),
    ]
    server = [
        columns,
        _server_row("Pass 1 uncached: retrieval", uncached, "retrieval"),
        _server_row("Pass 1 uncached: first token", uncached, "first_token"),
        _server_row("Pass 1 uncached: generation", uncached, "generation"),
    ]

    def hits(chosen: Sequence[Mapping[str, Any]]) -> str:
        n = sum(bool(r["cached"]) for r in chosen)
        share = f" ({n / len(chosen):.0%})" if chosen else ""
        return f"{n}/{len(chosen)}{share}"

    models: Counter[tuple[int, str]] = Counter((r["pass"], r["model"] or "(none)") for r in records)
    model_lines = [f"- Pass {p}: `{m}`: {n}" for (p, m), n in sorted(models.items())]
    prompts = sorted({r["prompt_version"] for r in records if r["prompt_version"]})
    refusals = Counter(r["refusal"] for r in first if r["refusal"])
    missed = [r["id"] for r in second if not r["cached"]]
    cache_lines = [
        f"- Pass 1 cache hits: {hits(first)} (should be 0: a hit means the question was "
        "answered before this run).",
        f"- Pass 2 cache hits: **{hits(second)}**.",
    ]
    if missed:
        detail = ", ".join(
            f"{r['id']} (pass-1 refusal `{_refusal_of(first, r['id'])}`)"
            for r in second
            if not r["cached"]
        )
        cache_lines.append(f"- Pass 2 misses: {detail}.")
    refusal_text = ", ".join(f"`{k}`: {n}" for k, n in sorted(refusals.items())) or "none"

    rows = [
        "| Question | Type | Model | Refusal | First text ms | Total ms | Server first token ms "
        "| Sources | Highlighted sources | Cached total ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    cached_total = {r["id"]: r["client_ms"]["total"] for r in second if r["cached"]}
    for r in first:
        timings = r.get("timings_ms") or {}
        lit = sum(bool(s["highlights"]) for s in r["sources"])
        rows.append(
            f"| {r['id']} | {r['question_type']} | {r['model'] or '—'} | {r['refusal'] or '—'} "
            f"| {_fmt(r['client_ms']['first_text'])} | {_fmt(r['client_ms']['total'])} "
            f"| {_fmt(timings.get('first_token'))} | {len(r['sources'])} | {lit} "
            f"| {_fmt(cached_total.get(r['id']))} |"
        )

    sections = [
        "# Streamed answers: latency, answer cache, highlights",
        header,
        "Client times run from sending `ask/stream` to the event, measured by this script over "
        "HTTP on the same machine (conversation creation not included). **First text**: the "
        "first `token` event, or the `answer` event when no token streams (cached and gated "
        "answers). Percentiles are nearest-rank.",
        "## Latency",
        "\n".join(latency),
        "Server `timings_ms` of the uncached answers:",
        "\n".join(server),
        "## Answer cache",
        "\n".join(cache_lines),
        "## Models and refusals",
        "\n".join(
            [
                *model_lines,
                f"- Prompt versions: {', '.join(f'`{p}`' for p in prompts) or '—'}",
                f"- Pass 1 refusals: {refusal_text}",
                "- Failed (an `error` event instead of an answer; left out above): "
                + (
                    ", ".join(f"pass {r['pass']} {r['id']} ({r['error']})" for r in failures)
                    or "none"
                ),
            ]
        ),
    ]
    if verdicts is not None:
        sources = sum(verdicts.values())
        judged = verdicts["correct"] + verdicts["partial"] + verdicts["wrong"]
        lines = [
            f"Checked by hand in `eval/highlight_check.md`: {sources} cited sources of the pass-1 "
            "answers.",
            "",
            "| Verdict | Sources |",
            "|---|---|",
            *(f"| {v} | {verdicts[v]} |" for v in VERDICTS),
        ]
        if judged:
            lines += [
                "",
                f"- Of the sources with a highlight, correct: "
                f"{verdicts['correct']}/{judged} ({verdicts['correct'] / judged:.0%}); correct "
                f"or partial: {verdicts['correct'] + verdicts['partial']}/{judged} "
                f"({(verdicts['correct'] + verdicts['partial']) / judged:.0%}).",
            ]
        if sources:
            lines.append(
                f"- Sources with support but no highlight: {verdicts['missing']}/{sources} "
                f"({verdicts['missing'] / sources:.0%})."
            )
        sections += ["## Highlights", "\n".join(lines)]
    sections += ["## Per question (pass 1)", "\n".join(rows)]
    return "\n\n".join(sections)


def _refusal_of(records: Sequence[Mapping[str, Any]], question_id: str) -> str:
    return next((str(r["refusal"]) for r in records if r["id"] == question_id), "?")


# Running


def read_run(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def latest_asks(records: Iterable[Mapping[str, Any]]) -> dict[tuple[int, str], dict[str, Any]]:
    """The newest record of each (pass, question)."""
    found: dict[tuple[int, str], dict[str, Any]] = {}
    for record in records:
        if record.get("type") == "ask":
            found[(record["pass"], record["id"])] = dict(record)
    return found


def failed(record: Mapping[str, Any]) -> bool:
    return bool(record["error"]) or "answer" not in record["events"]


def run(args: argparse.Namespace, questions: list[Question]) -> Path:
    name = args.run or datetime.now(UTC).date().isoformat()
    path = RUNS_DIR / f"{name}.jsonl"
    # An answer that failed is asked again on the next run.
    done = {key: r for key, r in latest_asks(read_run(path)).items() if not failed(r)}
    if not path.exists():
        RUNS_DIR.mkdir(exist_ok=True)
        started = datetime.now(UTC).isoformat(timespec="seconds")
        header = {"type": "run", "base_url": args.base_url, "user": USER, "pause_s": args.pause}
        append(path, {**header, "started_at": started})
    timeout = httpx.Timeout(args.timeout, connect=10)
    failures = 0
    with httpx.Client(base_url=args.base_url, headers={"X-User": USER}, timeout=timeout) as client:
        for run_pass in PASSES:
            for question in questions:
                if (run_pass, question.id) in done:
                    continue
                try:
                    record = ask(client, question, run_pass)
                except httpx.HTTPError as error:
                    sys.exit(f"Stopped at pass {run_pass} {question.id}: {error!r}. Run again.")
                append(path, record)
                print(
                    f"pass {run_pass} {question.id}: first text {record['client_ms']['first_text']}"
                    f" ms, total {record['client_ms']['total']} ms, cached {record['cached']}, "
                    f"model {record['model']}, refusal {record['refusal']}, error {record['error']}"
                )
                failures = failures + 1 if failed(record) else 0
                # Several in a row look like a quota, not one bad answer: stop instead of
                # asking into it.
                if failures >= MAX_FAILURES:
                    sys.exit(f"Stopped after {failures} failed answers. Run again later.")
                if not failed(record):
                    done[(run_pass, question.id)] = record
                # Pass 1 calls the LLM: keep under its tokens-per-minute limit, or the times
                # measure the provider's rate-limit waits.
                if run_pass == 1:
                    time.sleep(args.pause)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default="http://localhost:8012")
    parser.add_argument("--run", help="Run name. Default: today's date.")
    parser.add_argument("--timeout", type=float, default=180, help="Seconds per request.")
    parser.add_argument(
        "--pause", type=float, default=30, help="Seconds to wait after each pass-1 question."
    )
    parser.add_argument("--note", help="A sentence added to the report's header.")
    parser.add_argument(
        "--score", action="store_true", help="Only write the report from the run file."
    )
    args = parser.parse_args()

    questions = pick_questions(load_questions(QUESTIONS))
    name = args.run or datetime.now(UTC).date().isoformat()
    path = RUNS_DIR / f"{name}.jsonl" if args.score else run(args, questions)
    records = read_run(path)
    asks = latest_asks(records)
    chosen = [asks[(p, q.id)] for p in PASSES for q in questions if (p, q.id) in asks]
    meta = next((r for r in records if r.get("type") == "run"), {})
    collections = Counter(q.collection for q in questions)
    header = (
        f"Run `{name}` (`eval/stream_runs/{name}.jsonl`), started {meta.get('started_at', '?')}, "
        f"against `{meta.get('base_url', '?')}` as `{USER}`. {len(questions)} first-turn "
        f"questions ({', '.join(f'{c} {n}' for c, n in sorted(collections.items()))}), asked "
        "without filters, each in a new conversation; pass 2 asks them again. Pass 1 waited "
        f"{meta.get('pause_s', '?')} s after each question to stay under the provider's "
        "tokens-per-minute limit."
    )
    if args.note:
        header += f" {args.note}"
    verdicts = count_verdicts(HIGHLIGHT_CHECK.read_text()) if HIGHLIGHT_CHECK.exists() else None
    text = report(chosen, header=header, verdicts=verdicts)
    RESULTS.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
