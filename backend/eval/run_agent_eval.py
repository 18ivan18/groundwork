"""The agent's engines against plain RAG, and the router (M8, M9). Run from backend/:

    uv run python eval/run_agent_eval.py route     # small model only: one short call a question
    uv run python eval/run_agent_eval.py ask       # every arm on the multi-hop questions
    uv run python eval/run_agent_eval.py score     # offline: writes eval/agent_results.md

`route` asks the router for every multi-hop question, a fixed sample of the single-fact ones and
the hand-labelled requests of eval/routes.jsonl, and times it. Contradiction, injection and
unanswerable questions are left out: either route is defensible for them.

`ask` answers each multi-hop question from the app's active index, as the question's user and
within its collection, once per arm: plain RAG and the three engines of AGENT_ENGINE. `--arms rag
graph` asks only those. The engines run without approvals or memories, so a ticket stays a draft.
Answers are appended to eval/agent_runs/<run>.jsonl, so a run stopped by a rate limit (exit status
2) resumes. An agent run takes several calls of up to about 8,000 tokens each: on Groq's free tier
the whole set needs several days' quota.
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import aclosing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from answer_metrics import context_recall
from run_answer_eval import (
    SourceKeys,
    TokenPacer,
    answer_record,
    append,
    git_commit,
    read_run,
    sample_questions,
    score_record,
)
from run_eval import Question, eval_collections, load_questions, question_access

from groundwork.agent.loop import AgentFinished
from groundwork.agent.router import ROUTE_TIMEOUT_SECONDS, AgentRouter
from groundwork.agent.service import AgentService
from groundwork.config import Settings
from groundwork.container import (
    Services,
    build_agent,
    build_router,
    build_services,
    open_app_store,
)
from groundwork.domain.models import Access, SearchFilters
from groundwork.ingestion.corpora_bundle import ensure_corpora
from groundwork.ingestion.corpus import corpus_entries
from groundwork.llm.base import LLMError, RateLimitError
from groundwork.llm.routing import LLMRouter
from groundwork.prompts.loader import load_prompt
from groundwork.qa.service import Answer, QAService

EVAL_DIR = Path(__file__).parent
RUNS_DIR = EVAL_DIR / "agent_runs"
RESULTS = EVAL_DIR / "agent_results.md"
ROUTES = EVAL_DIR / "routes.jsonl"
SINGLE_SAMPLE = 24
ENGINES = ("loop", "graph", "supervisor")
ARMS = ("rag", *ENGINES)
# Seconds between router calls: the free tier allows about ten a minute.
ROUTE_PAUSE = 6.5

Record = dict[str, Any]


# The router


def route_cases(questions: Sequence[Question]) -> list[Record]:
    """What to route and where each belongs."""
    singles = sample_questions([q for q in questions if q.type == "single"], SINGLE_SAMPLE)
    multi = [q for q in questions if q.type == "multi_hop"]
    return [
        *({"id": q.id, "question": q.question, "route": "rag"} for q in singles),
        *({"id": q.id, "question": q.question, "route": "agent"} for q in multi),
        *(json.loads(line) for line in ROUTES.read_text().splitlines() if line.strip()),
    ]


async def run_routes(path: Path, cases: Sequence[Record]) -> bool:
    settings = Settings()
    llm = build_router(settings).for_task("route").only_first()
    prompt = load_prompt("route", directory=settings.prompts_dir)
    # Longer than the app allows, so a slow answer is measured rather than cut off.
    router = AgentRouter(llm, prompt, timeout_seconds=30)
    done = {(r["id"], r["prompt"]) for r in read_run(path) if r["type"] == "route"}
    pending = [c for c in cases if (c["id"], prompt.label) not in done]
    for number, case in enumerate(pending, start=1):
        started = time.perf_counter()
        decision = await router.route(case["question"])
        ms = round((time.perf_counter() - started) * 1000)
        if decision.failed:
            print(f"Stopped at {case['id']}: the router's model failed. Run it again to resume.")
            return False
        record = {
            "type": "route",
            **case,
            "routed": decision.route,
            "reason": decision.reason,
            "ms": ms,
            "model": llm.chain[0].model,
            "prompt": prompt.label,
            "commit": git_commit(),
            "asked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        append(path, record)
        mark = "ok" if decision.route == case["route"] else f"WRONG, wanted {case['route']}"
        print(f"[{number}/{len(pending)}] {case['id']}: {decision.route} ({mark}) {ms} ms")
        await asyncio.sleep(ROUTE_PAUSE)
    return True


def percentile(values: Sequence[int], share: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(share * (len(ordered) - 1)))]


def route_section(records: Sequence[Record]) -> str:
    """One table for each version of the prompt, the newest first."""
    routed = [r for r in records if r["type"] == "route"]
    if not routed:
        return "Not measured yet."
    prompts = list(dict.fromkeys(r["prompt"] for r in reversed(routed)))
    return "\n\n".join(prompt_section([r for r in routed if r["prompt"] == p]) for p in prompts)


def unfinished_routes(records: Sequence[Record], cases: Sequence[Record]) -> str:
    """A warning when the newest prompt was not asked everything: its share is of fewer questions,
    so it can't be read against an older prompt's. Beside it, the older one's on the same ones."""
    by_prompt: dict[str, dict[str, bool]] = {}
    for r in records:
        if r["type"] == "route":
            by_prompt.setdefault(r["prompt"], {})[r["id"]] = r["routed"] == r["route"]
    if not by_prompt:
        return ""
    *older, newest = by_prompt
    asked = by_prompt[newest]
    if len(asked) >= len(cases):
        return ""
    text = f"**{newest} is not finished: {len(asked)} of {len(cases)} questions asked.**"
    for prompt in older[-1:]:
        same = by_prompt[prompt].keys() & asked.keys()
        text += (
            f" On the {len(same)} that {prompt} was also asked, {newest} has "
            f"{sum(asked[i] for i in same)} right and {prompt} "
            f"{sum(by_prompt[prompt][i] for i in same)}."
        )
    return text + "\n\n"


def prompt_section(records: Sequence[Record]) -> str:
    rows = list({r["id"]: r for r in records}.values())
    times = [r["ms"] for r in rows]
    right = [r for r in rows if r["routed"] == r["route"]]
    slow = sum(ms > ROUTE_TIMEOUT_SECONDS * 1000 for ms in times)
    lines = [
        f"### {rows[-1]['prompt']}",
        "",
        f"{len(right)}/{len(rows)} right, with `{rows[-1]['model']}`. "
        f"Median {round(statistics.median(times))} ms, 95th percentile "
        f"{percentile(times, 0.95)} ms; {slow} took longer than the "
        f"{ROUTE_TIMEOUT_SECONDS:.0f} s after which the app goes to plain RAG.",
        "",
        "| Belongs to | Routed to rag | Routed to agent |",
        "|---|---|---|",
    ]
    for wanted in ("rag", "agent"):
        counts = Counter(r["routed"] for r in rows if r["route"] == wanted)
        lines.append(f"| {wanted} | {counts['rag']} | {counts['agent']} |")
    if wrong := [r for r in rows if r["routed"] != r["route"]]:
        lines += ["", "Wrong:", ""]
        lines += [f"- {r['id']} to {r['routed']}: {r['question']} (*{r['reason']}*)" for r in wrong]
    return "\n".join(lines)


# The agent against plain RAG


async def answer_with(
    arm: str,
    qa: QAService,
    agents: Mapping[str, AgentService],
    question: Question,
    access: Access,
) -> tuple[Answer, list[Record]]:
    filters = SearchFilters(collections=(question.collection,))
    if arm == "rag":
        return await qa.ask(question.question, filters, access=access), []
    run = agents[arm].run(question.question, filters=filters, access=access)
    async with aclosing(run) as events:
        async for event in events:
            if isinstance(event, AgentFinished):
                return event.answer, event.steps
    raise AssertionError("The agent's run did not finish.")


def agents_for(
    arms: Sequence[str], settings: Settings, router: LLMRouter, services: Services
) -> dict[str, AgentService]:
    """An agent per engine asked for, all over the same retriever, models and limits."""
    agents = {}
    for engine in ENGINES:
        if engine in arms:
            chosen = settings.model_copy(update={"agent_engine": engine})
            agent = build_agent(chosen, router, services.retriever, services.store)
            if agent is None:
                sys.exit("The agent or route task has no model with a key.")
            agents[engine] = agent
    return agents


async def ask(
    settings: Settings, path: Path, questions: list[Question], pace: int, arms: Sequence[str]
) -> bool:
    router = build_router(settings)
    pacer = TokenPacer(pace)
    access = question_access(settings, questions)
    done = {(r["id"], r["arm"]) for r in read_run(path) if r["type"] == "answer"}
    async with open_app_store(settings) as opened:
        services = build_services(settings, opened.store, opened.embedder, router=router)
        agents = agents_for(arms, settings, router, services)
        for question in questions:
            for arm in arms:
                if (question.id, arm) in done:
                    continue
                await asyncio.to_thread(pacer.wait)
                started = time.perf_counter()
                try:
                    answer, steps = await answer_with(
                        arm, services.qa, agents, question, access[question.id]
                    )
                except RateLimitError as error:
                    print(f"Stopped at {question.id} ({arm}): {error} Run `ask` again to resume.")
                    return False
                except LLMError as error:
                    append(
                        path, {"type": "error", "id": question.id, "arm": arm, "error": str(error)}
                    )
                    pacer.record(None)
                    print(f"{question.id} {arm}: error: {error}")
                    continue
                record = answer_record(question, answer)
                record |= {
                    "arm": arm,
                    "steps": steps,
                    "total_ms": round((time.perf_counter() - started) * 1000),
                    "index": opened.store.index.name,
                    "commit": git_commit(),
                }
                append(path, record)
                pacer.record((answer.input_tokens or 0) + (answer.output_tokens or 0))
                print(f"{question.id} {arm}: {answer.refusal or 'answered'}, {len(steps)} steps")
    return True


def arm_section(records: Sequence[Record], questions: Sequence[Question], keys: SourceKeys) -> str:
    latest = {(r["id"], r["arm"]): r for r in records if r["type"] in ("answer", "error")}
    asked = [q for q in questions if any((q.id, arm) in latest for arm in ARMS)]
    if not asked:
        return "Not measured yet: `uv run python eval/run_agent_eval.py ask`."
    lines = [
        "| Question | Arm | Outcome | Evidence found | Steps | Tool calls | Failed calls "
        "| Tokens | Seconds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    totals: dict[str, list[Record]] = {arm: [] for arm in ARMS}
    for question in asked:
        for arm in ARMS:
            record = latest.get((question.id, arm))
            if record is None or record["type"] == "error":
                reason = "not asked" if record is None else "error"
                lines.append(f"| {question.id} | {arm} | {reason} | | | | | | |")
                continue
            correct = bool(score_record(question, "", record, keys).correct)
            calls = [call for step in record["steps"] for call in step["calls"]]
            tools = Counter(call["name"] for call in calls)
            tokens = (record["input_tokens"] or 0) + (record["output_tokens"] or 0)
            recall = context_recall(record["retrieved"], question, keys)
            outcome = (
                "right" if correct else f"refused ({record['refusal']})" if record["refusal"]
                else "wrong"
            )  # fmt: skip
            totals[arm].append({"correct": correct, "tokens": tokens, "ms": record["total_ms"]})
            lines.append(
                f"| {question.id} | {arm} | {outcome} | {recall:.2f} | {len(record['steps'])} "
                f"| {', '.join(f'{n} {name}' for name, n in tools.items()) or '—'} "
                f"| {sum(not call['ok'] for call in calls)} | {tokens:,} "
                f"| {record['total_ms'] / 1000:.1f} |"
            )
    summary = [
        f"- **{arm}**: {sum(r['correct'] for r in rows)}/{len(rows)} right, "
        f"{statistics.mean(r['tokens'] for r in rows):,.0f} tokens and "
        f"{statistics.median(r['ms'] for r in rows) / 1000:.1f} s (median) per question"
        for arm, rows in totals.items()
        if rows
    ]
    return "\n".join([*summary, "", *lines])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["route", "ask", "score"])
    parser.add_argument("--run", default="agent-1", help="The run's name.")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS, help="For `ask`.")
    parser.add_argument("--tokens-per-minute", type=int, default=7_000)
    args = parser.parse_args()
    RUNS_DIR.mkdir(exist_ok=True)
    path = RUNS_DIR / f"{args.run}.jsonl"
    questions = load_questions(EVAL_DIR / "questions.jsonl")
    multi = [q for q in questions if q.type == "multi_hop"]
    if args.command == "route":
        return 0 if asyncio.run(run_routes(path, route_cases(questions))) else 2
    settings = Settings()
    if args.command == "ask":
        return (
            0 if asyncio.run(ask(settings, path, multi, args.tokens_per_minute, args.arms)) else 2
        )
    keys = SourceKeys(corpus_entries(ensure_corpora(settings), eval_collections(questions)))
    records = read_run(path)
    text = "\n\n".join(
        [
            "# The agent and the router",
            f"Written by `eval/run_agent_eval.py score` from the run `{args.run}`.",
            "## Router",
            unfinished_routes(records, route_cases(questions)) + route_section(records),
            "## The agent's engines against plain RAG, multi-hop questions",
            arm_section(records, multi, keys),
        ]
    )
    RESULTS.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
