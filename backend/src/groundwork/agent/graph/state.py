"""What the graph saves, and how it becomes a run again.

The state is plain JSON and holds no document text: a passage is saved as its chunk id and a hash
of its text (PassageRef), and read again with the user's access when the run resumes. A result
that quotes documents without numbering passages (an outline, a list) comes back as its one-line
summary.
"""

import dataclasses
from datetime import date
from typing import Any, TypedDict, cast

from groundwork.agent.evidence import Evidence, PassageRef
from groundwork.agent.memory import Transcript
from groundwork.agent.model_call import RunTotals
from groundwork.agent.tools import (
    Request,
    RequestKind,
    RunState,
    ToolResult,
    result_content,
)
from groundwork.domain.models import SearchFilters
from groundwork.llm.base import ToolUseBlock, Usage
from groundwork.qa.service import Refusal

JSON = dict[str, Any]

# Results whose content is the model's own words, a sum or a person's decision.
_KEPT_WHOLE = ("calculate", "create_ticket", "remember")


class Finding(TypedDict):
    """What a researcher reports to the supervisor and the writer: not its transcript."""

    task: str
    text: str
    numbers: list[int]


class GraphState(TypedDict, total=False):
    question: str
    history: list[list[str]]
    filters: JSON
    # Model calls made so far by whoever answers or researches.
    step: int
    # Who works now, on what, and what came of the earlier tasks (the supervisor's graph).
    worker: str
    task: str
    findings: list[Finding]
    # The current worker's finished steps, and the step in progress.
    transcript: list[JSON]
    said: str
    calls: list[JSON]
    results: list[JSON]
    # Code's memory of the run (RunState) and its totals.
    working: JSON
    totals: JSON
    spent: int
    # How the run ends.
    reply: str
    stopped: Refusal | None


def save_filters(filters: SearchFilters) -> JSON:
    return {
        "collections": list(filters.collections),
        "doc_types": list(filters.doc_types),
        "date_from": filters.date_from and filters.date_from.isoformat(),
        "date_to": filters.date_to and filters.date_to.isoformat(),
        "metadata": dict(filters.metadata),
    }


def load_filters(data: JSON) -> SearchFilters:
    return SearchFilters(
        collections=tuple(data["collections"]),
        doc_types=tuple(data["doc_types"]),
        date_from=date.fromisoformat(data["date_from"]) if data["date_from"] else None,
        date_to=date.fromisoformat(data["date_to"]) if data["date_to"] else None,
        metadata=data["metadata"],
    )


def save_call(call: ToolUseBlock) -> JSON:
    return {"id": call.id, "name": call.name, "input": dict(call.input)}


def load_call(data: JSON) -> ToolUseBlock:
    return ToolUseBlock(data["id"], data["name"], data["input"])


def save_result(result: ToolResult) -> JSON:
    whole = not result.ok or result.call.name in _KEPT_WHOLE
    return {
        "call": save_call(result.call),
        "content": result.content if whole else None,
        "ok": result.ok,
        "summary": result.summary,
        "duration_ms": result.duration_ms,
        "draft": result.draft,
        "request": result.request and dataclasses.asdict(result.request),
        "numbers": list(result.numbers),
    }


def load_result(data: JSON, evidence: Evidence) -> ToolResult:
    content = data["content"]
    if content is None:
        content = result_content("", data["numbers"], evidence) or f"(shortened) {data['summary']}"
    request = data["request"]
    return ToolResult(
        load_call(data["call"]),
        content,
        ok=data["ok"],
        summary=data["summary"],
        duration_ms=data["duration_ms"],
        draft=data["draft"],
        request=request and Request(cast(RequestKind, request["kind"]), request["draft"]),
        numbers=tuple(data["numbers"]),
    )


def save_transcript(transcript: Transcript) -> list[JSON]:
    return [
        {"text": step.text, "results": [save_result(result) for result in step.results]}
        for step in transcript.steps
    ]


def load_transcript(data: list[JSON], opening: str, state: RunState, max_tokens: int) -> Transcript:
    transcript = Transcript(opening, state, max_tokens=max_tokens)
    for step in data:
        transcript.add(step["text"], [load_result(r, state.evidence) for r in step["results"]])
    return transcript


def save_working(state: RunState) -> JSON:
    return {
        "evidence": [dataclasses.asdict(ref) for ref in state.evidence.refs],
        "figures": list(state.figures),
        "drafts": list(state.drafts),
        "listed": state.listed,
    }


def load_working(data: JSON) -> tuple[RunState, list[PassageRef]]:
    """The state, and the passages it still has to read (Toolbox.restore)."""
    state = RunState(figures=data["figures"], drafts=data["drafts"], listed=data["listed"])
    return state, [PassageRef(**ref) for ref in data["evidence"]]


def save_totals(totals: RunTotals) -> JSON:
    data = dataclasses.asdict(totals)
    # This process's clock means nothing to the next.
    del data["started"]
    return data


def load_totals(data: JSON, *, started: float) -> RunTotals:
    usage = [Usage(**each) for each in data["usage"]]
    return RunTotals(started=started, **{**data, "usage": usage})
