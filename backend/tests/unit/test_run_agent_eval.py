"""The agent eval's scoring (M8), offline."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

from run_agent_eval import (
    ENGINES,
    agents_for,
    arm_section,
    percentile,
    route_cases,
    route_section,
    unfinished_routes,
)
from run_answer_eval import SourceKeys
from run_eval import Question, load_questions

from groundwork.config import Settings
from groundwork.domain.models import DocumentMeta
from groundwork.ingestion.corpus import CorpusEntry
from groundwork.llm.fake import FakeLLM
from groundwork.llm.routing import LLMRouter

META = DocumentMeta(
    title="Jobs", collection_id="c", doc_type="docs", doc_date=None, filename="jobs.md", metadata={}
)
KEYS = SourceKeys([CorpusEntry(Path("jobs.md"), "jobs", META)])
QUESTION = Question(
    id="q1",
    collection="c",
    question="Backoff limit and revisions?",
    type="multi_hop",
    documents=("jobs",),
    evidence=("limit is 6", "10 revisions"),
    expected=("6", "10"),
)


def answered(arm: str, answer: str, *texts: str, calls: int = 0, **fields: Any) -> dict[str, Any]:
    passages = [{"id": 1, "collection": "c", "filename": "jobs.md", "text": t} for t in texts]
    call = {"name": "search_docs", "ok": True}
    return {
        "type": "answer",
        "id": "q1",
        "arm": arm,
        "answer": answer,
        "refusal": None,
        "sources": passages[:1],
        "retrieved": passages,
        "retrieval_ms": 1,
        "generation_ms": 1,
        "input_tokens": 1000,
        "output_tokens": 100,
        "steps": [{"step": n + 1, "calls": [call]} for n in range(calls)],
        "total_ms": 2000,
        **fields,
    }


def test_the_arms_are_compared_question_by_question() -> None:
    records = [
        answered("rag", "", "limit is 6", refusal="model"),
        answered("graph", "It is 6 and 10 [1].", "limit is 6", "10 revisions", calls=2),
    ]

    text = arm_section(records, [QUESTION], KEYS)

    assert "- **rag**: 0/1 right" in text and "- **graph**: 1/1 right" in text
    assert "| q1 | rag | refused (model) | 0.50 | 0 | — | 0 | 1,100 | 2.0 |" in text
    assert "| q1 | graph | right | 1.00 | 2 | 2 search_docs | 0 | 1,100 | 2.0 |" in text


def test_an_arm_not_asked_or_failed_is_not_counted_as_wrong() -> None:
    text = arm_section([{"type": "error", "id": "q1", "arm": "loop"}], [QUESTION], KEYS)

    assert "| q1 | rag | not asked |" in text and "| q1 | loop | error |" in text
    assert "right" not in text
    assert "Not measured yet" in arm_section([], [QUESTION], KEYS)


def test_every_engine_is_an_arm_that_can_be_built() -> None:
    assert set(ENGINES) == set(get_args(Settings.model_fields["agent_engine"].annotation))

    router = LLMRouter({"agent": FakeLLM([]), "route": FakeLLM([])}, 8000)
    services = SimpleNamespace(retriever=None, store=None)
    agents = agents_for(["rag", "loop", "supervisor"], Settings(), router, services)

    assert list(agents) == ["loop", "supervisor"]
    assert type(agents["loop"].agent) is not type(agents["supervisor"].agent)


def test_the_router_has_a_table_for_each_prompt_with_its_newest_decisions() -> None:
    def route(
        case: str, wanted: str, routed: str, ms: int, prompt: str = "route-1"
    ) -> dict[str, Any]:
        return {
            "type": "route", "id": case, "question": "?", "route": wanted, "routed": routed,
            "reason": "Because.", "ms": ms, "model": "m", "prompt": prompt,
        }  # fmt: skip

    text = route_section(
        [
            route("a", "rag", "agent", 9000),
            route("a", "rag", "rag", 300),
            route("b", "agent", "rag", 5000),
            route("b", "agent", "agent", 400, "route-2"),
        ]
    )

    newest, before = text.split("### route-1")
    assert newest.startswith("### route-2") and "1/1 right" in newest
    text = before
    assert "1/2 right" in text
    assert "1 took longer than the 4 s" in text
    assert "| rag | 1 | 0 |" in text and "| agent | 1 | 0 |" in text
    assert "- b to rag: ? (*Because.*)" in text


def test_a_prompt_not_asked_everything_is_compared_on_the_same_questions() -> None:
    def route(case: str, prompt: str, right: bool) -> dict[str, Any]:
        routed = "rag" if right else "agent"
        return {"type": "route", "id": case, "route": "rag", "routed": routed, "prompt": prompt}

    cases = [{"id": case} for case in "abc"]
    before = [route("a", "route-1", True), route("b", "route-1", False)]

    text = unfinished_routes([*before, route("a", "route-2", True)], cases)

    assert "route-2 is not finished: 1 of 3" in text
    assert "On the 1 that route-1 was also asked, route-2 has 1 right and route-1 1." in text
    assert unfinished_routes([*before, route("c", "route-1", True)], cases) == ""


def test_the_routed_questions_are_fixed_and_labelled() -> None:
    questions = load_questions(Path(__file__).parents[2] / "eval" / "questions.jsonl")

    cases = route_cases(questions)

    assert cases == route_cases(questions)
    assert len({case["id"] for case in cases}) == len(cases)
    assert {case["route"] for case in cases} == {"rag", "agent"}


def test_percentile() -> None:
    assert percentile([30, 10, 20], 0.95) == 30
    assert percentile([5], 0.95) == 5
