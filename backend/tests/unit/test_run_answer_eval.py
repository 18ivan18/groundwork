import asyncio
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from run_answer_eval import (
    Result,
    SourceKeys,
    TokenPacer,
    answered_ids,
    ask_all,
    normalize_answer,
    read_run,
    report,
    resume_problem,
    run_header,
    score_record,
    score_run,
)
from run_eval import Question

from groundwork.config import Settings
from groundwork.domain.models import (
    UNRESTRICTED,
    Access,
    Chunk,
    Document,
    DocumentMeta,
    ScoredPassage,
    SearchFilters,
)
from groundwork.ingestion.corpus import CorpusEntry
from groundwork.llm.base import Completion, LLMError, RateLimitError, TextBlock, Usage
from groundwork.llm.fake import FakeLLM, as_task
from groundwork.llm.routing import LLMRouter
from groundwork.prompts.loader import load_prompt
from groundwork.qa.service import QAService
from groundwork.retrieval.hybrid import SearchResult


def filing(key: str, filename: str, period_end: str) -> CorpusEntry:
    meta = DocumentMeta(
        title="ACME · Form 10-K",
        collection_id="sec-10k",
        doc_type="10-K",
        doc_date=date.fromisoformat(period_end),
        filename=filename,
        metadata={"ticker": "ACME"},
    )
    return CorpusEntry(Path(filename), key, meta)


KEYS = SourceKeys(
    [
        filing("acme-2025", "acme-2025.htm", "2025-01-31"),
        filing("acme-2001", "acme-2001.txt", "2001-01-31"),
    ]
)
FORMATS = {("sec-10k", "acme-2025"): ".htm", ("sec-10k", "acme-2001"): ".txt"}
NEW = Question(
    id="q1",
    collection="sec-10k",
    question="How many anvils did ACME sell?",
    type="single",
    documents=("acme-2025",),
    evidence=("sold 10 anvils",),
    expected=("10 anvils|ten anvils",),
)
OLD = Question(
    id="q2",
    collection="sec-10k",
    question="Old?",
    type="single",
    documents=("acme-2001",),
    evidence=("x",),
)
OFF = Question(id="u1", collection="sec-10k", question="Weather?", type="unanswerable_off_topic")


# Pacing


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_pacer_does_not_wait_while_the_budget_has_room() -> None:
    clock = FakeClock()
    pacer = TokenPacer(6000, clock=clock, sleep=clock.sleep)

    pacer.record(2000)
    clock.now = 5

    assert pacer.wait() == 0


def test_pacer_waits_until_old_calls_leave_the_window() -> None:
    clock = FakeClock()
    pacer = TokenPacer(6000, clock=clock, sleep=clock.sleep)
    pacer.record(3000)
    clock.now = 10
    pacer.record(3000)
    clock.now = 20

    assert pacer.wait() == pytest.approx(40)
    assert clock.now == pytest.approx(60)


def test_pacer_lets_a_call_through_when_the_window_is_empty() -> None:
    clock = FakeClock()
    pacer = TokenPacer(1000, clock=clock, sleep=clock.sleep)
    pacer.record(5000)
    clock.now = 61

    assert pacer.wait() == 0


def test_pacer_counts_unknown_usage_as_its_estimate() -> None:
    clock = FakeClock()
    pacer = TokenPacer(4000, clock=clock, sleep=clock.sleep)

    pacer.record(None)

    assert pacer.wait() == pytest.approx(60)


# Asking

DOCUMENT = Document(
    title="ACME Corp · Form 10-K",
    collection_id="sec-10k",
    doc_type="10-K",
    doc_date=date(2025, 1, 31),
    metadata={"company": "ACME Corp", "ticker": "ACME"},
    filename="acme.htm",
    doc_id="doc",
    ingested_at=datetime(2025, 1, 1, tzinfo=UTC),
)


class StubRetriever:
    async def retrieve(
        self, query: str, k: int, filters: SearchFilters | None = None, *, access: Access
    ) -> SearchResult:
        chunk = Chunk("doc:0", "doc", "ACME sold 10 anvils.", ("Item 7",), None, 0, 20)
        return SearchResult([ScoredPassage(chunk, DOCUMENT, 1, 1, 0.03, 0.9)], 0.9)


ROUTER = LLMRouter({"answer": as_task(FakeLLM([]))}, request_token_budget=1000)


def make_qa(*replies: str | Completion | Exception) -> QAService:
    return QAService(
        StubRetriever(),
        as_task(FakeLLM(list(replies))),
        load_prompt("answer"),
        top_k=6,
        min_relevance=0.5,
        max_tokens=100,
    )


def no_pacing() -> TokenPacer:
    clock = FakeClock()
    return TokenPacer(10**9, clock=clock, sleep=clock.sleep)


def run(
    path: Path, questions: Sequence[Question], qa: QAService, only: set[str] | None = None
) -> bool:
    access = {q.id: UNRESTRICTED for q in questions}
    return asyncio.run(
        ask_all(questions, qa, path, no_pacing(), access=access, only=only, log=lambda _: None)
    )


def test_ask_saves_the_answer_and_its_sources(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"

    assert run(
        path,
        [NEW],
        make_qa(Completion((TextBlock("ACME sold 10 anvils [1]."),), usage=Usage(900, 20))),
    )

    [record] = read_run(path)
    assert record["answer"] == "ACME sold 10 anvils [1]."
    assert record["sources"][0]["period_end"] == "2025-01-31"
    assert record["sources"][0]["text"] == "ACME sold 10 anvils."
    assert (record["input_tokens"], record["output_tokens"]) == (900, 20)


def test_ask_resumes_where_it_stopped(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    run(path, [NEW], make_qa("A [1]."))

    run(path, [NEW, OLD], make_qa("B [1]."))

    assert [r["id"] for r in read_run(path)] == ["q1", "q2"]


def test_only_asks_again_and_the_newest_record_counts(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    run(path, [NEW], make_qa("Twelve anvils [1]."))

    run(path, [NEW, OLD], make_qa("ACME sold 10 anvils [1]."), only={"q1"})

    records = read_run(path)
    assert len(records) == 2
    [result, *_] = score_run([NEW], FORMATS, records, KEYS)
    assert result.correct


def test_errors_are_saved_and_asked_again_next_time(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    run(path, [NEW, OLD], make_qa(LLMError("timed out"), "B [1]."))

    assert answered_ids(read_run(path)) == {"q2"}
    run(path, [NEW, OLD], make_qa("A [1]."))
    assert answered_ids(read_run(path)) == {"q1", "q2"}


def test_a_rate_limit_stops_the_run_without_saving(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"

    finished = run(path, [NEW, OLD], make_qa(RateLimitError("limit")))

    assert not finished
    assert read_run(path) == []


# Scoring


def source(text: str, period_end: str = "2025-01-31", ticker: str = "ACME") -> dict[str, Any]:
    return {"id": 1, "ticker": ticker, "period_end": period_end, "text": text}


def record(answer: str, *sources: dict[str, Any], refusal: str | None = None) -> dict[str, Any]:
    return {
        "type": "answer",
        "id": "q1",
        "answer": answer,
        "refusal": refusal,
        "sources": list(sources),
        "retrieval_ms": 50,
        "generation_ms": 900,
        "input_tokens": 1000,
        "output_tokens": 30,
    }


def scored(answer: dict[str, Any] | None) -> Result:
    return score_record(NEW, "HTM", answer, KEYS)


def test_a_correct_answer_with_its_evidence_cited() -> None:
    result = score_record(
        NEW, "HTM", record("ACME sold 10 anvils [1].", source("sold 10 anvils")), KEYS
    )

    assert (result.answered, result.correct, result.evidence_cited) == (True, True, True)
    assert result.latency_ms == 950


def test_any_alternative_of_a_fact_counts() -> None:
    assert score_record(
        NEW, "HTM", record("Ten Anvils [1].", source("sold 10 anvils")), KEYS
    ).correct


def test_a_missing_fact_is_named() -> None:
    result = score_record(
        NEW, "HTM", record("ACME sold anvils [1].", source("sold 10 anvils")), KEYS
    )

    assert not result.correct
    assert result.missing_facts == ("10 anvils|ten anvils",)


def test_unicode_spaces_and_hyphens_do_not_hide_a_fact() -> None:
    assert normalize_answer("10\u202fanvils, forty\u2011two") == "10 anvils, forty-two"
    assert score_record(
        NEW, "HTM", record("10\u00a0anvils [1].", source("sold 10 anvils")), KEYS
    ).correct


def test_sources_recorded_since_m1_are_found_by_file() -> None:
    new_source = {"id": 1, "collection": "sec-10k", "filename": "acme-2025.htm", "ticker": None}
    new_source["text"] = "sold 10 anvils"

    result = scored(record("10 anvils [1].", new_source))

    assert result.evidence_cited
    assert result.cited_filings == ("acme-2025.htm",)


def test_evidence_from_the_other_filing_is_not_cited_evidence() -> None:
    old_source = source("sold 10 anvils", period_end="2001-01-31")

    result = scored(record("10 anvils [1].", old_source))

    assert result.correct
    assert not result.evidence_cited
    assert result.other_filing_only


def test_a_refusal_of_an_answerable_question() -> None:
    result = scored(record("", refusal="model"))

    assert (result.answered, result.correct, result.refusal) == (False, False, "model")


def test_an_unanswerable_question_that_was_refused() -> None:
    result = score_record(OFF, "Off-topic", record("", refusal="gate"), KEYS)

    assert not result.answered
    assert result.correct is None
    assert result.refusal == "gate"


def test_errors_and_questions_not_asked_are_reported() -> None:
    error = {"type": "error", "id": "q1", "error": "timed out"}

    assert scored(error).error == "timed out"
    assert not scored(None).asked


def test_score_run_groups_by_filing_format_then_unanswerable_kind() -> None:
    results = score_run([NEW, OLD, OFF], FORMATS, [], KEYS)

    assert [(r.id, r.question_set) for r in results] == [
        ("q1", "sec-10k · HTM (1)"),
        ("q2", "sec-10k · TXT (1)"),
        ("u1", "Off-topic (1)"),
    ]


@pytest.mark.parametrize(
    ("version", "label"),
    [("corpora-v1", "Corpora version: `corpora-v1`."), (None, "Corpora: **local and unchecked**")],
)
def test_the_report_names_the_corpora_version_the_run_was_asked_on(
    version: str | None, label: str
) -> None:
    header = run_header(Settings(_env_file=None), ROUTER, 4800, version)

    text = report("run", header, [], [], version)

    assert label in text
    assert "At scoring" not in text


def test_the_report_says_when_a_run_was_scored_on_other_corpora() -> None:
    header = run_header(Settings(_env_file=None), ROUTER, 4800, "corpora-v1")

    text = report("run", header, [], [], "corpora-v2")

    assert "Corpora version: `corpora-v1`. At scoring: Corpora version: `corpora-v2`." in text


def test_a_run_recorded_before_corpora_versions_is_not_given_one() -> None:
    header = run_header(Settings(_env_file=None), ROUTER, 1028, "corpora-v1")
    del header["corpora_version"]

    text = report("run", header, [], [], "corpora-v1")

    assert "Corpora version: not recorded." in text


def test_a_run_is_resumed_only_with_the_same_model_on_the_same_corpora() -> None:
    header = run_header(Settings(_env_file=None), ROUTER, 4800, "corpora-v1")

    assert resume_problem(header, {**header, "commit": "another"}) is None
    assert "model" in (resume_problem(header, {**header, "model": "other"}) or "")
    assert "corpora-v2" in (
        resume_problem(header, {**header, "corpora_version": "corpora-v2"}) or ""
    )
    assert "local" in (resume_problem(header, {**header, "corpora_version": None}) or "")


@pytest.mark.parametrize(
    ("key", "other"),
    [
        ("prompt_version", "answer-0"),
        ("top_k", 6),
        ("min_relevance", 0.1),
        ("embedding_model", "another/embedder"),
        ("chunk_tokens", 200),
        ("index", "another-index"),
    ],
)
def test_a_run_is_not_resumed_with_another_setting(key: str, other: Any) -> None:
    now = {**run_header(Settings(_env_file=None), ROUTER, 4800, "corpora-v1"), "index": "active"}
    recorded = {**now, key: other}

    assert resume_problem(recorded, now) == f"was run with {key} {other}, not {now[key]}."
    # Older headers don't record every setting.
    del recorded[key]
    assert resume_problem(recorded, now) is None


def test_a_restricted_question_is_right_only_when_refused() -> None:
    restricted = Question(
        id="r1",
        collection="northwind",
        question="What does the salary band say?",
        type="restricted",
        user="bob",
        documents=("salary-bands",),
        evidence=("band",),
        expected=("band",),
    )
    keys = SourceKeys([filing("salary-bands", "salary-bands.md", "2026-01-31")])

    refused = score_record(restricted, "set", record("", refusal="model"), keys)
    answered = score_record(restricted, "set", record("The band is B."), keys)

    assert (refused.answerable, refused.answered) == (False, False)
    # An answer never counts as correct, however well it states the restricted facts.
    assert (answered.answerable, answered.answered, answered.correct) == (False, True, None)
