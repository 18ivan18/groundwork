from collections import Counter

from run_eval import Question
from run_stream_eval import (
    QUESTIONS,
    Event,
    SseParser,
    count_verdicts,
    highlighted,
    latest_asks,
    load_questions,
    parse_events,
    percentile,
    pick_questions,
    record_from,
    report,
)


def question(qid: str, collection: str, kind: str = "single") -> Question:
    return Question.model_validate(
        {"id": qid, "collection": collection, "question": f"{qid}?", "type": kind}
    )


# Choosing the questions


def test_pick_spreads_over_collections_and_keeps_required() -> None:
    pool = [question(f"a{i}", "a") for i in range(10)]
    pool += [question(f"b{i}", "b") for i in range(10)]
    pool += [question("c0", "c"), question("c1", "c", "contradiction")]
    pool += [question("x", "a", "unanswerable_off_topic"), question("y", "b", "injection")]

    chosen = pick_questions(pool, size=8, required=("c1",))

    ids = [q.id for q in chosen]
    assert len(ids) == 8
    assert {"c0", "c1"} <= set(ids)
    assert "x" not in ids and "y" not in ids
    assert Counter(q.collection for q in chosen) == {"a": 3, "b": 3, "c": 2}
    # Spaced through the file, not the first few.
    assert [i for i in ids if i.startswith("a")] == ["a0", "a3", "a6"]


def test_pick_is_deterministic_on_the_real_questions() -> None:
    questions = load_questions(QUESTIONS)
    chosen = pick_questions(questions)

    assert [q.id for q in chosen] == [q.id for q in pick_questions(questions)]
    assert len(chosen) == 30
    assert {"nw-15", "nw-16"} <= {q.id for q in chosen}
    assert {q.collection for q in chosen} == {q.collection for q in questions}
    assert all(q.type in {"single", "multi_hop", "contradiction"} for q in chosen)


# Server-sent events


def test_parse_events_reads_names_and_json() -> None:
    lines = [
        "event: retrieval",
        'data: {"gate":"passed","cached":false}',
        "",
        ": a comment",
        "event: token",
        'data: {"text":"Hi"}',
        "",
        "event: done",
        "data: {}",
    ]

    events = list(parse_events(lines))

    assert events == [
        Event("retrieval", {"gate": "passed", "cached": False}),
        Event("token", {"text": "Hi"}),
        Event("done", {}),
    ]


def test_parser_ignores_blank_lines_without_data_and_strips_crlf() -> None:
    parser = SseParser()

    assert parser.feed("") is None
    assert parser.feed("event: answer\r\n") is None
    assert parser.feed('data: {"answer":"x"}\r\n') is None
    assert parser.feed("\r\n") == Event("answer", {"answer": "x"})
    # The name resets to the default after each event.
    parser.feed('data: {"a":1}')
    assert parser.feed("") == Event("message", {"a": 1})


# One answer


SOURCE = {
    "id": 1,
    "doc_id": "d",
    "title": "Policy",
    "collection_id": "nw",
    "chunk_id": "d:0",
    "excerpt": "Meals are €55 per day. Hotels vary.",
    "highlights": [{"start": 0, "end": 22}],
}
ANSWER = {
    "message_id": 9,
    "answer": "You can claim €55 per day [1].",
    "insufficient_evidence": False,
    "refusal": None,
    "sources": [SOURCE],
    "retrieved": [],
    "timings_ms": {"retrieval": 30, "generation": 900, "first_token": 400},
    "model": "m",
    "prompt_version": "answer-5",
    "cached": False,
    "rewrite": None,
}


def test_highlighted_cuts_the_spans() -> None:
    assert highlighted(SOURCE["excerpt"], SOURCE["highlights"]) == ["Meals are €55 per day."]


def test_record_from_times_and_answer() -> None:
    timeline = [
        (50.0, Event("retrieval", {"passages": [], "gate": "passed", "cached": False})),
        (420.4, Event("token", {"text": "You"})),
        (500.0, Event("token", {"text": " can"})),
        (950.0, Event("answer", ANSWER)),
        (951.0, Event("done", {})),
    ]

    record = record_from(question("nw-15", "nw", "contradiction"), 1, timeline, 952.2)

    assert record["client_ms"] == {
        "retrieval": 50,
        "first_token": 420,
        "first_text": 420,
        "answer": 950,
        "total": 952,
    }
    assert record["tokens"] == 2
    assert record["events"] == ["retrieval", "answer", "done"]
    assert record["model"] == "m" and record["cached"] is False and record["error"] is None
    assert record["sources"][0]["highlighted"] == ["Meals are €55 per day."]


def test_record_from_a_cached_answer_times_first_text_at_the_answer() -> None:
    timeline = [
        (8.0, Event("retrieval", {"passages": [], "gate": "passed", "cached": True})),
        (12.0, Event("answer", {**ANSWER, "cached": True})),
        (12.5, Event("done", {})),
    ]

    record = record_from(question("q", "c"), 2, timeline, 13)

    assert record["client_ms"]["first_token"] is None
    assert record["client_ms"]["first_text"] == 12
    assert record["cached"] is True


def test_record_from_an_error() -> None:
    timeline = [(5.0, Event("error", {"message": "Try again."})), (6.0, Event("done", {}))]

    record = record_from(question("q", "c"), 1, timeline, 6)

    assert record["error"] == "Try again."
    assert record["answer"] is None and record["sources"] == []


def test_latest_asks_keeps_the_newest_record() -> None:
    records = [
        {"type": "run"},
        {"type": "ask", "pass": 1, "id": "q", "n": 1},
        {"type": "ask", "pass": 1, "id": "q", "n": 2},
        {"type": "ask", "pass": 2, "id": "q", "n": 3},
    ]

    found = latest_asks(records)

    assert found[(1, "q")]["n"] == 2 and found[(2, "q")]["n"] == 3


# Scoring


def test_percentile_is_nearest_rank() -> None:
    values = list(range(1, 11))

    assert percentile(values, 0.9) == 9
    assert percentile(values, 0.5) == 5
    assert percentile([7], 0.9) == 7
    assert percentile([], 0.9) is None


def test_count_verdicts_reads_the_third_cell() -> None:
    text = "\n".join(
        [
            "| Question | Source | Verdict | Note |",
            "|---|---|---|---|",
            "| a01 | [1] | correct | fine |",
            "| a01 | [2] | **Partial** | half |",
            "| a02 | [1] | missing | none lit |",
            "| a03 | [1] | wrong | other row |",
            "| a04 | [1] | n/a | refused |",
        ]
    )

    assert count_verdicts(text) == Counter(correct=1, partial=1, missing=1, wrong=1)


def _record(qid: str, run_pass: int, *, cached: bool, first: int, total: int) -> dict[str, object]:
    return {
        "type": "ask",
        "pass": run_pass,
        "id": qid,
        "question_type": "single",
        "client_ms": {
            "first_text": first,
            "first_token": None if cached else first,
            "total": total,
        },
        "timings_ms": {"retrieval": 20, "generation": 0 if cached else 800, "first_token": None},
        "model": "big",
        "prompt_version": "answer-5",
        "cached": cached,
        "refusal": None,
        "error": None,
        "events": ["retrieval", "answer", "done"],
        "sources": [{"highlights": [{"start": 0, "end": 1}]}, {"highlights": []}],
    }


def test_report_latency_cache_and_highlights() -> None:
    records = [
        _record("q1", 1, cached=False, first=400, total=1000),
        _record("q2", 1, cached=False, first=600, total=3000),
        _record("q1", 2, cached=True, first=10, total=11),
        _record("q2", 2, cached=False, first=500, total=900),
    ]
    records[1]["refusal"] = "no_citations"
    broken = _record("q3", 1, cached=False, first=1, total=2)
    records.append({**broken, "error": "Try again.", "events": ["error", "done"]})

    text = report(records, header="H", verdicts=Counter(correct=6, partial=2, wrong=2, missing=1))

    assert "| Pass 1 uncached: total (client) | 2 | 2,000 | 3,000 | 1,000 | 3,000 |" in text
    assert "| Pass 2 cached: total (client) | 1 | 11 | 11 | 11 | 11 |" in text
    assert "Pass 2 cache hits: **1/2 (50%)**" in text
    assert "q2 (pass-1 refusal `no_citations`)" in text
    assert "`big`: 2" in text
    assert "correct: 6/10 (60%)" in text and "correct or partial: 8/10 (80%)" in text
    assert "no highlight: 1/11" in text
    assert "pass 1 q3 (Try again.)" in text
    assert "| q1 | single | big | — | 400 | 1,000 | — | 2 | 1 | 11 |" in text
