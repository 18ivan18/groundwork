"""Spans for an ask request, and the request ID."""

import json
from collections.abc import AsyncGenerator, Iterator
from pathlib import Path

import pytest
from api_helpers import ClientFactory, StubRetriever
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from groundwork.domain.models import UNRESTRICTED
from groundwork.llm.fake import FakeLLM, as_task
from groundwork.observability.tracing import JsonLinesExporter, span
from groundwork.prompts.loader import load_prompt
from groundwork.qa.service import Finished, QAService

QUESTION = "Who sells anvils to coyotes?"


@pytest.fixture
def spans(tmp_path: Path) -> Iterator[Path]:
    """Spans go to a JSON lines file for the test. OpenTelemetry allows one global provider per
    process, so the test adds its exporter to that provider instead of replacing it."""
    path = tmp_path / "spans.jsonl"
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    processor = SimpleSpanProcessor(JsonLinesExporter(path))
    provider.add_span_processor(processor)
    yield path
    processor.shutdown()


def read(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def descends(
    records: list[dict[str, object]], span: dict[str, object], ancestor: dict[str, object]
) -> bool:
    by_id = {r["span_id"]: r for r in records}
    parent = span["parent_id"]
    while parent is not None:
        if parent == ancestor["span_id"]:
            return True
        parent = by_id[parent]["parent_id"] if parent in by_id else None
    return False


def test_an_ask_request_writes_a_span_tree(make_client: ClientFactory, spans: Path) -> None:
    response = make_client("ACME sells anvils [1].").post("/api/ask", json={"question": QUESTION})

    assert response.status_code == 200
    request_id = response.headers["X-Request-ID"]
    records = read(spans)
    by_name = {r["name"]: r for r in records}
    ours = {"http.request", "qa.ask", "qa.retrieve", "qa.generate", "qa.citations", "llm.call"}
    assert ours <= set(by_name)

    # One trace (FastAPI adds spans of its own to it), every one of ours tagged with the request.
    assert len({r["trace_id"] for r in records}) == 1
    for record in (by_name[name] for name in ours):
        assert record["attributes"]["request_id"] == request_id  # type: ignore[index]
    assert descends(records, by_name["qa.ask"], by_name["http.request"])
    assert by_name["llm.call"]["parent_id"] == by_name["qa.generate"]["span_id"]

    llm = by_name["llm.call"]["attributes"]
    assert llm["model"] == "fake"  # type: ignore[index]
    assert llm["task"] == "answer"  # type: ignore[index]
    assert by_name["qa.ask"]["attributes"]["prompt_version"].startswith("answer-")  # type: ignore[index]


def test_spans_hold_no_question_or_answer_text(make_client: ClientFactory, spans: Path) -> None:
    make_client("ACME sells anvils [1].").post("/api/ask", json={"question": QUESTION})

    text = spans.read_text()
    assert "coyotes" not in text
    assert "ACME sells" not in text


def test_a_failed_llm_call_marks_its_span(make_client: ClientFactory, spans: Path) -> None:
    from groundwork.llm.base import status_error

    response = make_client(status_error("Fake", 401)).post("/api/ask", json={"question": QUESTION})

    assert response.status_code == 502
    (llm,) = [r for r in read(spans) if r["name"] == "llm.call"]
    assert llm["status"] == "ERROR"
    assert llm["attributes"]["status"] == 401  # type: ignore[index]


def test_a_clients_request_id_is_kept(make_client: ClientFactory) -> None:
    client = make_client()

    response = client.get("/api/config", headers={"X-Request-ID": "trace-me-123"})

    assert response.headers["X-Request-ID"] == "trace-me-123"


@pytest.mark.parametrize("given", ["x" * 65, "has space", "<script>"])
def test_an_unusable_request_id_is_replaced(make_client: ClientFactory, given: str) -> None:
    response = make_client().get("/api/config", headers={"X-Request-ID": given})

    assert len(response.headers["X-Request-ID"]) == 32


async def test_a_streamed_answer_writes_the_same_spans(
    retriever: StubRetriever, spans: Path
) -> None:
    service = QAService(
        retriever,
        as_task(FakeLLM(["ACME sells anvils [1]."])),
        load_prompt("answer"),
        top_k=6,
        min_relevance=0.5,
        max_tokens=100,
    )

    steps = [step async for step in service.stream(QUESTION, access=UNRESTRICTED)]

    assert isinstance(steps[-1], Finished)
    by_name = {r["name"]: r for r in read(spans)}
    assert {"qa.ask", "qa.retrieve", "qa.generate", "qa.citations", "llm.call"} <= set(by_name)
    ask = by_name["qa.ask"]
    for name in ("qa.retrieve", "qa.generate", "qa.citations"):
        assert by_name[name]["parent_id"] == ask["span_id"]
    assert by_name["llm.call"]["parent_id"] == by_name["qa.generate"]["span_id"]
    attributes = ask["attributes"]
    assert isinstance(attributes, dict)
    assert attributes["prompt_version"].startswith("answer-")
    assert attributes["cited"] == 1 and attributes["retrieved"] == 3
    assert attributes["model"] == "fake" and attributes["streamed"] is True
    assert "first_token_ms" in attributes


async def test_a_stream_left_early_is_abandoned_not_an_error(spans: Path) -> None:
    async def stream() -> AsyncGenerator[int]:
        with span("work"):
            yield 1
            yield 2

    steps = stream()
    await anext(steps)
    await steps.aclose()

    [record] = read(spans)
    assert record["status"] == "UNSET"
    assert record["attributes"]["abandoned"] is True  # type: ignore[index]
