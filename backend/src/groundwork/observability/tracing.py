"""Tracing over OpenTelemetry: `span(name, **attrs)` around each stage, and an exporter that
writes finished spans as JSON lines. Exporters to collectors (OTLP, Langfuse) come in M10.

Spans never carry question or answer text, which stays out of logs (see LOG_LEVEL).
"""

import json
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Literal

from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Span, Status, StatusCode
from opentelemetry.util.types import AttributeValue

TRACER_NAME = "groundwork"

# The request a span belongs to: set by the API's middleware, copied onto every span.
request_id: ContextVar[str | None] = ContextVar("request_id", default=None)

Exporter = Literal["jsonl", "console", "none"]


def span_record(span: ReadableSpan) -> dict[str, object]:
    context = span.context
    parent = span.parent
    return {
        "name": span.name,
        "trace_id": f"{context.trace_id:032x}" if context else None,
        "span_id": f"{context.span_id:016x}" if context else None,
        "parent_id": f"{parent.span_id:016x}" if parent else None,
        "start_ns": span.start_time,
        "end_ns": span.end_time,
        "duration_ms": (
            round((span.end_time - span.start_time) / 1e6, 3)
            if span.end_time is not None and span.start_time is not None
            else None
        ),
        "status": span.status.status_code.name,
        "attributes": dict(span.attributes or {}),
    }


class JsonLinesExporter(SpanExporter):
    """Appends one JSON object per finished span. API workers share the file: each span is one
    short write in append mode, which the OS does not interleave with another's."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = "".join(json.dumps(span_record(s), default=str) + "\n" for s in spans)
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as file:
                file.write(lines)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


_configured = False


def configure_tracing(exporter: Exporter, path: Path) -> None:
    """Once per process. Without it, spans are recorded nowhere (OpenTelemetry's no-op tracer)."""
    global _configured
    if _configured or exporter == "none":
        return
    provider = TracerProvider()
    span_exporter: SpanExporter = (
        JsonLinesExporter(path) if exporter == "jsonl" else ConsoleSpanExporter()
    )
    # Simple, not batched: a span is written when it ends, so a crash loses nothing. Fine at
    # this volume; M10 revisits it with the collectors.
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    trace.set_tracer_provider(provider)
    _configured = True


def _clean(attrs: dict[str, object]) -> dict[str, AttributeValue]:
    """OpenTelemetry takes only primitives and lists of them; None is left out."""
    cleaned: dict[str, AttributeValue] = {}
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, str | bool | int | float):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned


def set_attributes(span: Span, **attrs: object) -> None:
    span.set_attributes(_clean(attrs))


@contextmanager
def span(name: str, **attrs: object) -> Iterator[Span]:
    """A span for one stage. An exception marks it as an error and still propagates. A stream whose
    reader stopped early is marked abandoned, which is no error."""
    tracer = trace.get_tracer(TRACER_NAME)
    with tracer.start_as_current_span(name, record_exception=False) as current:
        set_attributes(current, request_id=request_id.get(), **attrs)
        try:
            yield current
        except GeneratorExit:
            current.set_attribute("abandoned", True)
            raise
        except BaseException as error:
            current.set_status(Status(StatusCode.ERROR, type(error).__name__))
            current.set_attribute("error.type", type(error).__name__)
            raise
