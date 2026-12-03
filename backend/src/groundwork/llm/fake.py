"""A scripted LLM for tests."""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from groundwork.llm.base import (
    Completion,
    LLMError,
    Message,
    Stop,
    StreamEvent,
    TextBlock,
    TextDelta,
    ToolCall,
    ToolSpec,
    ToolUseBlock,
    Usage,
    UsageEvent,
)
from groundwork.llm.resilient import ResilientLLM, RetryPolicy, Route


@dataclass(frozen=True)
class RecordedCall:
    system: str
    messages: tuple[Message, ...]
    model: str
    max_tokens: int
    tools: tuple[ToolSpec, ...] = ()
    schema: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class StreamTurn:
    """A scripted stream: these events, then `error` if set, as a stream that fails part-way."""

    events: tuple[StreamEvent, ...]
    error: LLMError | None = None


Turn = str | Completion | StreamTurn | Exception


def _as_completion(turn: str | Completion, model: str) -> Completion:
    if isinstance(turn, str):
        return Completion((TextBlock(turn),), model=model)
    return turn


def _as_events(turn: str | Completion, model: str) -> tuple[StreamEvent, ...]:
    """A completion as a stream: its text in two pieces, so callers see real deltas."""
    completion = _as_completion(turn, model)
    events: list[StreamEvent] = []
    text = completion.text
    if text:
        middle = len(text) // 2
        events += [TextDelta(piece) for piece in (text[:middle], text[middle:]) if piece]
    events += [ToolCall(call) for call in completion.tool_calls]
    events += [UsageEvent(completion.usage), Stop(completion.stop_reason, completion.model)]
    return tuple(events)


@dataclass
class FakeLLM:
    """Plays its script one turn per call, whichever method is called. An exception is raised;
    a string becomes a text reply with no token counts; a StreamTurn is only for `stream`."""

    replies: list[Turn]
    provider: str = "Fake"
    calls: list[RecordedCall] = field(default_factory=list)

    def _next(self, call: RecordedCall) -> str | Completion | StreamTurn:
        self.calls.append(call)
        if not self.replies:
            raise AssertionError("FakeLLM was called more often than scripted")
        turn = self.replies.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn

    async def complete(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        model: str = "fake",
        max_tokens: int = 100,
        tools: Sequence[ToolSpec] | None = None,
    ) -> Completion:
        turn = self._next(
            RecordedCall(system, tuple(messages), model, max_tokens, tuple(tools or ()))
        )
        if isinstance(turn, StreamTurn):
            raise AssertionError("A StreamTurn was scripted for complete()")
        return _as_completion(turn, model)

    async def stream(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        model: str = "fake",
        max_tokens: int = 100,
        tools: Sequence[ToolSpec] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        turn = self._next(
            RecordedCall(system, tuple(messages), model, max_tokens, tuple(tools or ()))
        )
        if isinstance(turn, StreamTurn):
            for event in turn.events:
                yield event
            if turn.error is not None:
                raise turn.error
            return
        for event in _as_events(turn, model):
            yield event

    async def complete_json(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        model: str = "fake",
        max_tokens: int = 100,
        schema_name: str,
        schema: Mapping[str, Any],
        native: bool,
    ) -> Completion:
        turn = self._next(RecordedCall(system, tuple(messages), model, max_tokens, schema=schema))
        if isinstance(turn, StreamTurn):
            raise AssertionError("A StreamTurn was scripted for complete_json()")
        return _as_completion(turn, model)


def tool_call(name: str, call_id: str = "call-1", **arguments: Any) -> Completion:
    """A scripted reply that calls one tool."""
    return Completion((ToolUseBlock(call_id, name, arguments),), "tool_use", Usage())


def as_task(llm: FakeLLM, task: str = "answer") -> ResilientLLM:
    """A FakeLLM as a task's LLM: one model, one attempt, so a scripted failure is raised."""
    return ResilientLLM(task, [Route(llm, "fake", name="fake")], retry=RetryPolicy(max_attempts=1))
