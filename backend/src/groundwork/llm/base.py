"""The interface every LLM provider implements: messages made of content blocks, tools, usage and
stream events. Provider adapters translate these to and from their SDK's types."""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

# Our own retry loop (llm/resilient.py) decides when to try again, so the SDKs must not retry too:
# their retries would multiply ours and hide a provider's failures from the fallback chain.
SDK_MAX_RETRIES = 0


class LLMError(Exception):
    """A provider failure.

    The message is written here and is safe to show to users. It never repeats the provider's
    own text, because a 401 body can quote part of the API key. The SDK error stays available as
    `__cause__` for logs.

    `status` is the HTTP status when there was one. `retry_after` is the provider's own
    `retry-after` in seconds, when it sent one. `transient` says whether trying again, or another
    provider, may help: rate limits, server errors, timeouts and lost connections.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retry_after: float | None = None,
        transient: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after
        self.transient = transient


class RateLimitError(LLMError):
    """The provider refused for its rate limit or quota. Callers that run batches stop on this."""


class ToolCallRejected(LLMError):
    """The model called a tool with arguments the provider refused, so the call never arrived. The
    model can be told and asked again."""


class BudgetExceeded(LLMError):
    """A request has used up its token budget. Never retried and never sent to another provider."""


# Content blocks


@dataclass(frozen=True)
class TextBlock:
    text: str


@dataclass(frozen=True)
class ToolUseBlock:
    """The model asks for a tool. `id` comes back in the ToolResultBlock that answers it."""

    id: str
    name: str
    input: Mapping[str, Any]


@dataclass(frozen=True)
class ToolResultBlock:
    tool_use_id: str
    content: str
    is_error: bool = False


ContentBlock = TextBlock | ToolUseBlock | ToolResultBlock


@dataclass(frozen=True)
class Message:
    """A turn. A plain string is shorthand for one text block."""

    role: Literal["user", "assistant"]
    content: str | tuple[ContentBlock, ...]

    @property
    def blocks(self) -> tuple[ContentBlock, ...]:
        return (TextBlock(self.content),) if isinstance(self.content, str) else self.content


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call. `input_schema` is a JSON Schema object."""

    name: str
    description: str
    input_schema: Mapping[str, Any]


@dataclass(frozen=True)
class Usage:
    """Tokens a call used, and what they cost.

    Counts are None when the provider does not report them. `cost_usd` is None when the model has
    no price configured; llm/resilient.py fills it in from conf/models.yaml.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None

    @property
    def total_tokens(self) -> int:
        """Every token billed, counting unreported ones as none."""
        return (
            (self.input_tokens or 0)
            + (self.output_tokens or 0)
            + self.cache_read_tokens
            + self.cache_write_tokens
        )


# Why the model stopped. Truncation and refusals raise LLMError instead: neither is an answer.
StopReason = Literal["end_turn", "tool_use"]


@dataclass(frozen=True)
class Completion:
    """A whole reply. `model` names the model that wrote it, which after a fallback is not the
    first one tried."""

    content: tuple[ContentBlock, ...]
    stop_reason: StopReason = "end_turn"
    usage: Usage = field(default_factory=Usage)
    model: str = ""

    @property
    def text(self) -> str:
        return "".join(block.text for block in self.content if isinstance(block, TextBlock))

    @property
    def tool_calls(self) -> tuple[ToolUseBlock, ...]:
        return tuple(block for block in self.content if isinstance(block, ToolUseBlock))


# Stream events, in the order a stream yields them: text deltas and whole tool calls as they
# arrive, then the usage, then Stop. A stream that fails raises LLMError instead of yielding Stop.


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCall:
    """A tool call, yielded once its arguments are complete."""

    call: ToolUseBlock


@dataclass(frozen=True)
class UsageEvent:
    usage: Usage


@dataclass(frozen=True)
class Stop:
    stop_reason: StopReason
    model: str = ""


StreamEvent = TextDelta | ToolCall | UsageEvent | Stop


class LLMClient(Protocol):
    """One provider. The model is chosen per call, so one client serves every model it hosts."""

    provider: str

    async def complete(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        model: str,
        max_tokens: int,
        tools: Sequence[ToolSpec] | None = None,
    ) -> Completion: ...

    def stream(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        model: str,
        max_tokens: int,
        tools: Sequence[ToolSpec] | None = None,
    ) -> AsyncIterator[StreamEvent]: ...

    async def complete_json(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        model: str,
        max_tokens: int,
        schema_name: str,
        schema: Mapping[str, Any],
        native: bool,
    ) -> Completion:
        """A reply whose text is JSON for `schema`: the provider's own structured output when
        `native`, otherwise a call of a tool whose input is the schema, returned as text."""
        ...


async def collect(events: AsyncIterator[StreamEvent]) -> Completion:
    """The Completion a stream adds up to."""
    text: list[str] = []
    calls: list[ToolUseBlock] = []
    usage = Usage()
    stop: Stop | None = None
    async for event in events:
        match event:
            case TextDelta(delta):
                text.append(delta)
            case ToolCall(call):
                calls.append(call)
            case UsageEvent(reported):
                usage = reported
            case Stop():
                stop = event
    if stop is None:
        raise LLMError("The LLM provider ended the stream without finishing.", transient=True)
    blocks: list[ContentBlock] = [TextBlock("".join(text))] if text else []
    return Completion((*blocks, *calls), stop.stop_reason, usage, stop.model)


def status_error(provider: str, status: int, retry_after: float | None = None) -> LLMError:
    if status in (401, 403):
        return LLMError(f"{provider} rejected the API key.", status=status)
    if status == 404:
        return LLMError(f"{provider} does not recognize the configured model.", status=status)
    if status == 429:
        return RateLimitError(
            f"{provider} rate limit reached. Try again shortly.",
            status=status,
            retry_after=retry_after,
            transient=True,
        )
    if status >= 500:
        return LLMError(
            f"{provider} is having problems. Try again shortly.",
            status=status,
            retry_after=retry_after,
            transient=True,
        )
    return LLMError(f"{provider} rejected the request (status {status}).", status=status)


def parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    """Seconds from a `retry-after` header. The HTTP-date form is ignored: no provider here
    sends it, and our own backoff covers its absence."""
    if not headers:
        return None
    value = headers.get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


def timeout_error(provider: str) -> LLMError:
    return LLMError(f"{provider} did not respond in time.", transient=True)


def connection_error(provider: str) -> LLMError:
    return LLMError(f"{provider} could not be reached.", transient=True)


def truncated_error(provider: str) -> LLMError:
    # A cut-off answer can lose a citation or a qualifier, so it is not returned as an answer.
    return LLMError(f"{provider} ran out of output tokens. Raise LLM_MAX_TOKENS.")


def empty_error(provider: str) -> LLMError:
    return LLMError(f"{provider} returned an empty response.")


def refused_error(provider: str) -> LLMError:
    return LLMError(f"{provider} declined to answer.")
