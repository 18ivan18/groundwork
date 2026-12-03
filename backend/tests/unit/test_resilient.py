"""Retries, fallback, the token budget, structured output and streams, over FakeLLM providers."""

from typing import Any

import pytest
from pydantic import BaseModel

from groundwork.llm.base import (
    BudgetExceeded,
    Completion,
    LLMError,
    Message,
    RateLimitError,
    Stop,
    TextBlock,
    TextDelta,
    ToolResultBlock,
    ToolSpec,
    Usage,
    UsageEvent,
    collect,
    status_error,
)
from groundwork.llm.fake import FakeLLM, StreamTurn, tool_call
from groundwork.llm.pricing import Price
from groundwork.llm.resilient import (
    ResilientLLM,
    RetryPolicy,
    Route,
    StructuredOutputError,
    TokenBudget,
)

ASK = [Message("user", "?")]
POLICY = RetryPolicy(max_attempts=3, base_delay_seconds=1.0, max_delay_seconds=20.0)


class Sleeps:
    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def chain(*providers: FakeLLM, sleeps: Sleeps | None = None, **routes: Any) -> ResilientLLM:
    return ResilientLLM(
        "answer",
        [Route(p, f"model-{i}", name=f"m{i}", **routes) for i, p in enumerate(providers)],
        retry=POLICY,
        sleep=sleeps or Sleeps(),
        jitter=lambda: 1.0,
    )


def error(status: int, retry_after: float | None = None) -> LLMError:
    return status_error("Fake", status, retry_after)


async def test_a_429_is_retried_then_succeeds() -> None:
    sleeps = Sleeps()
    primary = FakeLLM([error(429), "Done [1]."])

    reply = await chain(primary, sleeps=sleeps).complete("s", ASK, max_tokens=10)

    assert reply.text == "Done [1]."
    assert reply.model == "model-0"
    assert len(primary.calls) == 2
    assert sleeps.waits == [1.0]


async def test_backoff_doubles_with_jitter_under_a_ceiling() -> None:
    sleeps = Sleeps()
    llm = ResilientLLM(
        "answer",
        [Route(FakeLLM([error(500), error(500), error(500), "ok"]), "m")],
        retry=RetryPolicy(max_attempts=4, base_delay_seconds=1.0, max_delay_seconds=3.0),
        sleep=sleeps,
        jitter=lambda: 0.5,
    )

    await llm.complete("s", ASK, max_tokens=10)

    # Full jitter: half of 1, 2, then 4 capped at 3.
    assert sleeps.waits == [0.5, 1.0, 1.5]


async def test_retry_after_is_honoured() -> None:
    sleeps = Sleeps()

    await chain(FakeLLM([error(429, retry_after=7), "ok"]), sleeps=sleeps).complete(
        "s", ASK, max_tokens=10
    )

    assert sleeps.waits == [7]


async def test_a_retry_after_longer_than_the_longest_wait_hands_on_at_once() -> None:
    sleeps = Sleeps()
    primary, fallback = FakeLLM([error(429, retry_after=3600)]), FakeLLM(["ok"])

    reply = await chain(primary, fallback, sleeps=sleeps).complete("s", ASK, max_tokens=10)

    assert reply.model == "model-1"
    assert sleeps.waits == []
    assert len(primary.calls) == 1


async def test_three_500s_fall_back_to_the_next_model() -> None:
    primary = FakeLLM([error(500), error(503), error(500)])
    fallback = FakeLLM(["From the fallback [1]."])

    reply = await chain(primary, fallback).complete("s", ASK, max_tokens=10)

    assert reply.text == "From the fallback [1]."
    assert reply.model == "model-1"
    assert len(primary.calls) == 3
    assert len(fallback.calls) == 1


async def test_timeouts_count_as_transient() -> None:
    timeout = LLMError("Fake did not respond in time.", transient=True)

    reply = await chain(FakeLLM([timeout, "ok"])).complete("s", ASK, max_tokens=10)

    assert reply.text == "ok"


@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_other_4xx_are_never_retried_nor_handed_on(status: int) -> None:
    primary, fallback = FakeLLM([error(status)]), FakeLLM(["never"])

    with pytest.raises(LLMError) as caught:
        await chain(primary, fallback).complete("s", ASK, max_tokens=10)

    assert caught.value.status == status
    assert len(primary.calls) == 1
    assert fallback.calls == []


async def test_a_refusal_or_truncation_is_not_handed_on() -> None:
    primary, fallback = FakeLLM([LLMError("Fake declined to answer.")]), FakeLLM(["never"])

    with pytest.raises(LLMError, match="declined"):
        await chain(primary, fallback).complete("s", ASK, max_tokens=10)
    assert fallback.calls == []


async def test_when_every_model_fails_the_last_error_is_raised() -> None:
    primary = FakeLLM([error(429)] * 3)
    fallback = FakeLLM([error(429)] * 3)

    with pytest.raises(RateLimitError):
        await chain(primary, fallback).complete("s", ASK, max_tokens=10)
    assert len(fallback.calls) == 3


async def test_only_first_measures_one_model() -> None:
    primary, fallback = FakeLLM([error(500)] * 3), FakeLLM(["never"])

    with pytest.raises(LLMError):
        await chain(primary, fallback).only_first().complete("s", ASK, max_tokens=10)
    assert fallback.calls == []


# Budget


async def test_a_request_over_its_token_budget_stops() -> None:
    expensive = Completion((TextBlock("long"),), usage=Usage(900, 200))
    llm = chain(FakeLLM([expensive, "never"]))
    budget = TokenBudget(1000)

    await llm.complete("s", ASK, max_tokens=10, budget=budget)
    assert budget.spent == 1100
    with pytest.raises(BudgetExceeded):
        await llm.complete("s", ASK, max_tokens=10, budget=budget)


async def test_budget_exceeded_is_not_handed_on() -> None:
    budget = TokenBudget(10)
    budget.spent = 10
    primary, fallback = FakeLLM(["never"]), FakeLLM(["never"])

    with pytest.raises(BudgetExceeded):
        await chain(primary, fallback).complete("s", ASK, max_tokens=10, budget=budget)
    assert primary.calls == [] and fallback.calls == []


# Cost


async def test_the_cost_is_filled_in_from_the_models_price() -> None:
    reply = Completion((TextBlock("ok"),), usage=Usage(2_000, 500))
    llm = chain(FakeLLM([reply]), price=Price(input=0.33, output=0.71))

    completion = await llm.complete("s", ASK, max_tokens=10)

    assert completion.usage.cost_usd == pytest.approx((2_000 * 0.33 + 500 * 0.71) / 1e6)


def test_cost_arithmetic_with_cache() -> None:
    price = Price(input=2.0, output=10.0, cache_read=0.1)
    usage = Usage(1_000_000, 100_000, cache_read_tokens=1_000_000, cache_write_tokens=1_000_000)

    # Cache writes have no price of their own here, so they count as input.
    assert price.cost(usage) == pytest.approx(2.0 + 1.0 + 0.1 + 2.0)


def test_cost_is_unknown_when_tokens_are_unreported() -> None:
    assert Price(1, 1).cost(Usage(None, 5)) is None


# Tools through FakeLLM


async def test_tool_call_round_trip_with_fake_llm() -> None:
    weather = ToolSpec("weather", "The weather.", {"type": "object", "properties": {}})
    fake = FakeLLM([tool_call("weather", city="Oslo"), "Sunny in Oslo."])
    llm = chain(fake)

    first = await llm.complete("s", ASK, max_tokens=10, tools=[weather])
    assert first.stop_reason == "tool_use"
    (call,) = first.tool_calls
    assert call.input == {"city": "Oslo"}

    history = [
        *ASK,
        Message("assistant", first.content),
        Message("user", (ToolResultBlock(call.id, "Sunny"),)),
    ]
    second = await llm.complete("s", history, max_tokens=10, tools=[weather])

    assert second.text == "Sunny in Oslo."
    assert fake.calls[1].messages[-1].blocks == (ToolResultBlock("call-1", "Sunny"),)
    assert fake.calls[0].tools == (weather,)


# Structured output


class Rewrite(BaseModel):
    question: str
    standalone: bool


async def test_structured_output_validates() -> None:
    result = await chain(FakeLLM(['{"question": "Q?", "standalone": true}'])).structured(
        "s", ASK, Rewrite, max_tokens=10
    )

    assert result.value == Rewrite(question="Q?", standalone=True)


async def test_structured_output_is_retried_once_with_the_error() -> None:
    fake = FakeLLM(['{"question": "Q?"}', '{"question": "Q?", "standalone": false}'])

    result = await chain(fake).structured("s", ASK, Rewrite, max_tokens=10)

    assert result.value.standalone is False
    retry = fake.calls[1].messages
    assert retry[-2] == Message("assistant", '{"question": "Q?"}')
    assert isinstance(retry[-1].content, str)
    assert "standalone" in retry[-1].content and "Field required" in retry[-1].content
    # The schema sent is the strict form.
    assert fake.calls[0].schema is not None
    assert fake.calls[0].schema["additionalProperties"] is False


async def test_structured_output_raises_after_a_second_bad_reply() -> None:
    fake = FakeLLM(["not json", '{"question": 3}'])

    with pytest.raises(StructuredOutputError, match="Rewrite"):
        await chain(fake).structured("s", ASK, Rewrite, max_tokens=10)
    assert len(fake.calls) == 2


# Streams


async def test_a_stream_is_retried_before_its_first_event() -> None:
    fake = FakeLLM([StreamTurn((), error(503)), "Hello [1]."])

    completion = await collect(chain(fake).stream("s", ASK, max_tokens=10))

    assert completion.text == "Hello [1]."
    assert len(fake.calls) == 2


async def test_a_stream_that_fails_after_its_first_event_is_not_retried() -> None:
    fake = FakeLLM([StreamTurn((TextDelta("Hel"),), error(503)), "never"])

    seen = []
    with pytest.raises(LLMError, match="having problems"):
        async for event in chain(fake).stream("s", ASK, max_tokens=10):
            seen.append(event)
    assert seen == [TextDelta("Hel")]
    assert len(fake.calls) == 1


async def test_a_stream_falls_back_and_prices_its_usage() -> None:
    primary = FakeLLM([StreamTurn((), error(500))] * 3)
    fallback = FakeLLM([Completion((TextBlock("Hi"),), usage=Usage(1_000_000, 0))])
    llm = chain(primary, fallback, price=Price(input=1.0, output=1.0))

    events = [e async for e in llm.stream("s", ASK, max_tokens=10)]

    assert events[-1] == Stop("end_turn", "model-1")
    (usage,) = [e for e in events if isinstance(e, UsageEvent)]
    assert usage.usage.cost_usd == pytest.approx(1.0)
