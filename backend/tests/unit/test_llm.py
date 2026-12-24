"""The provider adapters, with the SDK call replaced: requests, replies, tools, streams, errors."""

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import httpx2
import openai
import pytest

from groundwork.llm.anthropic_client import AnthropicClient
from groundwork.llm.base import (
    SDK_MAX_RETRIES,
    Completion,
    LLMError,
    Message,
    RateLimitError,
    Stop,
    TextBlock,
    TextDelta,
    ToolCall,
    ToolCallRejected,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    Usage,
    UsageEvent,
    collect,
)
from groundwork.llm.openai_compatible import OpenAICompatibleClient

SECRET = "sk-super-secret-value"
MESSAGES = [Message("user", "Hello"), Message("assistant", "Hi"), Message("user", "?")]
WEATHER = ToolSpec(
    "weather",
    "The weather in a city.",
    {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)


def make_openai(temperature: float | None = 0.1) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        "http://llm.test/v1", SECRET, temperature=temperature, timeout=5, provider="Groq"
    )


def make_anthropic() -> AnthropicClient:
    return AnthropicClient(SECRET, timeout=5)


def fake_create(client: Any, result: Any) -> dict[str, Any]:
    """Replace the SDK call, returning what it was called with."""
    captured: dict[str, Any] = {}

    async def create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        if isinstance(result, Exception):
            raise result
        return result

    target = client._client
    if isinstance(client, AnthropicClient):
        target.messages.create = create
    else:
        target.chat.completions.create = create
    return captured


def openai_status_error(status: int, headers: dict[str, str] | None = None) -> Exception:
    request = httpx.Request("POST", "http://llm.test")
    response = httpx.Response(status, request=request, headers=headers)
    return openai.APIStatusError(f"Incorrect API key: {SECRET}", response=response, body=None)


def anthropic_status_error(status: int, headers: dict[str, str] | None = None) -> Exception:
    request = httpx2.Request("POST", "http://llm.test")
    response = httpx2.Response(status, request=request, headers=headers)
    return anthropic.APIStatusError(f"Bad key: {SECRET}", response=response, body=None)


def openai_reply(
    content: str | None,
    finish_reason: str = "stop",
    usage: SimpleNamespace | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


def openai_tool_call(call_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def anthropic_reply(*blocks: SimpleNamespace, stop_reason: str = "end_turn") -> SimpleNamespace:
    usage = SimpleNamespace(
        input_tokens=120, output_tokens=8, cache_read_input_tokens=0, cache_creation_input_tokens=0
    )
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, usage=usage)


def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


STATUS_MESSAGES = [
    (401, "rejected the API key", False),
    (403, "rejected the API key", False),
    (404, "does not recognize the configured model", False),
    (429, "rate limit", True),
    (500, "having problems", True),
    (503, "having problems", True),
    (400, "rejected the request", False),
]


# Requests


async def test_openai_puts_system_first_and_sends_temperature() -> None:
    client = make_openai()
    captured = fake_create(client, openai_reply("answer"))

    reply = await client.complete("be brief", MESSAGES, model="m", max_tokens=50)

    assert reply.text == "answer"
    assert reply.model == "m"
    assert captured["messages"][0] == {"role": "system", "content": "be brief"}
    assert [m["role"] for m in captured["messages"][1:]] == ["user", "assistant", "user"]
    assert captured["temperature"] == 0.1
    assert captured["max_tokens"] == 50
    assert captured["model"] == "m"


async def test_openai_sends_no_temperature_when_none_is_configured() -> None:
    client = make_openai(temperature=None)
    captured = fake_create(client, openai_reply("answer"))

    await client.complete("s", MESSAGES, model="m", max_tokens=50)

    assert "temperature" not in captured


async def test_anthropic_caches_the_system_prompt_and_sends_no_temperature() -> None:
    client = make_anthropic()
    captured = fake_create(client, anthropic_reply(text_block("answer")))

    reply = await client.complete("be brief", MESSAGES, model="m", max_tokens=50)

    assert reply.text == "answer"
    assert captured["system"] == [
        {"type": "text", "text": "be brief", "cache_control": {"type": "ephemeral"}}
    ]
    assert all(m["role"] != "system" for m in captured["messages"])
    assert "temperature" not in captured
    assert captured["max_tokens"] == 50


def test_sdk_retries_are_off_and_the_timeout_reaches_the_clients() -> None:
    assert SDK_MAX_RETRIES == 0
    assert make_openai()._client.max_retries == 0
    assert make_anthropic()._client.max_retries == 0
    assert make_openai()._client.timeout == 5
    assert make_anthropic()._client.timeout == 5


def test_openai_client_starts_without_a_key_for_ollama() -> None:
    client = OpenAICompatibleClient("http://ollama:11434/v1", "", temperature=0, timeout=5)

    assert client._client.api_key


# Tools


async def test_openai_tool_round_trip() -> None:
    client = make_openai()
    captured = fake_create(
        client,
        openai_reply(
            None, "tool_calls", tool_calls=[openai_tool_call("c1", "weather", '{"city": "Oslo"}')]
        ),
    )

    reply = await client.complete("s", MESSAGES, model="m", max_tokens=50, tools=[WEATHER])

    assert reply.stop_reason == "tool_use"
    assert reply.tool_calls == (ToolUseBlock("c1", "weather", {"city": "Oslo"}),)
    assert captured["tools"][0]["function"]["name"] == "weather"

    history = [
        *MESSAGES,
        Message("assistant", reply.content),
        Message("user", (ToolResultBlock("c1", "Sunny"),)),
    ]
    captured = fake_create(client, openai_reply("Sunny in Oslo."))
    await client.complete("s", history, model="m", max_tokens=50, tools=[WEATHER])

    assistant, result = captured["messages"][-2:]
    assert assistant["tool_calls"][0]["id"] == "c1"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"city": "Oslo"}
    assert result == {"role": "tool", "tool_call_id": "c1", "content": "Sunny"}


async def test_anthropic_tool_round_trip() -> None:
    client = make_anthropic()
    call = SimpleNamespace(type="tool_use", id="t1", name="weather", input={"city": "Oslo"})
    captured = fake_create(client, anthropic_reply(call, stop_reason="tool_use"))

    reply = await client.complete("s", MESSAGES, model="m", max_tokens=50, tools=[WEATHER])

    assert reply.stop_reason == "tool_use"
    assert reply.tool_calls == (ToolUseBlock("t1", "weather", {"city": "Oslo"}),)
    # The last tool closes the prefix every call of a task shares.
    assert captured["tools"][-1]["cache_control"] == {"type": "ephemeral"}

    history = [
        *MESSAGES,
        Message("assistant", reply.content),
        Message("user", (ToolResultBlock("t1", "no data", is_error=True),)),
    ]
    captured = fake_create(client, anthropic_reply(text_block("Unknown.")))
    await client.complete("s", history, model="m", max_tokens=50, tools=[WEATHER])

    assert captured["messages"][-2]["content"] == [
        {"type": "tool_use", "id": "t1", "name": "weather", "input": {"city": "Oslo"}}
    ]
    assert captured["messages"][-1]["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "no data", "is_error": True}
    ]


# Structured output


async def test_openai_native_structured_output_sends_a_strict_schema() -> None:
    client = make_openai()
    captured = fake_create(client, openai_reply('{"x": 1}'))

    reply = await client.complete_json(
        "s", MESSAGES, model="m", max_tokens=50, schema_name="Out", schema={"type": "object"},
        native=True,
    )  # fmt: skip

    assert reply.text == '{"x": 1}'
    assert captured["response_format"]["json_schema"] == {
        "name": "Out", "schema": {"type": "object"}, "strict": True,
    }  # fmt: skip


async def test_openai_structured_output_by_tool_returns_the_raw_arguments() -> None:
    client = make_openai()
    raw = '{"x": 1,'  # broken: the validator must see it as it came
    captured = fake_create(
        client, openai_reply(None, "tool_calls", tool_calls=[openai_tool_call("c", "Out", raw)])
    )

    reply = await client.complete_json(
        "s", MESSAGES, model="m", max_tokens=50, schema_name="Out", schema={"type": "object"},
        native=False,
    )  # fmt: skip

    assert reply.text == raw
    assert captured["tool_choice"] == {"type": "function", "function": {"name": "Out"}}


async def test_anthropic_native_structured_output_uses_output_config() -> None:
    client = make_anthropic()
    captured = fake_create(client, anthropic_reply(text_block('{"x": 1}')))

    reply = await client.complete_json(
        "s", MESSAGES, model="m", max_tokens=50, schema_name="Out", schema={"type": "object"},
        native=True,
    )  # fmt: skip

    assert reply.text == '{"x": 1}'
    assert captured["output_config"] == {
        "format": {"type": "json_schema", "schema": {"type": "object"}}
    }


# Streams


def openai_chunk(
    content: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
    finish_reason: str | None = None,
    usage: SimpleNamespace | None = None,
) -> SimpleNamespace:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    choices = [] if usage else [SimpleNamespace(delta=delta, finish_reason=finish_reason)]
    return SimpleNamespace(choices=choices, usage=usage)


async def chunks(*items: SimpleNamespace) -> AsyncIterator[SimpleNamespace]:
    for item in items:
        yield item


async def test_openai_stream_yields_text_tool_calls_usage_then_stop() -> None:
    client = make_openai()
    piece = SimpleNamespace(
        index=0, id="c1", function=SimpleNamespace(name="weather", arguments='{"city":')
    )
    rest = SimpleNamespace(
        index=0, id=None, function=SimpleNamespace(name=None, arguments='"Oslo"}')
    )
    usage = SimpleNamespace(prompt_tokens=30, completion_tokens=5, prompt_tokens_details=None)
    captured = fake_create(
        client,
        chunks(
            openai_chunk("Let me "),
            openai_chunk("check."),
            openai_chunk(tool_calls=[piece]),
            openai_chunk(tool_calls=[rest], finish_reason="tool_calls"),
            openai_chunk(usage=usage),
        ),
    )

    events = [e async for e in client.stream("s", MESSAGES, model="m", max_tokens=50)]

    assert events == [
        TextDelta("Let me "),
        TextDelta("check."),
        ToolCall(ToolUseBlock("c1", "weather", {"city": "Oslo"})),
        UsageEvent(Usage(30, 5)),
        Stop("tool_use", "m"),
    ]
    assert captured["stream"] is True
    assert captured["stream_options"] == {"include_usage": True}


async def test_a_stream_adds_up_to_its_completion() -> None:
    async def events() -> AsyncIterator[Any]:
        for event in (
            TextDelta("A"),
            TextDelta("B"),
            ToolCall(ToolUseBlock("c", "t", {})),
            UsageEvent(Usage(1, 2)),
            Stop("tool_use", "m"),
        ):
            yield event

    assert await collect(events()) == Completion(
        (TextBlock("AB"), ToolUseBlock("c", "t", {})), "tool_use", Usage(1, 2), "m"
    )


async def test_a_stream_cut_off_by_length_raises() -> None:
    client = make_openai()
    fake_create(client, chunks(openai_chunk("par"), openai_chunk("tial", finish_reason="length")))

    with pytest.raises(LLMError, match="LLM_MAX_TOKENS"):
        _ = [e async for e in client.stream("s", MESSAGES, model="m", max_tokens=50)]


# Responses that arrive as HTTP 200 but cannot be used


async def test_anthropic_ignores_thinking_blocks() -> None:
    client = make_anthropic()
    thinking = SimpleNamespace(type="thinking", thinking="hmm")
    fake_create(client, anthropic_reply(thinking, text_block("part 1 "), text_block("part 2")))

    reply = await client.complete("s", MESSAGES, model="m", max_tokens=50)

    assert reply.text == "part 1 part 2"


# Token usage


async def test_openai_reports_token_usage_with_cached_tokens_apart() -> None:
    client = make_openai()
    usage = SimpleNamespace(
        prompt_tokens=120,
        completion_tokens=8,
        prompt_tokens_details=SimpleNamespace(cached_tokens=100),
    )
    fake_create(client, openai_reply("answer", usage=usage))

    reply = await client.complete("s", MESSAGES, model="m", max_tokens=50)

    assert reply.usage == Usage(20, 8, cache_read_tokens=100)


async def test_openai_usage_is_none_when_the_provider_omits_it() -> None:
    client = make_openai()
    fake_create(client, openai_reply("answer"))

    reply = await client.complete("s", MESSAGES, model="m", max_tokens=50)

    assert reply.usage == Usage(None, None)


async def test_anthropic_reports_token_usage_and_cache() -> None:
    client = make_anthropic()
    reply = anthropic_reply(text_block("answer"))
    reply.usage.cache_read_input_tokens = 900
    reply.usage.cache_creation_input_tokens = 40
    fake_create(client, reply)

    completion = await client.complete("s", MESSAGES, model="m", max_tokens=50)

    assert completion.usage == Usage(120, 8, cache_read_tokens=900, cache_write_tokens=40)


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (anthropic_reply(text_block("partial"), stop_reason="max_tokens"), "LLM_MAX_TOKENS"),
        (anthropic_reply(stop_reason="refusal"), "declined"),
        (anthropic_reply(SimpleNamespace(type="thinking", thinking="hmm")), "empty"),
        (anthropic_reply(), "empty"),
    ],
)
async def test_anthropic_unusable_responses(reply: SimpleNamespace, message: str) -> None:
    client = make_anthropic()
    fake_create(client, reply)

    with pytest.raises(LLMError, match=message) as caught:
        await client.complete("s", MESSAGES, model="m", max_tokens=50)
    assert not caught.value.transient


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (openai_reply("partial", "length"), "LLM_MAX_TOKENS"),
        (openai_reply(None, "content_filter"), "declined"),
        (openai_reply(None), "empty"),
        (openai_reply(""), "empty"),
        (SimpleNamespace(choices=[]), "empty"),
    ],
)
async def test_openai_unusable_responses(reply: SimpleNamespace, message: str) -> None:
    client = make_openai()
    fake_create(client, reply)

    with pytest.raises(LLMError, match=message):
        await client.complete("s", MESSAGES, model="m", max_tokens=50)


# Error normalization


@pytest.mark.parametrize(("status", "message", "transient"), STATUS_MESSAGES)
async def test_openai_status_errors_are_normalized(
    status: int, message: str, transient: bool
) -> None:
    client = make_openai()
    fake_create(client, openai_status_error(status))

    with pytest.raises(LLMError, match=message) as caught:
        await client.complete("s", MESSAGES, model="m", max_tokens=50)

    assert SECRET not in str(caught.value)
    assert isinstance(caught.value.__cause__, openai.APIStatusError)
    assert caught.value.status == status
    assert caught.value.transient is transient


@pytest.mark.parametrize(("status", "message", "transient"), STATUS_MESSAGES)
async def test_anthropic_status_errors_are_normalized(
    status: int, message: str, transient: bool
) -> None:
    client = make_anthropic()
    fake_create(client, anthropic_status_error(status))

    with pytest.raises(LLMError, match=message) as caught:
        await client.complete("s", MESSAGES, model="m", max_tokens=50)

    assert SECRET not in str(caught.value)
    assert isinstance(caught.value.__cause__, anthropic.APIStatusError)
    assert caught.value.transient is transient


async def test_rate_limits_raise_a_distinct_error_carrying_retry_after() -> None:
    for client, error in [
        (make_openai(), openai_status_error(429, {"retry-after": "7"})),
        (make_anthropic(), anthropic_status_error(429, {"retry-after": "7"})),
    ]:
        fake_create(client, error)
        with pytest.raises(RateLimitError) as caught:
            await client.complete("s", MESSAGES, model="m", max_tokens=50)
        assert caught.value.retry_after == 7


async def test_timeouts_and_connection_errors_are_normalized_as_transient() -> None:
    openai_request = httpx.Request("POST", "http://llm.test")
    anthropic_request = httpx2.Request("POST", "http://llm.test")
    cases: list[tuple[Any, Exception, str]] = [
        (make_openai(), openai.APITimeoutError(openai_request), "did not respond"),
        (make_openai(), openai.APIConnectionError(request=openai_request), "could not be reached"),
        (make_anthropic(), anthropic.APITimeoutError(anthropic_request), "did not respond"),
        (
            make_anthropic(),
            anthropic.APIConnectionError(request=anthropic_request),
            "could not be reached",
        ),
    ]
    for client, error, message in cases:
        fake_create(client, error)
        with pytest.raises(LLMError, match=message) as caught:
            await client.complete("s", MESSAGES, model="m", max_tokens=50)
        assert caught.value.transient


async def test_a_tool_call_groq_rejects_mid_stream_is_its_own_error() -> None:
    """Groq checks the arguments itself and ends the stream with an error. The message, which
    quotes the call, stays out of ours."""

    async def broken() -> AsyncIterator[SimpleNamespace]:
        yield openai_chunk("Let me look.")
        raise openai.APIError(
            "Tool call validation failed: parameters for tool search_docs did not match schema",
            request=httpx.Request("POST", "http://test"),
            body=None,
        )

    client = make_openai()
    fake_create(client, broken())

    with pytest.raises(ToolCallRejected) as caught:
        _ = [e async for e in client.stream("s", MESSAGES, model="m", max_tokens=50)]

    assert "search_docs" not in str(caught.value)
    assert not caught.value.transient
