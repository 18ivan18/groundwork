"""Anthropic's Messages API.

Not yet run against the real API (M4 measured on Groq only): its tests replace the SDK call.
"""

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, NoReturn, cast

import anthropic
from anthropic.types import MessageParam

from groundwork.llm.base import (
    SDK_MAX_RETRIES,
    Completion,
    ContentBlock,
    LLMError,
    Message,
    Stop,
    StopReason,
    StreamEvent,
    TextBlock,
    TextDelta,
    ToolCall,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    Usage,
    UsageEvent,
    connection_error,
    empty_error,
    parse_retry_after,
    refused_error,
    status_error,
    timeout_error,
    truncated_error,
)

# Prompt caching: a breakpoint after the system prompt and after the last tool, the prefix every
# call of a task shares. A prefix below the model's minimum (512 tokens or more) is not cached,
# silently: usage then reports no cache reads.
_CACHE = {"type": "ephemeral"}


def _to_messages(messages: Sequence[Message]) -> list[MessageParam]:
    converted: list[MessageParam] = []
    for message in messages:
        blocks: list[dict[str, Any]] = []
        for block in message.blocks:
            match block:
                case TextBlock(text):
                    blocks.append({"type": "text", "text": text})
                case ToolUseBlock(id, name, input):
                    blocks.append(
                        {"type": "tool_use", "id": id, "name": name, "input": dict(input)}
                    )
                case ToolResultBlock(tool_use_id, content, is_error):
                    blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": content,
                            "is_error": is_error,
                        }
                    )
        converted.append(cast(MessageParam, {"role": message.role, "content": blocks}))
    return converted


def _to_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = [
        {"name": t.name, "description": t.description, "input_schema": dict(t.input_schema)}
        for t in tools
    ]
    if converted:
        converted[-1]["cache_control"] = _CACHE
    return converted


def _usage(usage: Any) -> Usage:
    return Usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", None) or 0,
        cache_write_tokens=getattr(usage, "cache_creation_input_tokens", None) or 0,
    )


class AnthropicClient:
    """Sends no `temperature`: API version 2026-10-21 rejects it with a 400 on every model."""

    def __init__(self, api_key: str, *, timeout: float, provider: str = "Anthropic") -> None:
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key, timeout=timeout, max_retries=SDK_MAX_RETRIES
        )
        self.provider = provider

    def _raise(self, error: Exception) -> NoReturn:
        if isinstance(error, anthropic.APITimeoutError):
            raise timeout_error(self.provider) from error
        if isinstance(error, anthropic.APIConnectionError):
            raise connection_error(self.provider) from error
        if isinstance(error, anthropic.APIStatusError):
            retry_after = parse_retry_after(error.response.headers)
            raise status_error(self.provider, error.status_code, retry_after) from error
        raise LLMError(f"{self.provider} returned an unexpected response.") from error

    def _params(
        self,
        system: str,
        messages: Sequence[Message],
        model: str,
        max_tokens: int,
        tools: Sequence[ToolSpec] | None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": model,
            "system": [{"type": "text", "text": system, "cache_control": _CACHE}],
            "messages": _to_messages(messages),
            "max_tokens": max_tokens,
        }
        if tools:
            params["tools"] = _to_tools(tools)
        return params

    def _stop(self, stop_reason: str | None) -> StopReason:
        # These arrive as HTTP 200, so no exception signals them.
        if stop_reason == "refusal":
            raise refused_error(self.provider)
        if stop_reason == "max_tokens":
            raise truncated_error(self.provider)
        return "tool_use" if stop_reason == "tool_use" else "end_turn"

    def _completion(self, response: Any, model: str) -> Completion:
        stop_reason = self._stop(response.stop_reason)
        blocks: list[ContentBlock] = []
        # Responses can also hold thinking blocks, which are not part of the answer.
        for block in response.content:
            if block.type == "text" and block.text:
                blocks.append(TextBlock(block.text))
            elif block.type == "tool_use":
                blocks.append(ToolUseBlock(block.id, block.name, dict(block.input)))
        if not blocks:
            raise empty_error(self.provider)
        return Completion(tuple(blocks), stop_reason, _usage(response.usage), model)

    async def _create(self, params: dict[str, Any]) -> Any:
        try:
            return await self._client.messages.create(**params)
        except anthropic.APIError as error:
            self._raise(error)

    async def complete(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        model: str,
        max_tokens: int,
        tools: Sequence[ToolSpec] | None = None,
    ) -> Completion:
        response = await self._create(self._params(system, messages, model, max_tokens, tools))
        return self._completion(response, model)

    async def stream(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        model: str,
        max_tokens: int,
        tools: Sequence[ToolSpec] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        params = self._params(system, messages, model, max_tokens, tools)
        try:
            async with self._client.messages.stream(**params) as stream:
                async for event in stream:
                    if event.type == "text" and event.text:
                        yield TextDelta(event.text)
                    elif event.type == "content_block_stop" and (
                        event.content_block.type == "tool_use"
                    ):
                        block = event.content_block
                        yield ToolCall(ToolUseBlock(block.id, block.name, dict(block.input)))
                final = await stream.get_final_message()
        except anthropic.APIError as error:
            self._raise(error)
        stop_reason = self._stop(final.stop_reason)
        yield UsageEvent(_usage(final.usage))
        yield Stop(stop_reason, model)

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
        params = self._params(system, messages, model, max_tokens, None)
        if native:
            params["output_config"] = {"format": {"type": "json_schema", "schema": dict(schema)}}
            return self._completion(await self._create(params), model)
        # Older models only: current ones reject a forced tool_choice with a 400.
        params["tools"] = _to_tools([ToolSpec(schema_name, f"Report the {schema_name}.", schema)])
        params["tool_choice"] = {"type": "tool", "name": schema_name}
        completion = self._completion(await self._create(params), model)
        if not completion.tool_calls:
            raise empty_error(self.provider)
        arguments = json.dumps(completion.tool_calls[0].input)
        return Completion((TextBlock(arguments),), "end_turn", completion.usage, model)
