"""Any provider speaking the OpenAI chat API: Groq, Ollama or OpenAI, chosen by `base_url`."""

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, NoReturn

import openai
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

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
    ToolCallRejected,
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


def _to_chat(system: str, messages: Sequence[Message]) -> list[ChatCompletionMessageParam]:
    """The OpenAI form: the system prompt is the first message, a tool call is part of the
    assistant message, and each tool result is a message of its own."""
    chat: list[ChatCompletionMessageParam] = [{"role": "system", "content": system}]
    for message in messages:
        text = "".join(b.text for b in message.blocks if isinstance(b, TextBlock))
        if message.role == "assistant":
            calls = [b for b in message.blocks if isinstance(b, ToolUseBlock)]
            assistant: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                assistant["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.input)},
                    }
                    for call in calls
                ]
            chat.append(assistant)  # type: ignore[arg-type]
            continue
        for block in message.blocks:
            if isinstance(block, ToolResultBlock):
                content = f"Error: {block.content}" if block.is_error else block.content
                chat.append({"role": "tool", "tool_call_id": block.tool_use_id, "content": content})
        if text:
            chat.append({"role": "user", "content": text})
    return chat


def _rejected_tool_call(error: Exception) -> bool:
    """Groq checks a tool call against its schema itself, and fails the request, or the stream
    half way, when they differ."""
    return isinstance(error, openai.APIError) and (
        error.code == "tool_use_failed" or "tool call validation failed" in error.message.lower()
    )


def _to_tools(tools: Sequence[ToolSpec]) -> list[ChatCompletionToolParam]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": dict(tool.input_schema),
            },
        }
        for tool in tools
    ]


def _parse_arguments(raw: str | None) -> Mapping[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _usage(usage: Any) -> Usage:
    if usage is None:
        return Usage()
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None) or 0
    # OpenAI counts cached tokens inside prompt_tokens; Usage keeps them apart.
    return Usage(
        input_tokens=usage.prompt_tokens - cached,
        output_tokens=usage.completion_tokens,
        cache_read_tokens=cached,
    )


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        temperature: float | None,
        timeout: float,
        provider: str = "The LLM provider",
    ) -> None:
        self._client = openai.AsyncOpenAI(
            base_url=base_url,
            # Ollama needs no key, but the SDK refuses to start without one.
            api_key=api_key or "not-needed",
            timeout=timeout,
            max_retries=SDK_MAX_RETRIES,
        )
        self._temperature = temperature
        self.provider = provider

    def _raise(self, error: Exception) -> NoReturn:
        if _rejected_tool_call(error):
            raise ToolCallRejected(f"{self.provider} rejected the model's tool call.") from error
        if isinstance(error, openai.APITimeoutError):
            raise timeout_error(self.provider) from error
        if isinstance(error, openai.APIConnectionError):
            raise connection_error(self.provider) from error
        if isinstance(error, openai.APIStatusError):
            retry_after = parse_retry_after(error.response.headers)
            raise status_error(self.provider, error.status_code, retry_after) from error
        raise LLMError(f"{self.provider} returned an unexpected response.") from error

    def _params(
        self, model: str, max_tokens: int, tools: Sequence[ToolSpec] | None
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"model": model, "max_tokens": max_tokens}
        if self._temperature is not None:
            params["temperature"] = self._temperature
        if tools:
            params["tools"] = _to_tools(tools)
        return params

    async def _create(self, **params: Any) -> Any:
        try:
            return await self._client.chat.completions.create(**params)
        except openai.APIError as error:
            self._raise(error)

    def _finish(self, finish_reason: str | None) -> StopReason:
        if finish_reason == "length":
            raise truncated_error(self.provider)
        if finish_reason == "content_filter":
            raise refused_error(self.provider)
        return "tool_use" if finish_reason == "tool_calls" else "end_turn"

    def _completion(self, response: Any, model: str) -> Completion:
        if not response.choices:
            raise empty_error(self.provider)
        choice = response.choices[0]
        stop_reason = self._finish(choice.finish_reason)
        blocks: list[ContentBlock] = []
        if choice.message.content:
            blocks.append(TextBlock(choice.message.content))
        for call in choice.message.tool_calls or []:
            blocks.append(
                ToolUseBlock(call.id, call.function.name, _parse_arguments(call.function.arguments))
            )
        if not blocks:
            raise empty_error(self.provider)
        return Completion(tuple(blocks), stop_reason, _usage(response.usage), model)

    async def complete(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        model: str,
        max_tokens: int,
        tools: Sequence[ToolSpec] | None = None,
    ) -> Completion:
        response = await self._create(
            messages=_to_chat(system, messages), **self._params(model, max_tokens, tools)
        )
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
        chunks = await self._create(
            messages=_to_chat(system, messages),
            stream=True,
            stream_options={"include_usage": True},
            **self._params(model, max_tokens, tools),
        )
        # Tool calls arrive in pieces keyed by index: the id and name first, then the arguments.
        calls: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage = Usage()
        wrote = False
        try:
            async for chunk in chunks:
                if chunk.usage is not None:
                    usage = _usage(chunk.usage)
                for choice in chunk.choices:
                    delta = choice.delta
                    if delta.content:
                        wrote = True
                        yield TextDelta(delta.content)
                    for piece in delta.tool_calls or []:
                        call = calls.setdefault(piece.index, {"id": "", "name": "", "args": ""})
                        if piece.id:
                            call["id"] = piece.id
                        if piece.function and piece.function.name:
                            call["name"] = piece.function.name
                        if piece.function and piece.function.arguments:
                            call["args"] += piece.function.arguments
                    if choice.finish_reason:
                        finish_reason = choice.finish_reason
        except openai.APIError as error:
            self._raise(error)
        stop_reason = self._finish(finish_reason)
        for _, call in sorted(calls.items()):
            yield ToolCall(ToolUseBlock(call["id"], call["name"], _parse_arguments(call["args"])))
        if not wrote and not calls:
            raise empty_error(self.provider)
        yield UsageEvent(usage)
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
        params = self._params(model, max_tokens, None)
        if native:
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": dict(schema), "strict": True},
            }
            response = await self._create(messages=_to_chat(system, messages), **params)
            return self._completion(response, model)
        params["tools"] = _to_tools([ToolSpec(schema_name, f"Report the {schema_name}.", schema)])
        params["tool_choice"] = {"type": "function", "function": {"name": schema_name}}
        response = await self._create(messages=_to_chat(system, messages), **params)
        completion = self._completion(response, model)
        calls = response.choices[0].message.tool_calls
        if not calls:
            raise empty_error(self.provider)
        # The raw arguments, not the parsed ones: invalid JSON must reach the validator, which
        # tells the model what was wrong.
        arguments = calls[0].function.arguments or ""
        return Completion((TextBlock(arguments),), "end_turn", completion.usage, model)
