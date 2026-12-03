"""One task's LLM: a chain of models tried in order, with our own retries, a token budget per
request, costs and a span for every call.

Retries: a transient failure (429, 5xx, timeout, lost connection) is tried again on the same model
after an exponential backoff with full jitter, or after the provider's `retry-after` when it sent
one. Once a model has used its attempts, or asks to wait longer than the longest backoff, the next
model in the chain takes over. Any other error (a rejected key, a bad request, an unknown model,
a refusal, a truncated answer) is raised at once: another provider would not fix it, and a 400
there would only hide the bug. The SDKs' own retries are off (llm/base.py), so nothing is retried
twice.

A stream is retried or handed on only before its first event: after that the caller has shown
part of an answer, which a second model would contradict.
"""

import asyncio
import logging
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import TypeVar

from opentelemetry.trace import Span
from pydantic import BaseModel, ValidationError

from groundwork.llm.base import (
    BudgetExceeded,
    Completion,
    LLMClient,
    LLMError,
    Message,
    Stop,
    StreamEvent,
    ToolSpec,
    Usage,
    UsageEvent,
)
from groundwork.llm.pricing import Price, priced
from groundwork.llm.structured import strict_schema
from groundwork.observability.tracing import set_attributes, span

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)


@dataclass(frozen=True)
class Route:
    """A model in a chain, on the client of its provider."""

    client: LLMClient
    model: str
    price: Price | None = None
    native_structured: bool = True
    # The name in conf/models.yaml, for traces and logs.
    name: str = ""


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 20.0


class TokenBudget:
    """The tokens one API request may spend across its LLM calls."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.spent = 0

    def check(self) -> None:
        if self.spent >= self.limit:
            raise BudgetExceeded(
                f"This request used its budget of {self.limit:,} LLM tokens.", status=None
            )

    def charge(self, usage: Usage) -> None:
        self.spent += usage.total_tokens


class StructuredOutputError(LLMError):
    """The model's reply did not match the schema, even after being told what was wrong."""


@dataclass(frozen=True)
class Structured[M: BaseModel]:
    value: M
    completion: Completion


def _fix_request(reply: str, error: ValidationError) -> list[Message]:
    # The error names fields and types, not values, so no document text is echoed back.
    problems = "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'reply'}: {e['msg']}" for e in error.errors()
    )
    return [
        Message("assistant", reply or "(empty)"),
        Message(
            "user",
            f"That reply did not match the required JSON schema: {problems}. "
            "Reply again with only the corrected JSON.",
        ),
    ]


class ResilientLLM:
    def __init__(
        self,
        task: str,
        chain: Sequence[Route],
        *,
        retry: RetryPolicy | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        if not chain:
            raise ValueError(f"No model is available for the {task} task.")
        self.task = task
        self.chain = tuple(chain)
        self._retry = retry or RetryPolicy()
        self._sleep = sleep
        self._jitter = jitter

    def only_first(self) -> "ResilientLLM":
        """This task's first model alone, with the same retries: for measuring one model."""
        return ResilientLLM(
            self.task, self.chain[:1], retry=self._retry, sleep=self._sleep, jitter=self._jitter
        )

    def _delay(self, attempt: int, error: LLMError) -> float | None:
        """Seconds to wait before trying the same model again, or None to hand on now."""
        if attempt + 1 >= self._retry.max_attempts:
            return None
        if error.retry_after is not None:
            # A provider asking for longer than we would ever wait is better left for the next.
            return error.retry_after if error.retry_after <= self._retry.max_delay_seconds else None
        ceiling = min(self._retry.max_delay_seconds, self._retry.base_delay_seconds * 2.0**attempt)
        return self._jitter() * ceiling

    async def _run(
        self,
        operation: str,
        call: Callable[[Route], Awaitable[Completion]],
        budget: TokenBudget | None,
    ) -> Completion:
        last: LLMError | None = None
        for position, route in enumerate(self.chain):
            for attempt in range(self._retry.max_attempts):
                if budget is not None:
                    budget.check()
                with span(
                    "llm.call",
                    task=self.task,
                    operation=operation,
                    provider=route.client.provider,
                    model=route.model,
                    route=route.name,
                    fallback=position,
                    attempt=attempt + 1,
                ) as current:
                    try:
                        completion = await call(route)
                    except LLMError as error:
                        set_attributes(current, status=error.status, transient=error.transient)
                        if not error.transient:
                            raise
                        last = error
                    else:
                        usage = priced(completion.usage, route.price)
                        _trace_usage(current, usage)
                        if budget is not None:
                            budget.charge(usage)
                        return replace(completion, usage=usage, model=route.model)
                delay = self._delay(attempt, last)
                if delay is None:
                    break
                logger.warning(
                    "%s %s failed (%s); retrying in %.1fs", self.task, route.model, last, delay
                )
                await self._sleep(delay)
            if position + 1 < len(self.chain):
                logger.warning(
                    "%s: %s gave up (%s); falling back to %s",
                    self.task,
                    route.model,
                    last,
                    self.chain[position + 1].model,
                )
        assert last is not None
        raise last

    async def complete(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        tools: Sequence[ToolSpec] | None = None,
        budget: TokenBudget | None = None,
    ) -> Completion:
        return await self._run(
            "complete",
            lambda route: route.client.complete(
                system, messages, model=route.model, max_tokens=max_tokens, tools=tools
            ),
            budget,
        )

    async def structured(
        self,
        system: str,
        messages: Sequence[Message],
        output_model: type[M],
        *,
        max_tokens: int,
        budget: TokenBudget | None = None,
    ) -> Structured[M]:
        """A validated `output_model`. A reply that does not validate is sent back once with the
        error; a second bad reply raises StructuredOutputError. Both calls go through the chain."""
        schema = strict_schema(output_model)
        name = output_model.__name__

        def ask(history: Sequence[Message]) -> Callable[[Route], Awaitable[Completion]]:
            return lambda route: route.client.complete_json(
                system,
                history,
                model=route.model,
                max_tokens=max_tokens,
                schema_name=name,
                schema=schema,
                native=route.native_structured,
            )

        history = list(messages)
        completion = await self._run("structured", ask(history), budget)
        try:
            return Structured(output_model.model_validate_json(completion.text), completion)
        except ValidationError as error:
            logger.warning("%s: structured reply failed validation; asking again", self.task)
            history += _fix_request(completion.text, error)
        retried = await self._run("structured", ask(history), budget)
        try:
            return Structured(output_model.model_validate_json(retried.text), retried)
        except ValidationError as error:
            raise StructuredOutputError(
                f"The model's reply did not match {name}, twice."
            ) from error

    async def stream(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        tools: Sequence[ToolSpec] | None = None,
        budget: TokenBudget | None = None,
    ) -> AsyncIterator[StreamEvent]:
        last: LLMError | None = None
        for position, route in enumerate(self.chain):
            for attempt in range(self._retry.max_attempts):
                if budget is not None:
                    budget.check()
                started = False
                with span(
                    "llm.call",
                    task=self.task,
                    operation="stream",
                    provider=route.client.provider,
                    model=route.model,
                    route=route.name,
                    fallback=position,
                    attempt=attempt + 1,
                ) as current:
                    try:
                        events = route.client.stream(
                            system, messages, model=route.model, max_tokens=max_tokens, tools=tools
                        )
                        async for event in events:
                            started = True
                            if isinstance(event, UsageEvent):
                                usage = priced(event.usage, route.price)
                                _trace_usage(current, usage)
                                if budget is not None:
                                    budget.charge(usage)
                                event = UsageEvent(usage)
                            elif isinstance(event, Stop):
                                event = Stop(event.stop_reason, route.model)
                            yield event
                        return
                    except LLMError as error:
                        set_attributes(current, status=error.status, transient=error.transient)
                        if started or not error.transient:
                            raise
                        last = error
                delay = self._delay(attempt, last)
                if delay is None:
                    break
                await self._sleep(delay)
        assert last is not None
        raise last


def _trace_usage(current: Span, usage: Usage) -> None:
    set_attributes(
        current,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        cost_usd=usage.cost_usd,
    )
