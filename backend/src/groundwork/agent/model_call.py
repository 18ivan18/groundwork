"""One model call of an agent run, and the run's running totals. Every engine uses these: our own
loop (agent/loop.py) and the graph (agent/graph/)."""

import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from groundwork.agent.evidence import CheckedReply, Evidence
from groundwork.agent.tools import ToolResult
from groundwork.llm.base import (
    LLMError,
    Message,
    RateLimitError,
    Stop,
    TextDelta,
    ToolCall,
    ToolSpec,
    ToolUseBlock,
    Usage,
    UsageEvent,
)
from groundwork.llm.resilient import ResilientLLM, TokenBudget
from groundwork.observability.tracing import span
from groundwork.qa.service import Answer, Token


@dataclass
class RunTotals:
    # On this process's clock (time.perf_counter).
    started: float
    llm_ms: int = 0
    tool_ms: int = 0
    first_token_ms: int | None = None
    usage: list[Usage] = field(default_factory=list)
    model: str = ""
    # The trace kept with the answer (step_record).
    steps: list[dict[str, Any]] = field(default_factory=list)


def step_record(
    step: int, results: Sequence[ToolResult], worker: str | None = None
) -> dict[str, Any]:
    return {
        "step": step,
        "worker": worker,
        "calls": [
            {
                "id": r.call.id,
                "name": r.call.name,
                "arguments": dict(r.call.input),
                "ok": r.ok,
                "summary": r.summary,
                "duration_ms": r.duration_ms,
                "draft": r.draft,
            }
            for r in results
        ],
    }


def ms_since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _sum(values: Sequence[Any]) -> Any:
    """None when no call reported the number."""
    known = [value for value in values if value is not None]
    return sum(known) if known else None


async def call_model(
    llm: ResilientLLM,
    system: str,
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    *,
    step: int,
    max_tokens: int,
    budget: TokenBudget,
    deadline: float,
    totals: RunTotals,
) -> AsyncGenerator[Token | ToolUseBlock]:
    """The reply's text as it comes, then the tools it asks for. A rate limit that ends before
    the deadline is waited out: the client gives up on a long wait, which is right for one search,
    but here it would throw away every step so far."""
    while True:
        started = False
        try:
            async for event in _call(
                llm,
                system,
                messages,
                tools,
                step=step,
                max_tokens=max_tokens,
                budget=budget,
                deadline=deadline,
                totals=totals,
            ):
                started = True
                yield event
            return
        except RateLimitError as error:
            wait = error.retry_after
            if started or wait is None or time.perf_counter() + wait >= deadline:
                raise
        await asyncio.sleep(wait)


async def _call(
    llm: ResilientLLM,
    system: str,
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    *,
    step: int,
    max_tokens: int,
    budget: TokenBudget,
    deadline: float,
    totals: RunTotals,
) -> AsyncGenerator[Token | ToolUseBlock]:
    began = time.perf_counter()
    stop: Stop | None = None
    with span("agent.step", step=step):
        events = llm.stream(system, messages, max_tokens=max_tokens, tools=tools, budget=budget)
        async for event in _until(events, deadline):
            match event:
                case TextDelta(delta):
                    if totals.first_token_ms is None:
                        totals.first_token_ms = ms_since(totals.started)
                    yield Token(delta)
                case ToolCall(call):
                    yield call
                case UsageEvent(usage):
                    totals.usage.append(usage)
                case Stop():
                    stop = event
    if stop is None:
        raise LLMError("The LLM provider ended the stream without finishing.")
    totals.model = stop.model
    totals.llm_ms += ms_since(began)


def build_answer(
    reply: CheckedReply, evidence: Evidence, totals: RunTotals, prompt_version: str
) -> Answer:
    return Answer(
        text=reply.text,
        sources=reply.sources,
        retrieved=evidence.passages,
        retrieval_ms=totals.tool_ms,
        generation_ms=totals.llm_ms,
        refusal=reply.refusal,
        input_tokens=_sum([u.input_tokens for u in totals.usage]),
        output_tokens=_sum([u.output_tokens for u in totals.usage]),
        cost_usd=_sum([u.cost_usd for u in totals.usage]),
        model=totals.model,
        prompt_version=prompt_version,
        first_token_ms=totals.first_token_ms,
    )


async def _until[T](events: AsyncIterator[T], deadline: float) -> AsyncIterator[T]:
    """The events, or TimeoutError once the deadline has passed. The timeout covers each wait and
    never a `yield`, where it would cancel whoever is reading."""
    while True:
        try:
            async with asyncio.timeout(deadline - time.perf_counter()):
                event = await anext(events)
        except StopAsyncIteration:
            return
        yield event
