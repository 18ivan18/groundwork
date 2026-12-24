"""The agent loop: call the model, run the tools it asks for, show it the results, repeat.

A run ends with an answer, or without one when it reaches its step limit, its token budget or its
timeout. The loop yields what happens as it happens; the API streams each as an event.
"""

import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from groundwork.agent.evidence import CheckedReply, check_reply
from groundwork.agent.memory import Transcript
from groundwork.agent.tools import Toolbox, ToolResult
from groundwork.llm.base import (
    BudgetExceeded,
    LLMError,
    RateLimitError,
    Stop,
    TextDelta,
    ToolCall,
    ToolCallRejected,
    ToolUseBlock,
    Usage,
    UsageEvent,
)
from groundwork.llm.resilient import ResilientLLM, TokenBudget
from groundwork.observability.tracing import set_attributes, span
from groundwork.prompts.loader import Prompt
from groundwork.qa.rewrite import Turn
from groundwork.qa.service import Answer, Token


@dataclass(frozen=True)
class AgentLimits:
    max_steps: int = 8
    token_budget: int = 40_000
    timeout_seconds: float = 180.0
    # What one model call is shown (agent/memory.py), and may write.
    context_tokens: int = 6_000
    max_tokens: int = 2_048


@dataclass(frozen=True)
class StepStarted:
    """A model call begins. Text streamed in the step before was not the answer."""

    step: int


@dataclass(frozen=True)
class ToolCalled:
    step: int
    call: ToolUseBlock


@dataclass(frozen=True)
class ToolReturned:
    step: int
    result: ToolResult


@dataclass(frozen=True)
class AgentFinished:
    """`steps` is the trace kept with the answer: every step's calls and their outcomes."""

    answer: Answer
    steps: list[dict[str, Any]]


AgentEvent = StepStarted | ToolCalled | ToolReturned | Token | AgentFinished


@dataclass
class _Run:
    """The run's running totals."""

    started: float
    llm_ms: int = 0
    tool_ms: int = 0
    first_token_ms: int | None = None
    usage: list[Usage] = field(default_factory=list)
    model: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)


def step_record(step: int, results: Sequence[ToolResult]) -> dict[str, Any]:
    return {
        "step": step,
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


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _sum(values: Sequence[Any]) -> Any:
    """None when no call reported the number."""
    known = [value for value in values if value is not None]
    return sum(known) if known else None


class Agent:
    def __init__(self, llm: ResilientLLM, prompt: Prompt, limits: AgentLimits) -> None:
        self._llm = llm
        self._prompt = prompt
        self.limits = limits

    async def run(
        self,
        question: str,
        tools: Toolbox,
        history: Sequence[Turn] = (),
        *,
        started: float | None = None,
    ) -> AsyncGenerator[AgentEvent]:
        """The run's events, AgentFinished last. Raises LLMError if a provider fails."""
        run = _Run(time.perf_counter() if started is None else started)
        budget = TokenBudget(self.limits.token_budget)
        deadline = time.perf_counter() + self.limits.timeout_seconds
        transcript = Transcript(
            question, history, tools.state, max_tokens=self.limits.context_tokens
        )
        reply = CheckedReply("", (), "step_limit")
        with span("agent.run", prompt_version=self._prompt.label) as current:
            try:
                for step in range(1, self.limits.max_steps + 1):
                    yield StepStarted(step)
                    text: list[str] = []
                    calls: list[ToolUseBlock] = []
                    try:
                        asked = self._ask_patiently(transcript, tools, step, budget, deadline, run)
                        async for event in asked:
                            if isinstance(event, Token):
                                text.append(event.text)
                                yield event
                            else:
                                calls.append(event)
                    except ToolCallRejected:
                        # No call to answer, so the model is told in words. It costs a step.
                        transcript.call_rejected()
                        continue
                    if not calls:
                        reply = check_reply(
                            "".join(text),
                            tools.state.evidence,
                            uncited_allowed=tools.state.uncited_allowed,
                        )
                        break
                    if step == self.limits.max_steps:
                        break
                    for call in calls:
                        yield ToolCalled(step, call)
                    began = time.perf_counter()
                    async with asyncio.timeout(deadline - began):
                        results = await tools.run(calls)
                    run.tool_ms += _ms(began)
                    run.steps.append(step_record(step, results))
                    for result in results:
                        yield ToolReturned(step, result)
                    transcript.add("".join(text), results)
            except BudgetExceeded:
                reply = CheckedReply("", (), "token_budget")
            except TimeoutError:
                reply = CheckedReply("", (), "timeout")
            answer = self._answer(reply, tools, run)
            set_attributes(
                current,
                steps=len(run.steps),
                refusal=answer.refusal,
                cited=len(answer.sources),
                input_tokens=answer.input_tokens,
                output_tokens=answer.output_tokens,
                cost_usd=answer.cost_usd,
            )
        yield AgentFinished(answer, run.steps)

    async def _ask_patiently(
        self,
        transcript: Transcript,
        tools: Toolbox,
        step: int,
        budget: TokenBudget,
        deadline: float,
        run: _Run,
    ) -> AsyncGenerator[Token | ToolUseBlock]:
        """`_ask`, waiting out a rate limit that ends before the deadline. The client gives up on
        a long wait, which is right for one search, but here it would throw away every step so
        far."""
        while True:
            started = False
            try:
                async for event in self._ask(transcript, tools, step, budget, deadline, run):
                    started = True
                    yield event
                return
            except RateLimitError as error:
                wait = error.retry_after
                if started or wait is None or time.perf_counter() + wait >= deadline:
                    raise
            await asyncio.sleep(wait)

    async def _ask(
        self,
        transcript: Transcript,
        tools: Toolbox,
        step: int,
        budget: TokenBudget,
        deadline: float,
        run: _Run,
    ) -> AsyncGenerator[Token | ToolUseBlock]:
        """One model call: its text as it comes, then the tools it asks for."""
        began = time.perf_counter()
        stop: Stop | None = None
        with span("agent.step", step=step):
            events = self._llm.stream(
                self._prompt.text,
                transcript.messages(last_step=step == self.limits.max_steps),
                max_tokens=self.limits.max_tokens,
                tools=tools.specs,
                budget=budget,
            )
            async for event in _until(events, deadline):
                match event:
                    case TextDelta(delta):
                        if run.first_token_ms is None:
                            run.first_token_ms = _ms(run.started)
                        yield Token(delta)
                    case ToolCall(call):
                        yield call
                    case UsageEvent(usage):
                        run.usage.append(usage)
                    case Stop():
                        stop = event
        if stop is None:
            raise LLMError("The LLM provider ended the stream without finishing.")
        run.model = stop.model
        run.llm_ms += _ms(began)

    def _answer(self, reply: CheckedReply, tools: Toolbox, run: _Run) -> Answer:
        return Answer(
            text=reply.text,
            sources=reply.sources,
            retrieved=tools.state.evidence.passages,
            retrieval_ms=run.tool_ms,
            generation_ms=run.llm_ms,
            refusal=reply.refusal,
            input_tokens=_sum([u.input_tokens for u in run.usage]),
            output_tokens=_sum([u.output_tokens for u in run.usage]),
            cost_usd=_sum([u.cost_usd for u in run.usage]),
            model=run.model,
            prompt_version=self._prompt.label,
            first_token_ms=run.first_token_ms,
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
