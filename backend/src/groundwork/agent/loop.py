"""The agent loop: call the model, run the tools it asks for, show it the results, repeat.

A run ends with an answer, or without one when it reaches its step limit, its token budget or its
timeout. The loop yields what happens as it happens; the API streams each as an event.

This is the hand-written engine. It cannot pause, so a ticket stays a draft. The chat uses the
graph (agent/graph/), which yields the same events and can.
"""

import asyncio
import time
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from typing import Any

from groundwork.agent.evidence import CheckedReply, check_reply
from groundwork.agent.memory import Transcript, opening_message
from groundwork.agent.model_call import (
    RunTotals,
    build_answer,
    call_model,
    ms_since,
    step_record,
)
from groundwork.agent.tools import Request, Toolbox, ToolResult
from groundwork.llm.base import BudgetExceeded, ToolCallRejected, ToolUseBlock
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
    """A model call begins. Text streamed in the step before was not the answer. `worker` is who
    makes it, when a supervisor shares the work out."""

    step: int
    worker: str | None = None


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


@dataclass(frozen=True)
class AgentPaused:
    """The run waits, saved under `thread_id`, for a person to decide on `request`. `answer` has
    no text yet: it carries what the run has cost so far."""

    thread_id: str
    request: Request
    answer: Answer
    steps: list[dict[str, Any]]


AgentEvent = StepStarted | ToolCalled | ToolReturned | Token | AgentFinished | AgentPaused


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
        memories: Sequence[str] = (),
        started: float | None = None,
    ) -> AsyncGenerator[AgentEvent]:
        """The run's events, AgentFinished last. Raises LLMError if a provider fails."""
        limits = self.limits
        totals = RunTotals(time.perf_counter() if started is None else started)
        budget = TokenBudget(limits.token_budget)
        deadline = time.perf_counter() + limits.timeout_seconds
        opening = opening_message(question, history, memories, max_tokens=limits.context_tokens)
        transcript = Transcript(opening, tools.state, max_tokens=limits.context_tokens)
        reply = CheckedReply("", (), "step_limit")
        with span("agent.run", engine="loop", prompt_version=self._prompt.label) as current:
            try:
                for step in range(1, limits.max_steps + 1):
                    yield StepStarted(step)
                    text: list[str] = []
                    calls: list[ToolUseBlock] = []
                    try:
                        async for event in call_model(
                            self._llm,
                            self._prompt.text,
                            transcript.messages(last_step=step == limits.max_steps),
                            tools.specs(),
                            step=step,
                            max_tokens=limits.max_tokens,
                            budget=budget,
                            deadline=deadline,
                            totals=totals,
                        ):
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
                    if step == limits.max_steps:
                        break
                    for call in calls:
                        yield ToolCalled(step, call)
                    began = time.perf_counter()
                    async with asyncio.timeout(deadline - began):
                        results = await tools.run(calls)
                    totals.tool_ms += ms_since(began)
                    totals.steps.append(step_record(step, results))
                    for result in results:
                        yield ToolReturned(step, result)
                    transcript.add("".join(text), results)
            except BudgetExceeded:
                reply = CheckedReply("", (), "token_budget")
            except TimeoutError:
                reply = CheckedReply("", (), "timeout")
            answer = build_answer(reply, tools.state.evidence, totals, self._prompt.label)
            set_attributes(current, **run_attributes(answer, totals))
        yield AgentFinished(answer, totals.steps)


def run_attributes(answer: Answer, totals: RunTotals) -> dict[str, Any]:
    """What a run's span records: never question or document text."""
    return {
        "steps": len(totals.steps),
        "refusal": answer.refusal,
        "cited": len(answer.sources),
        "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens,
        "cost_usd": answer.cost_usd,
    }
