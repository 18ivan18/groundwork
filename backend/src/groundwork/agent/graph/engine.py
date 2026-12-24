"""The agent as a LangGraph graph, with one worker or with a supervisor over two.

    START -> [supervisor ->] model <-> tools -> approval -> model ... -> finish

It makes the same model calls and runs the same tools as the hand-written loop (agent/loop.py) and
yields the same events. What the graph adds is the pause: `approval` interrupts the run before
anything is created, the run is saved, and any API worker can resume it later.

A run is saved only when it pauses (`durability="exit"`) and its saved state is deleted when it
ends, however it ends.
"""

import asyncio
import re
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict

from groundwork.agent.evidence import CheckedReply, check_reply
from groundwork.agent.graph.checkpoints import Checkpointer
from groundwork.agent.graph.state import (
    JSON,
    Finding,
    GraphState,
    load_call,
    load_filters,
    load_result,
    load_totals,
    load_transcript,
    load_working,
    save_call,
    save_filters,
    save_result,
    save_totals,
    save_transcript,
    save_working,
)
from groundwork.agent.loop import (
    AgentEvent,
    AgentFinished,
    AgentLimits,
    AgentPaused,
    StepStarted,
    ToolCalled,
    ToolReturned,
    run_attributes,
)
from groundwork.agent.memory import Transcript, estimate_tokens, opening_message
from groundwork.agent.model_call import (
    RunTotals,
    build_answer,
    call_model,
    ms_since,
    step_record,
)
from groundwork.agent.tools import RunState, Toolbox, ToolResult, result_content
from groundwork.domain.models import SearchFilters
from groundwork.llm.base import (
    BudgetExceeded,
    Message,
    RateLimitError,
    ToolCallRejected,
    ToolUseBlock,
)
from groundwork.llm.resilient import (
    ResilientLLM,
    Structured,
    StructuredOutputError,
    TokenBudget,
)
from groundwork.observability.tracing import set_attributes, span
from groundwork.prompts.loader import Prompt
from groundwork.qa.prompt import INSUFFICIENT_EVIDENCE
from groundwork.qa.rewrite import Turn
from groundwork.qa.service import Refusal, Token

# Reasoning models count their reasoning in it.
SUPERVISOR_MAX_TOKENS = 1_024
# The writer needs one step to answer, and one more to draft a ticket first.
WRITER_STEPS = 2
# The passages behind the findings may take this share of the writer's context.
PASSAGES_SHARE = 0.7

ONE_REQUEST = "Not done: only one ticket or memory can wait for approval at a time. Ask again."

_NUMBER = re.compile(r"\[(\d+)\]")


class LostRun(LookupError):
    """There is no saved run to resume."""


@dataclass(frozen=True)
class Worker:
    """A prompt and the tools it may call; None is all of them."""

    prompt: Prompt
    tools: frozenset[str] | None = None


@dataclass(frozen=True)
class Supervisor:
    llm: ResilientLLM
    prompt: Prompt


class Delegation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The reason first, so the model reasons before it decides.
    reason: str
    worker: Literal["researcher", "writer"]
    task: str


@dataclass
class _Live:
    """What a run holds while it works. The nodes save it into the state, where it is JSON."""

    tools: Toolbox
    totals: RunTotals
    budget: TokenBudget
    deadline: float
    memories: Sequence[str]
    transcript: Transcript


_Runtime = Runtime[_Live]


class GraphAgent:
    def __init__(
        self,
        llm: ResilientLLM,
        workers: Mapping[str, Worker],
        limits: AgentLimits,
        *,
        supervisor: Supervisor | None = None,
        checkpointer: Checkpointer | None = None,
    ) -> None:
        """One worker answers by itself. With a `supervisor` there are two, named "researcher"
        and "writer". Without a `checkpointer` a run can't pause."""
        self._llm = llm
        self._workers = workers
        self._supervisor = supervisor
        self._checkpointer = checkpointer
        self.limits = limits
        self._version = "+".join(worker.prompt.label for worker in workers.values())

        graph = StateGraph(GraphState, context_schema=_Live)
        # Each node says where to go next (Command). Named here and not in the nodes' types,
        # because only one of the two graphs has a supervisor.
        after_model = ("model", "tools", "finish")
        graph.add_node("tools", self._tools, destinations=("model", "approval", "finish"))
        graph.add_node("approval", self._approval, destinations=("model",))
        graph.add_node("finish", self._finish)
        if supervisor is None:
            graph.add_node("model", self._model, destinations=after_model)
            graph.add_edge(START, "model")
        else:
            graph.add_node("model", self._model, destinations=(*after_model, "supervisor"))
            graph.add_node("supervisor", self._supervise, destinations=("model", "finish"))
            graph.add_edge(START, "supervisor")
        graph.add_edge("finish", END)
        self._graph = graph.compile(checkpointer=checkpointer)

    @property
    def can_pause(self) -> bool:
        return self._checkpointer is not None

    async def run(
        self,
        question: str,
        tools: Toolbox,
        history: Sequence[Turn] = (),
        *,
        memories: Sequence[str] = (),
        started: float | None = None,
    ) -> AsyncGenerator[AgentEvent]:
        """The run's events: AgentFinished or AgentPaused last. Raises LLMError if a provider
        fails."""
        state = GraphState(
            question=question,
            history=[[turn.role, turn.content] for turn in history],
            filters=save_filters(tools.filters),
            step=0,
            worker=next(iter(self._workers)),
            task="",
            findings=[],
            transcript=[],
        )
        live = _Live(
            tools,
            RunTotals(time.perf_counter() if started is None else started),
            TokenBudget(self.limits.token_budget),
            time.perf_counter() + self.limits.timeout_seconds,
            memories,
            self._new_transcript(state, tools.state, memories),
        )
        async with aclosing(self._drive(uuid.uuid4().hex, state, live)) as events:
            async for event in events:
                yield event

    async def resume(
        self,
        thread_id: str,
        make_tools: Callable[[SearchFilters], Toolbox],
        result: Mapping[str, Any],
        *,
        memories: Sequence[str] = (),
    ) -> AsyncGenerator[AgentEvent]:
        """Continue a paused run. `result` says what approving it did: the tool call's `content`
        for the model, its `summary` for people and the `draft` as approved. The run gets its time
        limit anew and keeps the tokens it has spent. Raises LostRun when nothing is saved."""
        saved = cast(GraphState, (await self._graph.aget_state(_config(thread_id))).values)
        if not saved:
            raise LostRun(thread_id)
        now = time.perf_counter()
        tools = make_tools(load_filters(saved["filters"]))
        await tools.restore(*load_working(saved["working"]))
        budget = TokenBudget(self.limits.token_budget)
        budget.spent = saved["spent"]
        opening = self._opening(saved, tools.state, memories)
        live = _Live(
            tools,
            load_totals(saved["totals"], started=now),
            budget,
            now + self.limits.timeout_seconds,
            memories,
            load_transcript(saved["transcript"], opening, tools.state, self.limits.context_tokens),
        )
        command: Command[Any] = Command(resume=dict(result))
        async with aclosing(self._drive(thread_id, command, live)) as events:
            async for event in events:
                yield event

    async def forget(self, thread_id: str) -> None:
        """Delete what is saved of a run. One that is not there is not an error."""
        if self._checkpointer is not None:
            await self._checkpointer.adelete_thread(thread_id)

    async def _drive(
        self, thread_id: str, start: GraphState | Command[Any], live: _Live
    ) -> AsyncGenerator[AgentEvent]:
        """Run the graph until it ends or pauses."""
        paused: JSON | None = None
        # Every step takes at most four nodes, and the supervisor's last decision and `finish`
        # come on top. The step limit ends a run long before this.
        config = _config(thread_id)
        config["recursion_limit"] = 4 * self.limits.max_steps + 10
        name = "supervisor" if self._supervisor else "graph"
        try:
            with span("agent.run", engine=name, prompt_version=self._version) as current:
                parts = self._graph.astream(
                    start,
                    config,
                    context=live,
                    stream_mode=["custom", "updates"],
                    durability="exit" if self.can_pause else None,
                )
                async with aclosing(cast(AsyncGenerator[Any], parts)) as each:
                    async for mode, part in each:
                        if mode == "custom":
                            if isinstance(part, AgentFinished):
                                attributes = run_attributes(part.answer, live.totals)
                                set_attributes(current, **attributes)
                            yield part
                        elif "__interrupt__" in part:
                            [waiting] = part["__interrupt__"]
                            paused = waiting.value
                set_attributes(current, paused=paused is not None)
            # Only now: the state is saved as the graph's stream ends.
            if paused is not None:
                evidence = live.tools.state.evidence
                results = [load_result(saved, evidence) for saved in paused["results"]]
                [request] = [r.request for r in results if r.request is not None]
                done = [r for r in results if r.request is None]
                worker = paused["worker"] if self._supervisor else None
                steps = [*live.totals.steps, step_record(paused["step"], done, worker)]
                answer = build_answer(CheckedReply("", ()), evidence, live.totals, self._version)
                yield AgentPaused(thread_id, request, answer, steps)
        finally:
            if paused is None:
                # Shielded, because this also runs when the caller has gone.
                await asyncio.shield(self.forget(thread_id))

    # What a worker is shown first

    def _new_transcript(
        self, state: GraphState, working: RunState, memories: Sequence[str]
    ) -> Transcript:
        opening = self._opening(state, working, memories)
        return Transcript(opening, working, max_tokens=self.limits.context_tokens)

    def _opening(self, state: GraphState, working: RunState, memories: Sequence[str]) -> str:
        limit = self.limits.context_tokens
        question = opening_message(
            state["question"],
            [Turn(cast(Any, role), content) for role, content in state["history"]],
            memories,
            max_tokens=limit,
        )
        if self._supervisor is None:
            return question
        if state["worker"] == "researcher":
            return f"{question}\n\nYour task: {state['task'] or state['question']}"
        passages, room = [], int(limit * PASSAGES_SHARE)
        for number in dict.fromkeys(n for f in state["findings"] for n in f["numbers"]):
            passage = result_content("", [number], working.evidence)
            room -= estimate_tokens(passage)
            if room < 0:
                break
            passages.append(passage)
        parts = [question, f"Your task: {state['task']}", "Findings:", *_findings(state, working)]
        if passages:
            parts += ["The passages they cite:", *passages]
        return "\n\n".join(parts)

    # The nodes

    def _saved(self, live: _Live) -> GraphState:
        return GraphState(
            transcript=save_transcript(live.transcript),
            working=save_working(live.tools.state),
            totals=save_totals(live.totals),
            spent=live.budget.spent,
        )

    async def _supervise(self, state: GraphState, runtime: _Runtime) -> Command[Any]:
        """Choose who works next, and on what. With few steps left the writer writes."""
        assert self._supervisor is not None
        live = runtime.context
        worker, task = "writer", "Answer the question from the findings."
        if self.limits.max_steps - state["step"] > WRITER_STEPS:
            try:
                async with asyncio.timeout(live.deadline - time.perf_counter()):
                    decided = await self._decide(self._report(state, live), live)
            except (BudgetExceeded, TimeoutError) as error:
                return Command(update={"stopped": _reason(error)}, goto="finish")
            except StructuredOutputError:
                # No readable decision: research the question itself once, then write.
                if not state["findings"]:
                    worker, task = "researcher", state["question"]
            else:
                live.totals.usage.append(decided.completion.usage)
                worker, task = decided.value.worker, " ".join(decided.value.task.split())
        moved = GraphState(**{**state, "worker": worker, "task": task})
        live.transcript = self._new_transcript(moved, live.tools.state, live.memories)
        update = GraphState(worker=worker, task=task, **self._saved(live))
        return Command(update=update, goto="model")

    async def _decide(self, report: str, live: _Live) -> Structured[Delegation]:
        """Waits out a rate limit that ends in time, as call_model does."""
        assert self._supervisor is not None
        while True:
            try:
                return await self._supervisor.llm.structured(
                    self._supervisor.prompt.text,
                    [Message("user", report)],
                    Delegation,
                    max_tokens=SUPERVISOR_MAX_TOKENS,
                    budget=live.budget,
                )
            except RateLimitError as error:
                wait = error.retry_after
                if wait is None or time.perf_counter() + wait >= live.deadline:
                    raise
            await asyncio.sleep(wait)

    def _report(self, state: GraphState, live: _Live) -> str:
        limit = self.limits.context_tokens
        history = [Turn(cast(Any, role), content) for role, content in state["history"]]
        question = opening_message(state["question"], history, live.memories, max_tokens=limit)
        found = _findings(state, live.tools.state) or ["Nothing yet."]
        return "\n\n".join([question, "Findings so far:", *found])

    async def _model(self, state: GraphState, runtime: _Runtime) -> Command[Any]:
        live, emit = runtime.context, runtime.stream_writer
        worker = self._workers[state["worker"]]
        step = state["step"] + 1
        last = step == self.limits.max_steps
        emit(StepStarted(step, state["worker"] if self._supervisor else None))
        text: list[str] = []
        calls: list[ToolUseBlock] = []
        update = GraphState(step=step)
        try:
            async for event in call_model(
                self._llm,
                worker.prompt.text,
                live.transcript.messages(last_step=last),
                live.tools.specs(worker.tools),
                step=step,
                max_tokens=self.limits.max_tokens,
                budget=live.budget,
                deadline=live.deadline,
                totals=live.totals,
            ):
                if isinstance(event, Token):
                    text.append(event.text)
                    emit(event)
                else:
                    calls.append(event)
        except ToolCallRejected:
            if last:
                return Command(update={**update, "stopped": "step_limit"}, goto="finish")
            # No call to answer, so the model is told in words. It costs a step.
            live.transcript.call_rejected()
            return Command(update=update, goto="model")
        except (BudgetExceeded, TimeoutError) as error:
            return Command(update={**update, "stopped": _reason(error)}, goto="finish")
        said = "".join(text)
        if calls and last:
            return Command(update={**update, "stopped": "step_limit"}, goto="finish")
        if calls:
            for call in calls:
                emit(ToolCalled(step, call))
            update["said"] = said
            update["calls"] = [save_call(call) for call in calls]
            return Command(update=update, goto="tools")
        if self._supervisor is not None and state["worker"] == "researcher":
            if last:
                return Command(update={**update, "stopped": "step_limit"}, goto="finish")
            finding = _finding(state["task"], said, live.tools.state)
            update["findings"] = [*state["findings"], finding]
            return Command(update=update, goto="supervisor")
        return Command(update={**update, "reply": said}, goto="finish")

    async def _tools(self, state: GraphState, runtime: _Runtime) -> Command[Any]:
        live, emit = runtime.context, runtime.stream_writer
        began = time.perf_counter()
        try:
            async with asyncio.timeout(live.deadline - began):
                results = await live.tools.run(
                    [load_call(call) for call in state["calls"]],
                    self._workers[state["worker"]].tools,
                )
        except TimeoutError as error:
            return Command(update={"stopped": _reason(error)}, goto="finish")
        live.totals.tool_ms += ms_since(began)
        waiting = False
        for position, result in enumerate(results):
            if result.request is not None and waiting:
                result = results[position] = replace(
                    result, content=ONE_REQUEST, summary=ONE_REQUEST, ok=False, request=None
                )
            if result.request is None:
                emit(ToolReturned(state["step"], result))
            else:
                waiting = True
        if not waiting:
            self._end_step(state, live, results)
            return Command(update=self._saved(live), goto="model")
        update = self._saved(live)
        update["results"] = [save_result(result) for result in results]
        return Command(update=update, goto="approval")

    async def _approval(self, state: GraphState, runtime: _Runtime) -> Command[Any]:
        """Pause until a person approves. Nothing is created here: approving creates it, in the
        transaction that records the approval (agent/approvals.py), and only then does the run
        resume. A rejected run never does."""
        live = runtime.context
        # LangGraph runs a node again from its start to resume it, so nothing may come before.
        decided = interrupt(
            {"step": state["step"], "worker": state["worker"], "results": state["results"]}
        )
        results = [load_result(saved, live.tools.state.evidence) for saved in state["results"]]
        for position, result in enumerate(results):
            if result.request is not None:
                results[position] = replace(
                    result, content=decided["content"], summary=decided["summary"], request=None
                )
                runtime.stream_writer(ToolReturned(state["step"], results[position]))
        live.tools.state.drafts.append(decided["draft"])
        self._end_step(state, live, results)
        return Command(update=self._saved(live), goto="model")

    def _end_step(self, state: GraphState, live: _Live, results: Sequence[ToolResult]) -> None:
        worker = state["worker"] if self._supervisor else None
        live.totals.steps.append(step_record(state["step"], results, worker))
        live.transcript.add(state["said"], results)

    async def _finish(self, state: GraphState, runtime: _Runtime) -> GraphState:
        live = runtime.context
        working = live.tools.state
        if stopped := state.get("stopped"):
            reply = CheckedReply("", (), stopped)
        else:
            reply = check_reply(
                state["reply"], working.evidence, uncited_allowed=working.uncited_allowed
            )
        answer = build_answer(reply, working.evidence, live.totals, self._version)
        runtime.stream_writer(AgentFinished(answer, live.totals.steps))
        return GraphState()


def _config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def _reason(error: BudgetExceeded | TimeoutError) -> Refusal:
    return "token_budget" if isinstance(error, BudgetExceeded) else "timeout"


def _finding(task: str, text: str, working: RunState) -> Finding:
    if INSUFFICIENT_EVIDENCE in text or not text.strip():
        return Finding(task=task, text="Nothing found.", numbers=[])
    cited = dict.fromkeys(int(number) for number in _NUMBER.findall(text))
    known = [number for number in cited if working.evidence.get(number) is not None]
    return Finding(task=task, text=text.strip(), numbers=known)


def _findings(state: GraphState, working: RunState) -> list[str]:
    """What earlier tasks found. A finding from a passage the user can no longer read, after a
    pause, is left out with it."""
    lines = []
    for finding in state["findings"]:
        gone = any(working.evidence.get(number) is None for number in finding["numbers"])
        text = "No longer available." if gone else finding["text"]
        lines.append(f"Task: {finding['task']}\nFound: {text}")
    return lines
