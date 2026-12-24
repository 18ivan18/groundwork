"""What only the graph does (M9): pause for approval and resume, and share the work out between a
researcher and a writer. What it has in common with the loop is in test_agent.py."""

import json
import re
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from agent_helpers import EVERYONE, ScriptedRetriever, calls, make_passage, search
from langgraph.checkpoint.memory import InMemorySaver

import groundwork
from groundwork.agent.graph import GraphAgent, LostRun, Supervisor, Worker
from groundwork.agent.loop import (
    AgentEvent,
    AgentFinished,
    AgentLimits,
    AgentPaused,
    StepStarted,
    ToolReturned,
)
from groundwork.agent.tools import Request, Toolbox
from groundwork.container import RESEARCHER_TOOLS, WRITER_TOOLS
from groundwork.domain.models import Access, Chunk, DocumentMeta, SearchFilters
from groundwork.llm.base import LLMError, ToolUseBlock
from groundwork.llm.fake import FakeLLM, as_task, tool_call
from groundwork.prompts.loader import Prompt
from groundwork.retrieval.embedder import FakeEmbedder
from groundwork.retrieval.memory_store import MemoryStore, memory_index

HR = Access.of(["everyone", "hr"])
TICKET = {"title": "Raise the limit", "body": "To 150 euros.", "priority": "normal"}
APPROVED = {"content": "Approved. Ticket #7 was created.", "summary": "Created", "draft": TICKET}


def prompt(name: str) -> Prompt:
    return Prompt(name, 1, "test", f"Be the {name}.")


def text_of(call: Any) -> str:
    return "\n".join(
        str(getattr(b, "text", "") or getattr(b, "content", ""))
        for m in call.messages
        for b in m.blocks
    )


async def collect(events: Any) -> list[AgentEvent]:
    return [event async for event in events]


def hr_document(title: str) -> DocumentMeta:
    return DocumentMeta(
        title=title,
        collection_id="northwind",
        doc_type="policy",
        doc_date=None,
        filename=f"{title}.md",
        access_groups=("hr",),
    )


async def hr_store(text: str = "Secret hotel limit: 150 euros.") -> MemoryStore:
    store = MemoryStore(memory_index(FakeEmbedder().dimension))
    chunk = Chunk("x", "x", text, (), None, 0, len(text))
    await store.add(hr_document("Limits"), "limits", [chunk], [[0.0] * 64])
    return store


class Paused:
    """A run that found one HR passage and then asked for a ticket."""

    def __init__(self, saver: InMemorySaver, store: MemoryStore, event: AgentPaused) -> None:
        self.saver, self.store, self.event = saver, store, event

    async def resume(
        self, replies: Sequence[Any], access: Access = HR, **limits: Any
    ) -> tuple[list[AgentEvent], FakeLLM]:
        """In another process: a new graph, and only the checkpointer in common."""
        llm = FakeLLM(list(replies))
        agent = graph(llm, self.saver, **limits)
        tools = partial(make_tools, self.store, access)
        return await collect(agent.resume(self.event.thread_id, tools, APPROVED)), llm


def graph(llm: FakeLLM, saver: InMemorySaver | None = None, **limits: Any) -> GraphAgent:
    workers = {"agent": Worker(prompt("agent"))}
    return GraphAgent(as_task(llm, "agent"), workers, AgentLimits(**limits), checkpointer=saver)


def make_tools(store: MemoryStore, access: Access, filters: SearchFilters | None = None) -> Toolbox:
    retriever = ScriptedRetriever({})
    return Toolbox(retriever, store, access=access, filters=filters, approvals=True)


async def paused_run() -> Paused:
    saver, store = InMemorySaver(), await hr_store()
    [(chunk, _)] = await store.all_passages()
    llm = FakeLLM(
        [
            tool_call("get_passage", chunk_id=chunk.chunk_id),
            tool_call("create_ticket", "ticket", **TICKET),
        ]
    )
    events = await collect(graph(llm, saver).run("Make a ticket", make_tools(store, HR)))
    last = events[-1]
    assert isinstance(last, AgentPaused)
    return Paused(saver, store, last)


async def test_a_run_pauses_before_a_ticket_and_another_process_resumes_it() -> None:
    paused = await paused_run()
    assert paused.event.request == Request("ticket", TICKET)

    events, llm = await paused.resume(["It is 150 euros [1]. Ticket #7 was created."])

    finished = events[-1]
    assert isinstance(finished, AgentFinished)
    assert finished.answer.text == "It is 150 euros [1]. Ticket #7 was created."
    assert [s["step"] for s in finished.steps] == [1, 2]
    # The model reads the passage found before the pause, and what became of its call.
    [call] = llm.calls
    assert "Secret hotel limit" in text_of(call) and APPROVED["content"] in text_of(call)
    returned = [e.result for e in events if isinstance(e, ToolReturned)]
    assert [(r.summary, r.ok) for r in returned] == [("Created", True)]
    assert paused.saver.storage == {}


async def test_what_is_saved_of_a_run_holds_no_document_text() -> None:
    paused = await paused_run()

    saved = repr((dict(paused.saver.storage), dict(paused.saver.blobs), dict(paused.saver.writes)))

    assert "text_sha256" in saved
    assert "Secret hotel limit" not in saved


async def test_access_lost_during_the_pause_is_lost_to_the_run() -> None:
    paused = await paused_run()

    events, llm = await paused.resume(["It is 150 euros [1]. Ticket #7 was created."], EVERYONE)

    assert "Secret hotel limit" not in text_of(llm.calls[0])
    assert "no longer available" in text_of(llm.calls[0])
    finished = events[-1]
    assert isinstance(finished, AgentFinished)
    assert finished.answer.sources == () and finished.answer.retrieved == ()
    assert "[1]" not in finished.answer.text


async def test_a_passage_whose_id_now_names_other_text_is_not_cited() -> None:
    """Another index can become active during the pause, and chunk ids start from 0 in each."""
    paused = await paused_run()
    [(chunk, _)] = await paused.store.all_passages()
    other = await hr_store("Other text.")
    [(renamed, _)] = await other.all_passages()
    assert renamed.chunk_id == chunk.chunk_id
    paused.store = other

    events, llm = await paused.resume(["Done [1]."])

    assert "Other text." not in text_of(llm.calls[0])
    assert events[-1].answer.sources == ()  # type: ignore[union-attr]


async def test_the_step_and_token_limits_count_from_before_the_pause() -> None:
    paused = await paused_run()

    events, llm = await paused.resume([search("more")], max_steps=3)

    assert events[-1].answer.refusal == "step_limit"  # type: ignore[union-attr]
    assert len(llm.calls) == 1


async def test_a_resumed_run_that_fails_leaves_nothing_saved() -> None:
    paused = await paused_run()

    with pytest.raises(LLMError):
        await paused.resume([LLMError("Down.")])

    assert paused.saver.storage == {}
    with pytest.raises(LostRun):
        await paused.resume(["Again."])


async def test_only_one_request_waits_at_a_time_and_other_calls_still_run() -> None:
    saver = InMemorySaver()
    tools = Toolbox(
        ScriptedRetriever({"hotels": [make_passage("1:0")]}),
        await hr_store(),
        access=EVERYONE,
        approvals=True,
    )
    llm = FakeLLM(
        [
            calls(
                ToolUseBlock("a", "create_ticket", TICKET),
                ToolUseBlock("b", "search_docs", {"query": "hotels"}),
                ToolUseBlock("c", "remember", {"content": "Euros, please."}),
            )
        ]
    )

    events = await collect(graph(llm, saver).run("Do it all", tools))

    returned = {e.result.call.id: e.result.ok for e in events if isinstance(e, ToolReturned)}
    assert returned == {"b": True, "c": False}
    last = events[-1]
    assert isinstance(last, AgentPaused) and last.request.kind == "ticket"
    assert [c["id"] for c in last.steps[-1]["calls"]] == ["b", "c"]


async def test_bad_ticket_arguments_go_back_to_the_model_without_a_pause() -> None:
    llm = FakeLLM([tool_call("create_ticket", title="x", body="y"), "I could not."])
    saver = InMemorySaver()

    events = await collect(graph(llm, saver).run("q", make_tools(await hr_store(), HR)))

    [returned] = [e for e in events if isinstance(e, ToolReturned)]
    assert not returned.result.ok and "title" in returned.result.content
    assert isinstance(events[-1], AgentFinished)
    assert saver.storage == {}


async def test_a_reader_that_leaves_ends_the_run_and_leaves_nothing_saved() -> None:
    saver = InMemorySaver()
    llm = FakeLLM([search("hotels"), "Never."])
    run = graph(llm, saver).run("q", make_tools(await hr_store(), HR))

    await anext(run)
    await run.aclose()

    assert saver.storage == {}
    assert len(llm.calls) <= 1


# The supervisor


def delegate(worker: str, task: str) -> str:
    return json.dumps({"reason": "Because.", "worker": worker, "task": task})


def team(
    decisions: Sequence[Any], replies: Sequence[Any], saver: InMemorySaver | None = None, **kw: Any
) -> tuple[GraphAgent, FakeLLM, FakeLLM]:
    lead, workers = FakeLLM(list(decisions)), FakeLLM(list(replies))
    agent = GraphAgent(
        as_task(workers, "agent"),
        {
            "researcher": Worker(prompt("researcher"), RESEARCHER_TOOLS),
            "writer": Worker(prompt("writer"), WRITER_TOOLS),
        },
        AgentLimits(**kw),
        supervisor=Supervisor(as_task(lead, "agent"), prompt("supervisor")),
        checkpointer=saver,
    )
    return agent, lead, workers


async def test_the_supervisor_sends_research_first_and_the_writer_gets_findings_only() -> None:
    agent, lead, workers = team(
        [delegate("researcher", "Find both limits"), delegate("writer", "Compare them")],
        [
            search("new limit"),
            search("old limit", "c2"),
            "New 150 [1], old 120 [3].",
            "It rose from 120 [3] to 150 [1].",
        ],
    )
    found = {
        "new limit": [make_passage("1:0", "New: 150."), make_passage("3:0", "Unrelated.")],
        "old limit": [make_passage("2:0", "Old: 120.")],
    }
    tools = Toolbox(ScriptedRetriever(found), await hr_store(), access=EVERYONE)

    events = await collect(agent.run("How did it change?", tools))

    started = [(e.step, e.worker) for e in events if isinstance(e, StepStarted)]
    assert started == [(1, "researcher"), (2, "researcher"), (3, "researcher"), (4, "writer")]
    assert [call.system for call in lead.calls] == ["Be the supervisor."] * 2
    assert "Nothing yet." in text_of(lead.calls[0])
    assert "New 150 [1], old 120 [3]." in text_of(lead.calls[1])
    assert "Find both limits" in text_of(workers.calls[0])
    # Each worker is offered its own tools.
    offered = {frozenset(tool.name for tool in call.tools) for call in workers.calls}
    assert offered == {RESEARCHER_TOOLS, frozenset({"create_ticket", "calculate"})}
    # The writer gets the findings and the passages they cite: one message, no transcript, and
    # not the passage nobody cited.
    assert len(workers.calls[-1].messages) == 1
    writer = text_of(workers.calls[-1])
    assert "New 150 [1], old 120 [3]." in writer and "Compare them" in writer
    assert "New: 150." in writer and "Unrelated." not in writer
    finished = events[-1]
    assert isinstance(finished, AgentFinished)
    assert finished.answer.prompt_version == "researcher-1+writer-1"
    assert [s["worker"] for s in finished.steps] == ["researcher", "researcher"]


async def test_a_ticket_without_facts_goes_straight_to_the_writer_and_pauses_there() -> None:
    saver = InMemorySaver()
    agent, _, _ = team(
        [delegate("writer", "Draft it")], [tool_call("create_ticket", "t", **TICKET)], saver
    )
    store = await hr_store()

    [*_, last] = await collect(agent.run("Make a ticket", make_tools(store, HR)))
    assert isinstance(last, AgentPaused)

    resumed, _, workers = team([], ["Ticket #7 was created."], saver)
    tools = partial(make_tools, store, HR)
    events = await collect(resumed.resume(last.thread_id, tools, APPROVED))

    assert events[-1].answer.text == "Ticket #7 was created."  # type: ignore[union-attr]
    assert "Draft it" in text_of(workers.calls[0])


async def test_the_researcher_cannot_draft_a_ticket() -> None:
    agent, _, _ = team(
        [delegate("researcher", "Look"), delegate("writer", "Write")],
        [tool_call("create_ticket", **TICKET), "Found nothing.", "INSUFFICIENT_EVIDENCE"],
        InMemorySaver(),
    )

    events = await collect(agent.run("q", make_tools(await hr_store(), HR)))

    [returned] = [e.result for e in events if isinstance(e, ToolReturned)]
    assert not returned.ok and "no such tool" in returned.content
    assert events[-1].answer.refusal == "model"  # type: ignore[union-attr]


async def test_with_few_steps_left_the_writer_writes_without_asking_the_supervisor() -> None:
    agent, lead, workers = team(
        [delegate("researcher", "Look")],
        [search("a"), "Nothing yet, INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE"],
        max_steps=4,
    )

    await collect(agent.run("q", make_tools(await hr_store(), HR)))

    assert len(lead.calls) == 1
    assert workers.calls[-1].system == "Be the writer."
    assert "Nothing found." in text_of(workers.calls[-1])


# The rule


def test_langgraph_is_imported_only_in_the_graph_package() -> None:
    source = Path(groundwork.__file__).parent
    importing = re.compile(r"^\s*(?:from|import) (?:langgraph|langchain)", re.MULTILINE)

    found = {p for p in source.rglob("*.py") if importing.search(p.read_text())}

    assert found
    assert {p.parent for p in found} == {source / "agent" / "graph"}
