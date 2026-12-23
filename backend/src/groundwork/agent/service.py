"""The agent as the chat uses it: one index's tools, the loop and the router."""

from collections.abc import AsyncGenerator, Sequence

from groundwork.agent.loop import Agent, AgentEvent
from groundwork.agent.router import AgentRouter
from groundwork.agent.tools import Toolbox
from groundwork.domain.models import Access, SearchFilters
from groundwork.qa.rewrite import Turn
from groundwork.retrieval.hybrid import Retriever
from groundwork.retrieval.store import ChunkStore


class AgentService:
    def __init__(
        self, agent: Agent, router: AgentRouter, retriever: Retriever, store: ChunkStore
    ) -> None:
        self.agent = agent
        self.router = router
        self._retriever = retriever
        self._store = store

    def run(
        self,
        question: str,
        history: Sequence[Turn] = (),
        filters: SearchFilters | None = None,
        *,
        access: Access,
        started: float | None = None,
    ) -> AsyncGenerator[AgentEvent]:
        tools = Toolbox(self._retriever, self._store, access=access, filters=filters)
        return self.agent.run(question, tools, history, started=started)
