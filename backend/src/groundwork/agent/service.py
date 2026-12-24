"""The agent as the chat uses it: one index's tools, an engine and the router."""

from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from functools import partial
from typing import Any

from groundwork.agent.graph import GraphAgent
from groundwork.agent.loop import Agent, AgentEvent
from groundwork.agent.router import AgentRouter
from groundwork.agent.tools import Toolbox
from groundwork.agent.user_memories import UserMemoryStore
from groundwork.domain.models import Access, SearchFilters
from groundwork.domain.users import User
from groundwork.qa.rewrite import Turn
from groundwork.retrieval.hybrid import Retriever
from groundwork.retrieval.store import ChunkStore


class AgentService:
    def __init__(
        self,
        agent: Agent | GraphAgent,
        router: AgentRouter,
        retriever: Retriever,
        store: ChunkStore,
        memories: UserMemoryStore | None = None,
    ) -> None:
        self.agent = agent
        self.router = router
        self._retriever = retriever
        self._store = store
        self._memories = memories

    @property
    def can_pause(self) -> bool:
        return isinstance(self.agent, GraphAgent) and self.agent.can_pause

    async def run(
        self,
        question: str,
        history: Sequence[Turn] = (),
        filters: SearchFilters | None = None,
        *,
        access: Access,
        user: User | None = None,
        started: float | None = None,
    ) -> AsyncGenerator[AgentEvent]:
        """`user` turns on what is personal: their memories, and pausing for their approval. The
        caller must then store what an AgentPaused asks for. The evaluation passes none."""
        tools = self._toolbox(access, user is not None and self.can_pause, filters)
        memories = await self._recall(user, question)
        run = self.agent.run(question, tools, history, memories=memories, started=started)
        async with aclosing(run) as events:
            async for event in events:
                yield event

    async def resume(
        self, thread_id: str, question: str, result: Mapping[str, Any], *, user: User
    ) -> AsyncGenerator[AgentEvent]:
        """Continue a run of `user`'s, with their access as it is now whoever approved. Raises
        LostRun when nothing is saved of it."""
        assert isinstance(self.agent, GraphAgent)
        memories = await self._recall(user, question)
        make_tools = partial(self._toolbox, user.access, True)
        run = self.agent.resume(thread_id, make_tools, result, memories=memories)
        async with aclosing(run) as events:
            async for event in events:
                yield event

    async def forget(self, thread_id: str) -> None:
        if isinstance(self.agent, GraphAgent):
            await self.agent.forget(thread_id)

    def _toolbox(
        self, access: Access, approvals: bool, filters: SearchFilters | None = None
    ) -> Toolbox:
        return Toolbox(
            self._retriever, self._store, access=access, filters=filters, approvals=approvals
        )

    async def _recall(self, user: User | None, question: str) -> list[str]:
        if user is None or self._memories is None:
            return []
        return await self._memories.recall(user.user_id, question)
