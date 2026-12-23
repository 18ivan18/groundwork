"""Plain RAG or the agent: a small model decides, with a reason the user sees.

A wrong "agent" costs seconds and a wrong "rag" a weaker answer, so anything unclear, and any
failure or delay of the router itself, goes to plain RAG.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from groundwork.llm.base import LLMError, Message
from groundwork.llm.resilient import ResilientLLM, TokenBudget
from groundwork.prompts.loader import Prompt

logger = logging.getLogger(__name__)

RouteName = Literal["rag", "agent"]

# Reasoning models count their reasoning in it.
ROUTE_MAX_TOKENS = 512
# The router runs beside retrieval; past this the question goes to plain RAG.
ROUTE_TIMEOUT_SECONDS = 4.0


class RouteReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The reason first, so the model reasons before it decides.
    reason: str
    route: RouteName


@dataclass(frozen=True)
class RouteDecision:
    route: RouteName
    reason: str
    # The router's model failed or was too slow, so plain RAG was not its choice.
    failed: bool = False


class AgentRouter:
    def __init__(
        self,
        llm: ResilientLLM,
        prompt: Prompt,
        *,
        timeout_seconds: float = ROUTE_TIMEOUT_SECONDS,
    ) -> None:
        self._llm = llm
        self._prompt = prompt
        self._timeout = timeout_seconds

    async def route(self, question: str, *, budget: TokenBudget | None = None) -> RouteDecision:
        """Never raises for a model's failure."""
        try:
            async with asyncio.timeout(self._timeout):
                result = await self._llm.structured(
                    self._prompt.text,
                    [Message("user", question)],
                    RouteReply,
                    max_tokens=ROUTE_MAX_TOKENS,
                    budget=budget,
                )
        except (LLMError, TimeoutError) as error:
            logger.warning("The router failed (%s); using plain RAG", type(error).__name__)
            return RouteDecision("rag", "The router was not available.", failed=True)
        return RouteDecision(result.value.route, " ".join(result.value.reason.split())[:300])
