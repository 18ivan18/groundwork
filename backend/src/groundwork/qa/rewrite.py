"""Turn a follow-up question into a standalone one, so retrieval and the gate can use it.

"And what about the year before?" finds nothing on its own: the search needs the company, the
figure and the year from the turns before. The small model writes the standalone question from
the last few turns, as structured output. A first question has no history and is returned as it
is, without a call. When the model's reply never matches the schema, the original question is
used: a weaker search is better than no answer.

The history is data, as passages are for the answer prompt: an earlier answer may quote a
document that tells AI assistants what to do, so its text cannot close the tags it sits in.
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from groundwork.llm.base import Message
from groundwork.llm.resilient import ResilientLLM, StructuredOutputError, TokenBudget
from groundwork.prompts.loader import Prompt

logger = logging.getLogger(__name__)

# Output tokens for the rewrite. The reasoning models count their reasoning in it, so it is well
# above the length of one question.
REWRITE_MAX_TOKENS = 1024
# An assistant turn is cut to this many characters: the start of an answer names what it is
# about, and a whole answer would cost tokens without helping the rewrite.
MAX_ASSISTANT_CHARS = 600

_TAG = re.compile(r"<(/?(?:conversation|question|user|assistant))", re.IGNORECASE)


@dataclass(frozen=True)
class Turn:
    role: Literal["user", "assistant"]
    content: str


class StandaloneQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str


def _neutralise(text: str) -> str:
    """Text that cannot open or close one of the message's tags."""
    return _TAG.sub(r"&lt;\1", text)


def _shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + " …"


def build_rewrite_message(question: str, history: Sequence[Turn]) -> str:
    turns = []
    for turn in history:
        content = turn.content.strip()
        if turn.role == "assistant":
            content = _shorten(content, MAX_ASSISTANT_CHARS)
        turns.append(f"<{turn.role}>\n{_neutralise(content)}\n</{turn.role}>")
    conversation = "\n".join(turns)
    return (
        f"<conversation>\n{conversation}\n</conversation>\n\n"
        f"<question>\n{_neutralise(question.strip())}\n</question>"
    )


class QueryRewriter:
    def __init__(
        self, llm: ResilientLLM, prompt: Prompt, *, max_tokens: int, max_turns: int = 6
    ) -> None:
        self.llm = llm
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.max_turns = max_turns

    async def rewrite(
        self, question: str, history: Sequence[Turn], *, budget: TokenBudget | None = None
    ) -> str:
        """The standalone question; `question` itself when there is no history, or when the
        model's reply is unusable. Errors other than an unusable reply (a spent budget, every
        model failing) are raised."""
        if not history:
            return question
        recent = list(history)[-self.max_turns :]
        message = Message("user", build_rewrite_message(question, recent))
        try:
            result = await self.llm.structured(
                self.prompt.text,
                [message],
                StandaloneQuestion,
                max_tokens=self.max_tokens,
                budget=budget,
            )
        except StructuredOutputError:
            logger.warning("rewrite: the reply never matched the schema; using the question")
            return question
        rewritten = " ".join(result.value.question.split())
        if not rewritten:
            logger.warning("rewrite: the model returned an empty question; using the question")
            return question
        return rewritten
