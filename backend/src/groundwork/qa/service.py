"""Answer a question: retrieve, gate, generate, then check the citations.

`ask` returns the whole answer; `stream` yields the same steps as they happen, the model's raw
tokens included, and ends with the same checked answer (D24). Both share retrieval, the gate and
the citation check, so a streamed answer is never checked differently.
"""

import logging
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, replace
from typing import Literal

from opentelemetry.trace import Span

from groundwork.domain.models import Access, ScoredPassage, SearchFilters
from groundwork.llm.base import LLMError, Message, Stop, TextDelta, Usage, UsageEvent
from groundwork.llm.resilient import ResilientLLM, TokenBudget
from groundwork.observability.tracing import set_attributes, span
from groundwork.prompts.loader import Prompt
from groundwork.qa.citations import validate
from groundwork.qa.prompt import INSUFFICIENT_EVIDENCE, build_user_message
from groundwork.retrieval.hybrid import Retriever

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Source:
    """A passage the answer cites. `id` is the number used in the answer text."""

    id: int
    passage: ScoredPassage


# Why no answer was written: the relevance gate stopped the question before the LLM, the model
# replied INSUFFICIENT_EVIDENCE, or its reply was discarded for having no valid citation. The last
# three are the agent's (agent/loop.py): it ran out of steps, tokens or time before answering.
Refusal = Literal["gate", "model", "no_citations", "step_limit", "token_budget", "timeout"]


@dataclass(frozen=True)
class Answer:
    """`retrieved` is always filled: the UI lists it as closest passages when nothing is cited.

    `text` is empty when `refusal` is set. Token counts are None when the LLM was not called or
    its provider does not report them; `cost_usd` also when the model has no price configured.
    `model` is the model that wrote the reply (after a fallback, not the first one tried), empty
    when the LLM was not called. `prompt_version` is the answer prompt's label, such as answer-2.
    `first_token_ms` is set by `stream` only: milliseconds from the start of the request (see
    `QAService.stream`) to the model's first token, None when no token came. It is defined there
    and nowhere else.
    """

    text: str
    sources: tuple[Source, ...]
    retrieved: tuple[ScoredPassage, ...]
    retrieval_ms: int
    generation_ms: int
    refusal: Refusal | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    model: str = ""
    prompt_version: str = ""
    first_token_ms: int | None = None

    @property
    def insufficient_evidence(self) -> bool:
        return self.refusal is not None


# What `stream` yields, in this order: one Retrieval, any number of Tokens, one Finished.


@dataclass(frozen=True)
class Retrieval:
    """The passages found, and whether the relevance gate let the question through."""

    passages: tuple[ScoredPassage, ...]
    retrieval_ms: int
    passed_gate: bool


@dataclass(frozen=True)
class Token:
    """Raw model text: a preview only. Its citations are unchecked and numbered as in the
    prompt; the Finished answer replaces it."""

    text: str


@dataclass(frozen=True)
class Finished:
    answer: Answer


AnswerStep = Retrieval | Token | Finished


def _trace_answer(current: Span, answer: Answer) -> None:
    """The answer's outcome on its `qa.ask` span: no question or answer text."""
    set_attributes(
        current,
        refusal=answer.refusal,
        retrieved=len(answer.retrieved),
        cited=len(answer.sources),
        retrieval_ms=answer.retrieval_ms,
        generation_ms=answer.generation_ms,
        first_token_ms=answer.first_token_ms,
        model=answer.model,
        cost_usd=answer.cost_usd,
    )


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def passes_relevance_gate(best_similarity: float | None, min_relevance: float) -> bool:
    """Check the best dense similarity among the retrieval candidates.

    BM25 scores cannot open the gate, because a shared word such as "revenue" says nothing about
    whether the question is on topic. Nor can the re-ranker's: its scores are not calibrated, and
    the threshold was tuned on dense similarity.
    """
    return best_similarity is not None and best_similarity >= min_relevance


class QAService:
    def __init__(
        self,
        retriever: Retriever,
        llm: ResilientLLM,
        prompt: Prompt,
        *,
        top_k: int,
        min_relevance: float,
        max_tokens: int,
        token_budget: int | None = None,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._prompt = prompt
        self._token_budget = token_budget
        self._top_k = top_k
        self._min_relevance = min_relevance
        self._max_tokens = max_tokens

    @property
    def model(self) -> str:
        """The model asked first."""
        return self._llm.chain[0].model

    @property
    def prompt_version(self) -> str:
        """The answer prompt's label, such as answer-5."""
        return self._prompt.label

    def effective_top_k(self, top_k: int | None) -> int:
        """How many passages a search returns: `top_k` when asked for, else the default."""
        return top_k or self._top_k

    def new_budget(self) -> TokenBudget | None:
        """A fresh per-request token budget, for every LLM call one question makes."""
        return TokenBudget(self._token_budget) if self._token_budget else None

    async def ask(
        self,
        question: str,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
        *,
        access: Access,
    ) -> Answer:
        """Answer from the documents `access` may read. Raises LLMError if the provider fails."""
        with span("qa.ask", prompt_version=self._prompt.label) as current:
            answer = await self._ask(question, filters, top_k, access)
            _trace_answer(current, answer)
            return answer

    async def stream(
        self,
        question: str,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
        *,
        access: Access,
        budget: TokenBudget | None = None,
        started: float | None = None,
    ) -> AsyncGenerator[AnswerStep]:
        """As `ask`, step by step, with the same spans. A gated question yields no Token and
        calls no LLM. Raises LLMError if the provider fails, possibly after some Tokens.

        `budget` is shared with the request's other LLM calls; without one the request gets its
        own. `started` is when the request began, on the `time.perf_counter` clock: the answer's
        `first_token_ms` counts from it, so it includes whatever the caller did first (such as
        rewriting a follow-up). Without it, it counts from this call."""
        started = time.perf_counter() if started is None else started
        with span("qa.ask", prompt_version=self._prompt.label, streamed=True) as current:
            retrieval = await self._retrieve(question, filters, top_k, access)
            yield retrieval
            answer = self._gated(retrieval)
            if retrieval.passed_gate:
                async for step in self._generate_streamed(question, retrieval, budget, started):
                    if isinstance(step, Token):
                        yield step
                    else:
                        answer = step
            _trace_answer(current, answer)
            yield Finished(answer)

    async def _generate_streamed(
        self,
        question: str,
        retrieval: Retrieval,
        budget: TokenBudget | None,
        started: float,
    ) -> AsyncGenerator[Token | Answer]:
        """The model's tokens as they come, then the checked answer."""
        system, messages = self._request(question, retrieval.passages)
        generation_started = time.perf_counter()
        first_token_ms: int | None = None
        text: list[str] = []
        usage = Usage()
        stop: Stop | None = None
        with span(
            "qa.generate", prompt_version=self._prompt.label, passages=len(retrieval.passages)
        ):
            events = self._llm.stream(
                system,
                messages,
                max_tokens=self._max_tokens,
                budget=budget if budget is not None else self.new_budget(),
            )
            async for event in events:
                match event:
                    case TextDelta(delta):
                        if first_token_ms is None:
                            first_token_ms = _elapsed_ms(started)
                        text.append(delta)
                        yield Token(delta)
                    case UsageEvent(reported):
                        usage = reported
                    case Stop():
                        stop = event
        if stop is None:
            raise LLMError("The LLM provider ended the stream without finishing.")
        answer = self._finish(
            retrieval,
            "".join(text),
            generation_ms=_elapsed_ms(generation_started),
            usage=usage,
            model=stop.model,
        )
        yield replace(answer, first_token_ms=first_token_ms)

    async def _ask(
        self,
        question: str,
        filters: SearchFilters | None,
        top_k: int | None,
        access: Access,
    ) -> Answer:
        retrieval = await self._retrieve(question, filters, top_k, access)
        if not retrieval.passed_gate:
            return self._gated(retrieval)

        started = time.perf_counter()
        system, messages = self._request(question, retrieval.passages)
        with span(
            "qa.generate", prompt_version=self._prompt.label, passages=len(retrieval.passages)
        ):
            completion = await self._llm.complete(
                system, messages, max_tokens=self._max_tokens, budget=self.new_budget()
            )
        return self._finish(
            retrieval,
            completion.text,
            generation_ms=_elapsed_ms(started),
            usage=completion.usage,
            model=completion.model,
        )

    async def _retrieve(
        self,
        question: str,
        filters: SearchFilters | None,
        top_k: int | None,
        access: Access,
    ) -> Retrieval:
        started = time.perf_counter()
        with span("qa.retrieve") as current:
            result = await self._retriever.retrieve(
                question, self.effective_top_k(top_k), filters, access=access
            )
            set_attributes(current, best_similarity=result.best_similarity)
        return Retrieval(
            tuple(result.passages),
            _elapsed_ms(started),
            passes_relevance_gate(result.best_similarity, self._min_relevance),
        )

    def _gated(self, retrieval: Retrieval) -> Answer:
        return Answer(
            text="",
            sources=(),
            retrieved=retrieval.passages,
            retrieval_ms=retrieval.retrieval_ms,
            generation_ms=0,
            refusal="gate",
            prompt_version=self._prompt.label,
        )

    def _request(
        self, question: str, passages: tuple[ScoredPassage, ...]
    ) -> tuple[str, list[Message]]:
        return self._prompt.text, [Message("user", build_user_message(question, passages))]

    def _finish(
        self, retrieval: Retrieval, reply: str, *, generation_ms: int, usage: Usage, model: str
    ) -> Answer:
        """The answer from the model's whole reply: a refusal, or the text with its citations
        checked and renumbered."""
        passages = retrieval.passages
        # Everything known once the LLM has replied. Each outcome below fills in the rest.
        generated = Answer(
            text="",
            sources=(),
            retrieved=passages,
            retrieval_ms=retrieval.retrieval_ms,
            generation_ms=generation_ms,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=usage.cost_usd,
            model=model,
            prompt_version=self._prompt.label,
        )

        # `in`, not `==`: a model that adds a word or a full stop still means the same thing.
        if INSUFFICIENT_EVIDENCE in reply:
            return replace(generated, refusal="model")

        with span("qa.citations") as current:
            validated = validate(reply, len(passages))
            set_attributes(
                current,
                cited=len(validated.cited_ids_in_order),
                dropped=len(validated.dropped_ids),
            )
        if validated.dropped_ids:
            logger.warning("Dropped citations of unknown passages: %s", validated.dropped_ids)
        if not validated.cited_ids_in_order:
            # Worth a warning: this looks the same to users as the model finding no evidence.
            logger.warning("Discarded an LLM reply with no valid citations")
            return replace(generated, refusal="no_citations")

        sources = tuple(
            Source(new_id, passages[passage_id - 1])
            for new_id, passage_id in enumerate(validated.cited_ids_in_order, start=1)
        )
        return replace(generated, text=validated.text, sources=sources)
