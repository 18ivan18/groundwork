"""Answer a question: retrieve, gate, generate, then check the citations."""

import logging
import time
from dataclasses import dataclass, replace
from typing import Literal

from groundwork.domain.models import Access, ScoredPassage, SearchFilters
from groundwork.llm.base import Message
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
# replied INSUFFICIENT_EVIDENCE, or its reply was discarded for having no valid citation.
Refusal = Literal["gate", "model", "no_citations"]


@dataclass(frozen=True)
class Answer:
    """`retrieved` is always filled: the UI lists it as closest passages when nothing is cited.

    `text` is empty when `refusal` is set. Token counts are None when the LLM was not called or
    its provider does not report them; `cost_usd` also when the model has no price configured.
    `model` is the model that wrote the reply (after a fallback, not the first one tried), empty
    when the LLM was not called. `prompt_version` is the answer prompt's label, such as answer-2.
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

    @property
    def insufficient_evidence(self) -> bool:
        return self.refusal is not None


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
            set_attributes(
                current,
                refusal=answer.refusal,
                retrieved=len(answer.retrieved),
                cited=len(answer.sources),
                retrieval_ms=answer.retrieval_ms,
                generation_ms=answer.generation_ms,
                model=answer.model,
                cost_usd=answer.cost_usd,
            )
            return answer

    async def _ask(
        self,
        question: str,
        filters: SearchFilters | None,
        top_k: int | None,
        access: Access,
    ) -> Answer:
        started = time.perf_counter()
        with span("qa.retrieve") as current:
            result = await self._retriever.retrieve(
                question, top_k or self._top_k, filters, access=access
            )
            set_attributes(current, best_similarity=result.best_similarity)
        passages = tuple(result.passages)
        retrieval_ms = _elapsed_ms(started)

        if not passes_relevance_gate(result.best_similarity, self._min_relevance):
            return Answer(
                text="",
                sources=(),
                retrieved=passages,
                retrieval_ms=retrieval_ms,
                generation_ms=0,
                refusal="gate",
                prompt_version=self._prompt.label,
            )

        started = time.perf_counter()
        budget = TokenBudget(self._token_budget) if self._token_budget else None
        with span("qa.generate", prompt_version=self._prompt.label, passages=len(passages)):
            completion = await self._llm.complete(
                self._prompt.text,
                [Message("user", build_user_message(question, passages))],
                max_tokens=self._max_tokens,
                budget=budget,
            )
        # Everything known once the LLM has replied. Each outcome below fills in the rest.
        generated = Answer(
            text="",
            sources=(),
            retrieved=passages,
            retrieval_ms=retrieval_ms,
            generation_ms=_elapsed_ms(started),
            input_tokens=completion.usage.input_tokens,
            output_tokens=completion.usage.output_tokens,
            cost_usd=completion.usage.cost_usd,
            model=completion.model,
            prompt_version=self._prompt.label,
        )

        # `in`, not `==`: a model that adds a word or a full stop still means the same thing.
        if INSUFFICIENT_EVIDENCE in completion.text:
            return replace(generated, refusal="model")

        with span("qa.citations") as current:
            validated = validate(completion.text, len(passages))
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
