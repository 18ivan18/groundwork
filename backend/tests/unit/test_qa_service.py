from collections.abc import Sequence
from datetime import UTC, datetime

import pytest

from groundwork.domain.models import (
    UNRESTRICTED,
    Access,
    Chunk,
    Document,
    ScoredPassage,
    SearchFilters,
)
from groundwork.llm.base import Completion, LLMError, TextBlock, TextDelta, Usage
from groundwork.llm.fake import FakeLLM, StreamTurn, as_task
from groundwork.prompts.loader import load_prompt
from groundwork.qa.service import Answer, AnswerEvent, Finished, QAService, Retrieval, Token
from groundwork.retrieval.embedder import FakeEmbedder
from groundwork.retrieval.hybrid import HybridRetriever, SearchResult
from groundwork.retrieval.memory_store import MemoryStore, memory_index
from groundwork.retrieval.sparse import FixedSparse, build_sparse

DOCUMENT = Document(
    title="ACME Corp · Form 10-K",
    collection_id="uploads",
    doc_type="10-K",
    doc_date=None,
    metadata={"company": "ACME Corp", "ticker": "ACME"},
    filename="acme.txt",
    doc_id="doc",
    ingested_at=datetime(2025, 1, 1, tzinfo=UTC),
)


def passage(number: int, similarity: float | None = 0.7) -> ScoredPassage:
    chunk = Chunk(f"doc:{number}", "doc", f"Passage {number}.", (), None, 0, 1)
    return ScoredPassage(chunk, DOCUMENT, number, number, 0.03, similarity)


class StubRetriever:
    def __init__(self, passages: list[ScoredPassage]) -> None:
        self.passages = passages
        self.calls: list[tuple[str, int, SearchFilters | None, Access]] = []

    async def retrieve(
        self, query: str, k: int, filters: SearchFilters | None = None, *, access: Access
    ) -> SearchResult:
        self.calls.append((query, k, filters, access))
        similarities = [p.dense_similarity for p in self.passages if p.dense_similarity]
        return SearchResult(self.passages[:k], max(similarities, default=None))


PROMPT = load_prompt("answer")


def reply(text: str, input_tokens: int, output_tokens: int) -> Completion:
    return Completion((TextBlock(text),), usage=Usage(input_tokens, output_tokens))


def service_with(retriever: object, llm: FakeLLM, *, top_k: int = 6, **kwargs: object) -> QAService:
    settings: dict[str, object] = {"min_relevance": 0.5, "max_tokens": 100, **kwargs}
    return QAService(retriever, as_task(llm), PROMPT, top_k=top_k, **settings)  # type: ignore[arg-type]


def make_service(
    passages: Sequence[ScoredPassage], *replies: str | Completion | Exception
) -> QAService:
    return service_with(StubRetriever(list(passages)), FakeLLM(list(replies)))


def assert_no_answer(answer: Answer, retrieved: int, refusal: str) -> None:
    assert answer.insufficient_evidence
    assert answer.refusal == refusal
    assert answer.text == ""
    assert answer.sources == ()
    assert len(answer.retrieved) == retrieved


async def test_normal_answer_returns_only_cited_passages_renumbered() -> None:
    passages = [passage(1), passage(2), passage(3)]

    answer = await make_service(passages, "Anvils [3]. Roofs [1].").ask("?", access=UNRESTRICTED)

    assert not answer.insufficient_evidence
    assert answer.text == "Anvils [1]. Roofs [2]."
    assert [(s.id, s.passage.chunk.chunk_id) for s in answer.sources] == [
        (1, "doc:3"),
        (2, "doc:1"),
    ]
    assert len(answer.retrieved) == 3


async def test_invalid_citations_are_dropped() -> None:
    answer = await make_service([passage(1)], "Anvils [1]. Made up [7].").ask(
        "?", access=UNRESTRICTED
    )

    assert answer.text == "Anvils [1]. Made up."
    assert len(answer.sources) == 1


async def test_invalid_citations_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    await make_service([passage(1)], "Anvils [1]. Made up [7].").ask("?", access=UNRESTRICTED)

    assert "(7,)" in caplog.text


async def test_no_valid_citations_means_insufficient_evidence() -> None:
    answer = await make_service([passage(1)], "Made up [7].").ask("?", access=UNRESTRICTED)

    assert_no_answer(answer, 1, "no_citations")


async def test_uncited_text_is_not_returned() -> None:
    assert_no_answer(
        (await make_service([passage(1)], "Anvils sell well.").ask("?", access=UNRESTRICTED)),
        1,
        "no_citations",
    )


async def test_a_discarded_reply_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await make_service([passage(1)], "Anvils sell well.").ask("?", access=UNRESTRICTED)

    assert "no valid citations" in caplog.text


async def test_full_width_citations_from_gpt_oss_count_as_cited() -> None:
    answer = await make_service([passage(1), passage(2)], "Anvils【2】.").ask(
        "?", access=UNRESTRICTED
    )

    assert answer.text == "Anvils[1]."
    assert answer.sources[0].passage.chunk.chunk_id == "doc:2"


async def test_retrieval_gate_does_not_call_the_llm() -> None:
    service = make_service([passage(1, 0.49), passage(2, 0.3)])

    answer = await service.ask("?", access=UNRESTRICTED)

    assert_no_answer(answer, 2, "gate")
    assert answer.generation_ms == 0
    assert answer.input_tokens is None


async def test_gate_threshold_is_inclusive() -> None:
    assert not (
        await make_service([passage(1, 0.5)], "Anvils [1].").ask("?", access=UNRESTRICTED)
    ).insufficient_evidence


async def test_one_relevant_passage_opens_the_gate() -> None:
    passages = [passage(1, 0.1), passage(2, 0.9)]

    assert not (
        await make_service(passages, "Anvils [2].").ask("?", access=UNRESTRICTED)
    ).insufficient_evidence


async def test_a_relevant_candidate_outside_the_top_k_opens_the_gate() -> None:
    # The re-ranker may push the passage dense search liked best out of the top k.
    service = service_with(
        StubRetriever([passage(1, 0.1), passage(2, 0.9)]), FakeLLM(["Anvils [1]."]), top_k=1
    )

    assert not (await service.ask("?", access=UNRESTRICTED)).insufficient_evidence


async def test_passages_found_only_by_bm25_do_not_open_the_gate() -> None:
    assert_no_answer(
        (await make_service([passage(1, None)]).ask("?", access=UNRESTRICTED)), 1, "gate"
    )


async def test_no_passages_does_not_call_the_llm() -> None:
    assert_no_answer((await make_service([]).ask("?", access=UNRESTRICTED)), 0, "gate")


@pytest.mark.parametrize(
    "reply", ["INSUFFICIENT_EVIDENCE", " INSUFFICIENT_EVIDENCE.\n", "INSUFFICIENT_EVIDENCE [1]"]
)
async def test_insufficient_evidence_reply(reply: str) -> None:
    assert_no_answer(
        (await make_service([passage(1)], reply).ask("?", access=UNRESTRICTED)), 1, "model"
    )


async def test_an_answer_has_no_refusal() -> None:
    assert (
        await make_service([passage(1)], "Anvils [1].").ask("?", access=UNRESTRICTED)
    ).refusal is None


async def test_token_usage_is_passed_on() -> None:
    answer = await make_service([passage(1)], reply("Anvils [1].", 900, 40)).ask(
        "?", access=UNRESTRICTED
    )

    assert (answer.input_tokens, answer.output_tokens) == (900, 40)


async def test_token_usage_is_kept_when_the_model_refuses() -> None:
    answer = await make_service([passage(1)], reply("INSUFFICIENT_EVIDENCE", 900, 3)).ask(
        "?", access=UNRESTRICTED
    )

    assert (answer.refusal, answer.input_tokens, answer.output_tokens) == ("model", 900, 3)


async def test_llm_errors_reach_the_caller() -> None:
    with pytest.raises(LLMError, match="boom"):
        await make_service([passage(1)], LLMError("boom")).ask("?", access=UNRESTRICTED)


async def test_the_llm_receives_the_prompt_and_token_limit() -> None:
    llm = FakeLLM(["Anvils [1]."])
    service = service_with(StubRetriever([passage(1)]), llm, max_tokens=123)

    await service.ask("Who sells anvils?", access=UNRESTRICTED)

    call = llm.calls[0]
    assert call.system == PROMPT.text
    assert call.max_tokens == 123
    content = call.messages[0].content
    assert isinstance(content, str)
    assert "Who sells anvils?" in content
    assert "Passage 1." in content


async def test_filters_and_top_k_reach_the_retriever() -> None:
    retriever = StubRetriever([passage(1)])
    service = service_with(retriever, FakeLLM(["A [1]."]))
    filters = SearchFilters(collections=("sec-10k",), metadata={"ticker": "ACME"})

    hana = Access.of({"everyone", "hr"})

    await service.ask("?", filters, top_k=3, access=hana)

    assert retriever.calls == [("?", 3, filters, hana)]


async def test_top_k_defaults_to_the_setting() -> None:
    retriever = StubRetriever([passage(1)])
    service = service_with(retriever, FakeLLM(["A [1]."]))

    await service.ask("?", access=UNRESTRICTED)

    assert retriever.calls[0][1] == 6


async def test_end_to_end_with_a_real_index() -> None:
    store = MemoryStore(memory_index(FakeEmbedder().dimension))
    texts = ["ACME sells anvils to coyotes.", "The warehouse roof leaks."]
    chunks = [Chunk("x", "x", t, (), None, 0, 1) for t in texts]
    embedder = FakeEmbedder()
    await store.add(DOCUMENT, "hash", chunks, embedder.embed_documents(texts))
    sparse = FixedSparse(await build_sparse(store))
    retriever = HybridRetriever(embedder, store, sparse, candidates=5, rrf_k=60)
    service = service_with(
        retriever, FakeLLM(["ACME sells anvils [1]."]), top_k=2, min_relevance=0.1
    )

    answer = await service.ask("Who sells anvils to coyotes?", access=UNRESTRICTED)

    assert answer.text == "ACME sells anvils [1]."
    assert answer.sources[0].passage.chunk.text == texts[0]


async def test_an_answer_records_its_model_prompt_version_and_cost() -> None:
    answer = await make_service([passage(1)], reply("Anvils [1].", 900, 40)).ask(
        "?", access=UNRESTRICTED
    )

    assert answer.model == "fake"
    assert answer.prompt_version == PROMPT.label
    # FakeLLM's route has no price.
    assert answer.cost_usd is None


async def test_a_gate_refusal_records_the_prompt_version_but_no_model() -> None:
    answer = await make_service([passage(1, 0.1)]).ask("?", access=UNRESTRICTED)

    assert (answer.refusal, answer.model, answer.prompt_version) == ("gate", "", PROMPT.label)


# Streaming (#67): the same retrieval, gate and citation check as `ask`, with the tokens between.


async def collect_stream(service: QAService, question: str = "Q?") -> list[AnswerEvent]:
    return [event async for event in service.stream(question, access=UNRESTRICTED)]


async def test_stream_yields_retrieval_then_tokens_then_the_checked_answer() -> None:
    passages = [passage(1), passage(2), passage(3)]
    llm = FakeLLM([reply("Passage two says so [2].", 10, 5)])

    events = await collect_stream(service_with(StubRetriever(passages), llm))

    retrieval, *tokens, finished = events
    assert isinstance(retrieval, Retrieval)
    assert retrieval.passed_gate and len(retrieval.passages) == 3
    assert len(tokens) == 2
    # The preview is the raw reply; the answer is checked and renumbered as `ask` does.
    assert "".join(t.text for t in tokens if isinstance(t, Token)) == "Passage two says so [2]."
    assert isinstance(finished, Finished)
    answer = finished.answer
    assert answer.text == "Passage two says so [1]."
    assert [s.passage.chunk.chunk_id for s in answer.sources] == ["doc:2"]
    assert (answer.input_tokens, answer.output_tokens, answer.model) == (10, 5, "fake")
    assert answer.first_token_ms is not None and answer.first_token_ms >= 0


async def test_stream_gate_yields_no_tokens_and_calls_no_llm() -> None:
    llm = FakeLLM([])

    events = await collect_stream(service_with(StubRetriever([passage(1, 0.1)]), llm))

    retrieval, finished = events
    assert isinstance(retrieval, Retrieval) and not retrieval.passed_gate
    assert isinstance(finished, Finished)
    assert_no_answer(finished.answer, 1, "gate")
    assert finished.answer.first_token_ms is None
    assert llm.calls == []


@pytest.mark.parametrize(
    ("text", "refusal"), [("INSUFFICIENT_EVIDENCE", "model"), ("No citation here.", "no_citations")]
)
async def test_stream_refuses_as_ask_does(text: str, refusal: str) -> None:
    events = await collect_stream(make_service([passage(1)], text))

    finished = events[-1]
    assert isinstance(finished, Finished)
    assert_no_answer(finished.answer, 1, refusal)


async def test_stream_raises_a_failure_after_the_tokens_it_sent() -> None:
    llm = FakeLLM([StreamTurn((TextDelta("Half an"),), error=LLMError("gone"))])
    service = service_with(StubRetriever([passage(1)]), llm)
    seen: list[AnswerEvent] = []

    with pytest.raises(LLMError):
        async for event in service.stream("Q?", access=UNRESTRICTED):
            seen.append(event)

    assert [type(e) for e in seen] == [Retrieval, Token]


async def test_stream_searches_with_the_question_it_is_given() -> None:
    retriever = StubRetriever([passage(1)])
    service = service_with(retriever, FakeLLM(["Yes [1]."]))

    await collect_stream(service, "Standalone question?")

    assert retriever.calls[0][0] == "Standalone question?"
