"""From the QA service's answers to the API's JSON: one mapper for `/api/ask` and the stream."""

from groundwork.api.schemas import (
    AnswerBody,
    Highlight,
    PassageResponse,
    RetrievalInfo,
    SourceResponse,
)
from groundwork.domain.models import ScoredPassage
from groundwork.qa.chat import Reply
from groundwork.qa.highlight import supporting_spans
from groundwork.qa.service import Answer, Source


def to_passage(passage: ScoredPassage) -> PassageResponse:
    document, chunk = passage.document, passage.chunk
    return PassageResponse(
        doc_id=document.doc_id,
        title=document.title,
        collection_id=document.collection_id,
        doc_type=document.doc_type,
        doc_date=document.doc_date,
        metadata=dict(document.metadata),
        section_path=list(chunk.section_path),
        page=chunk.page,
        excerpt=chunk.text,
        chunk_id=chunk.chunk_id,
        retrieval=RetrievalInfo(
            dense_rank=passage.dense_rank,
            sparse_rank=passage.sparse_rank,
            rrf_score=passage.rrf_score,
            rerank_rank=passage.rerank_rank,
        ),
    )


def to_source(source: Source, answer_text: str) -> SourceResponse:
    """The cited passage, with the sentences that support the answer highlighted. Deterministic
    matching only: the embedding fallback would run the embedder on the event loop."""
    passage = to_passage(source.passage)
    spans = supporting_spans(answer_text, source.id, passage.excerpt)
    return SourceResponse(
        id=source.id,
        highlights=[Highlight(start=span.start, end=span.end) for span in spans],
        **passage.model_dump(),
    )


def answer_body(answer: Answer) -> AnswerBody:
    """The fields every answer response shares."""
    return AnswerBody(
        answer=answer.text,
        insufficient_evidence=answer.insufficient_evidence,
        sources=[to_source(source, answer.text) for source in answer.sources],
        retrieved=[to_passage(passage) for passage in answer.retrieved],
        model=answer.model or None,
        prompt_version=answer.prompt_version,
    )


def render_reply(answer: Answer) -> Reply:
    """The answer as a conversation sends, stores and caches it."""
    return Reply(refusal=answer.refusal, **answer_body(answer).model_dump(mode="json"))
