"""Pydantic request and response models. These belong to the API layer only.

The examples use an invented company, because they appear in the public API docs.
"""

from datetime import date, datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

from groundwork.ingestion.jobs import JobStatus

# Lowercase words joined by hyphens, such as `sec-10k`: collection ids appear in URLs and filters.
CollectionId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$", max_length=40)]
DocTypeText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=50)]

_EXAMPLE_PASSAGE: dict[str, JsonValue] = {
    "doc_id": "42",
    "title": "ACME Corp · Form 10-K",
    "collection_id": "sec-10k",
    "doc_type": "10-K",
    "doc_date": "2025-09-27",
    "metadata": {"company": "ACME Corp", "ticker": "ACME", "form": "10-K"},
    "section_path": ["Item 1 — Business"],
    "page": None,
    "excerpt": "ACME Corp sells anvils to blacksmiths.",
    "chunk_id": "9f2c1e7a:4",
    "retrieval": {"dense_rank": 1, "sparse_rank": 3, "rrf_score": 0.0323, "rerank_rank": 1},
}


class HealthResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "status": "ok",
                    "llm_model": "openai/gpt-oss-120b",
                    "embedder": "BAAI/bge-small-en-v1.5",
                    "documents": 3,
                    "chunks": 438,
                    "active_index": "window-400-header",
                }
            ]
        }
    )

    status: Literal["ok"] = Field(description="Always `ok`: a failing service does not answer.")
    llm_model: str | None = Field(
        description=(
            "The model that answers questions first, from conf/models.yaml. Others take over "
            "when it fails. Null before the server has started its LLM."
        )
    )
    embedder: str = Field(description="The embedding model behind the index.")
    documents: int | None = Field(
        description="Documents in the active index, all users' together. Admins only; null "
        "for everyone else, whose count would reveal documents they can't see."
    )
    chunks: int | None = Field(
        description="Passages in the active index. Admins only, like `documents`."
    )
    active_index: str | None = Field(
        description="The name of the chunk index this service searches."
    )


class ConfigResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"upload_types": [".htm", ".html", ".md", ".txt"], "max_upload_mb": 20}]
        }
    )

    upload_types: list[str] = Field(
        description="File suffixes that uploads accept, lowercase and sorted."
    )
    max_upload_mb: int = Field(description="The largest file an upload accepts, in megabytes.")


class ErrorResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"detail": "The LLM provider rejected the API key."}]}
    )

    detail: str = Field(description="A message that is safe to show to users.")


class AskFilters(BaseModel):
    """Limits the search. An empty list places no limit on that field."""

    collections: list[CollectionId] = Field(default=[], description="Keep these collections.")
    doc_types: list[DocTypeText] = Field(default=[], description="Keep these document types.")
    date_from: date | None = Field(
        default=None,
        description="Keep documents dated on or after this day. Undated ones never match.",
    )
    date_to: date | None = Field(
        default=None,
        description="Keep documents dated on or before this day. Undated ones never match.",
    )
    metadata: dict[str, str] = Field(
        default={}, description="Keep documents whose metadata has every one of these values."
    )


class AskRequest(BaseModel):
    # Stripping first means a question of only spaces fails the length check.
    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "examples": [
                {
                    "question": "Who buys ACME's anvils?",
                    "filters": {"collections": ["sec-10k"], "metadata": {"ticker": "ACME"}},
                    "top_k": 8,
                }
            ]
        },
    )

    question: str = Field(min_length=3, max_length=1000, description="The analyst's question.")
    filters: AskFilters | None = Field(default=None, description="Limits on what is searched.")
    top_k: int | None = Field(
        default=None, ge=1, le=20, description="Passages to retrieve. Defaults to TOP_K."
    )


class AskStreamRequest(AskRequest):
    mode: Literal["auto", "rag", "agent"] = Field(
        default="auto",
        description="`agent` answers in several steps with tools; `rag` with one search; `auto` "
        "lets a small model choose. Without an agent model all are `rag`.",
    )


class RetrievalInfo(BaseModel):
    dense_rank: int | None = Field(description="Rank in vector search. Null if it did not appear.")
    sparse_rank: int | None = Field(description="Rank in BM25 search. Null if it did not appear.")
    rrf_score: float = Field(description="The score after Reciprocal Rank Fusion.")
    rerank_rank: int | None = Field(
        default=None,
        description="Rank after cross-encoder re-ranking, which sets the order of the passages. "
        "Null if re-ranking is off.",
    )


class PassageResponse(BaseModel):
    doc_id: str = Field(description="The document's ID in the library.")
    title: str = Field(description="The document's title.")
    collection_id: str = Field(description="The collection the document belongs to.")
    doc_type: str = Field(description="The kind of document, such as `10-K` or `runbook`.")
    doc_date: date | None = Field(description="The date the document is about, if known.")
    metadata: dict[str, str] = Field(description="Fields only some collections have.")
    section_path: list[str] = Field(
        description="The headings the passage sits under, outermost first, such as an Item of "
        "a 10-K or a chapter. Empty when it is under none."
    )
    page: int | None = Field(description="The page number, for formats that have pages.")
    excerpt: str = Field(description="The full passage text, exactly as indexed.")
    chunk_id: str = Field(description="The passage's ID: the doc_id and its position in it.")
    retrieval: RetrievalInfo = Field(description="How the two searches ranked this passage.")


class Highlight(BaseModel):
    start: int = Field(ge=0, description="The first character highlighted in `excerpt`.")
    end: int = Field(ge=0, description="One past the last: `excerpt[start:end]` is highlighted.")


class SourceResponse(PassageResponse):
    id: int = Field(description="The number that cites this passage in the answer, as in [1].")
    highlights: list[Highlight] = Field(
        default=[],
        description="The sentences of `excerpt` that support the answer sentences citing this "
        "passage, in order and not overlapping. Empty when none was found.",
    )


class Timings(BaseModel):
    retrieval: int = Field(description="Milliseconds spent searching.")
    generation: int = Field(description="Milliseconds spent in the LLM. 0 if it was not called.")


class AnswerBody(BaseModel):
    """A checked answer: what `/api/ask` returns and the stream's `answer` event carries."""

    answer: str = Field(description="Empty when insufficient_evidence is true.")
    insufficient_evidence: bool = Field(
        description="True when the documents do not support an answer, so none was written."
    )
    sources: list[SourceResponse] = Field(description="Only the passages the answer cites.")
    retrieved: list[PassageResponse] = Field(description="Every passage retrieved.")
    model: str | None = Field(
        description="The model that wrote the answer; null when none did, as when the relevance "
        "gate answered."
    )
    prompt_version: str = Field(description="The answer prompt's version, such as answer-3.")


class AskResponse(AnswerBody):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "answer": "ACME Corp sells its anvils to blacksmiths [1].",
                    "insufficient_evidence": False,
                    "sources": [{"id": 1, **_EXAMPLE_PASSAGE}],
                    "retrieved": [_EXAMPLE_PASSAGE],
                    "timings_ms": {"retrieval": 21, "generation": 665},
                    "model": "openai/gpt-oss-120b",
                    "prompt_version": "answer-3",
                }
            ]
        }
    )

    timings_ms: Timings = Field(description="Where the time went.")


class DocumentResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "doc_id": "42",
                    "title": "ACME Corp · Form 10-K",
                    "collection_id": "sec-10k",
                    "doc_type": "10-K",
                    "doc_date": "2025-09-27",
                    "metadata": {"company": "ACME Corp", "ticker": "ACME", "form": "10-K"},
                    "filename": "ACME-10-K-2025-09-27.txt",
                    "access_groups": ["everyone"],
                    "owner_id": None,
                    "ingested_at": "2025-11-01T09:30:00Z",
                    "chunks": 193,
                    "format": "txt",
                }
            ]
        }
    )

    doc_id: str = Field(description="The document's ID in the library.")
    title: str = Field(description="The document's title.")
    collection_id: str = Field(description="The collection the document belongs to.")
    doc_type: str = Field(description="The kind of document, such as `10-K` or `runbook`.")
    doc_date: date | None = Field(description="The date the document is about, if known.")
    metadata: dict[str, str] = Field(description="Fields only some collections have.")
    filename: str = Field(description="The original file name.")
    access_groups: list[str] = Field(description="Groups whose members may read it.")
    owner_id: str | None = Field(description="Who uploaded it; none for the demo corpora.")
    ingested_at: datetime = Field(description="When it was indexed.")
    chunks: int = Field(description="Passages indexed from this document.")
    format: str = Field(
        description="The file's format: its suffix, lowercase and without the dot, such as `md`, "
        "`html` (also for `.htm`), `txt` or `pdf`. Empty when the file name has none."
    )


class LibraryFacetsResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "collections": ["northwind", "sec-10k", "uploads"],
                    "doc_types": ["10-K", "notes", "policy"],
                    "formats": ["html", "md", "txt"],
                    "access_groups": ["everyone", "private:alice"],
                    "owners": ["alice"],
                }
            ]
        }
    )

    collections: list[str] = Field(description="Collections of the documents the user may read.")
    doc_types: list[str] = Field(description="Their document types.")
    formats: list[str] = Field(description="Their formats, as `format` in the document list.")
    access_groups: list[str] = Field(description="The groups they are shared with.")
    owners: list[str] = Field(description="The users who uploaded them; corpora have no owner.")


class CollectionResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"id": "sec-10k", "name": "sec-10k", "description": None, "protected": True}
            ]
        }
    )

    id: str = Field(description="The value for the `collection` filter and upload field.")
    name: str = Field(description="The name to show for the collection.")
    description: str | None = Field(description="What the collection holds, if described.")
    protected: bool = Field(
        description="Whether it holds corpus documents, which change only through the corpora: "
        "nobody edits or deletes them in the library."
    )


class UploadResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"job_id": "933dac8b", "doc_id": None}]}
    )

    job_id: str = Field(description="Poll this with GET /api/jobs/{job_id}.")
    doc_id: str | None = Field(
        description="The document's ID when the file is already in the library; null for a new "
        "file, which gets its ID once indexed."
    )


class JobResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "job_id": "933dac8b-3c1e-4c8e-9c55-0d3f0c1f6a52",
                    "kind": "ingest_document",
                    "owner_id": "alice",
                    "filename": "runbook.md",
                    "doc_id": None,
                    "status": "embedding",
                    "progress": 60,
                    "attempts": 1,
                    "max_attempts": 3,
                    "error": None,
                    "chunks": None,
                    "cancel_requested": False,
                    "created_at": "2025-11-01T09:30:00Z",
                    "updated_at": "2025-11-01T09:30:12Z",
                }
            ]
        }
    )

    job_id: str = Field(description="Poll, retry or cancel the job with this.")
    kind: str = Field(description="`ingest_document` for an upload or a corpus file.")
    owner_id: str | None = Field(description="Who started it; null for the corpus ingest.")
    filename: str | None = Field(
        description="The file being indexed. Shown to the job's owner and admins."
    )
    doc_id: str | None = Field(
        description="The document it stored, once known. Shown to the job's owner and admins."
    )
    status: JobStatus = Field(
        description="`indexed`, `failed`, `dead` and `cancelled` are final. `failed` will not "
        "succeed on retry as it is; `dead` ran out of attempts and may."
    )
    progress: int = Field(ge=0, le=100, description="Percentage done.")
    attempts: int = Field(description="Attempts started, counting the current one.")
    max_attempts: int = Field(description="After this many failed attempts the job is `dead`.")
    error: str | None = Field(description="What went wrong, when the job failed or is retrying.")
    chunks: int | None = Field(description="Passages indexed, when status is `indexed`.")
    cancel_requested: bool = Field(description="A cancel was asked for and the worker will stop.")
    created_at: datetime = Field(description="When the job was queued.")
    updated_at: datetime = Field(description="Its last change, heartbeats included.")


class UserResponse(BaseModel):
    user_id: str = Field(description="The value to send in the `X-User` header.")
    display_name: str = Field(description="The name to show for the user.")
    groups: list[str] = Field(description="The access groups whose documents this user can read.")


class DocumentDetailResponse(DocumentResponse):
    indexes: list[str] = Field(description="The chunk indexes that hold this document.")
    jobs: list[JobResponse] = Field(description="Its ingestion jobs, newest first.")
    can_edit: bool = Field(description="Whether this user may change its tags and groups.")
    can_delete: bool = Field(description="Whether this user may delete it.")
    downloadable: bool = Field(description="Whether the original file can be downloaded.")


class DocumentPatch(BaseModel):
    """Fields left out stay as they are."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"title": "Leave policy 2025", "access_groups": ["hr"]}]},
    )

    title: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
        | None
    ) = Field(default=None, description="The title shown in the library and in citations.")
    doc_type: DocTypeText | None = Field(default=None, description="The kind of document.")
    doc_date: date | None = Field(default=None, description="The date it is about.")
    access_groups: list[str] | None = Field(
        default=None,
        description="Groups that may read it, from the editor's own (`GET /api/me`). An empty "
        "list: only the editor.",
    )


class BulkDeleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_ids: list[str] = Field(min_length=1, max_length=200, description="Documents to delete.")


class BulkDeleteResponse(BaseModel):
    deleted: list[str] = Field(description="The documents deleted.")
    not_found: list[str] = Field(
        description="Ids that are not documents this user may delete. Nothing says which."
    )


class ConversationCreate(BaseModel):
    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"examples": [{"title": "Travel expenses"}]}
    )

    title: Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)] | None = Field(
        default=None,
        description="The name to show in the conversation list. Blank or left out: none yet.",
    )


class ConversationResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": "5f0c6f1e-8a4b-4c1d-9a51-3c7f2b1d9e10",
                    "title": "Travel expenses",
                    "created_at": "2025-11-01T09:30:00Z",
                }
            ]
        }
    )

    id: UUID = Field(description="The conversation's ID, for its messages and questions.")
    title: str | None = Field(description="The name to show; null until it has one.")
    created_at: datetime = Field(description="When it was started.")
    awaiting_approval: bool = Field(
        default=False, description="The agent waits here for the user's decision."
    )


class TicketDraft(BaseModel):
    title: str = Field(description="The ticket's title.")
    body: str = Field(description="The ticket's text.")
    priority: Literal["low", "normal", "high"] = Field(description="Its priority.")


class ApprovalResponse(BaseModel):
    """What a paused run asks to do, or what became of it."""

    id: int = Field(description="Names this request when deciding: a run may ask more than once.")
    thread_id: str = Field(description="The run, for its `approve` and `reject` routes.")
    kind: Literal["ticket", "memory"] = Field(description="What approving it creates.")
    status: Literal["pending", "approved", "rejected"] = Field(
        description="Nothing exists while `pending` or `rejected`."
    )
    ticket: TicketDraft | None = Field(description="The draft, for a ticket.")
    memory: str | None = Field(description="What would be remembered, for a memory.")
    ticket_id: int | None = Field(description="The ticket's number, once created.")
    drafted_for: str = Field(description="The user whose run it is.")
    conversation_id: UUID | None = Field(
        description="Where it was drafted; null for anyone but that user."
    )
    decided_by: str | None = Field(description="Who approved or rejected it.")
    reason: str | None = Field(description="Why it was rejected, if they said.")
    created_at: datetime = Field(description="When it was drafted.")
    decided_at: datetime | None = Field(description="When it was decided.")


class ApproveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approval_id: int = Field(description="The `id` of the approval the user was shown.")
    draft: dict[str, str] | None = Field(
        default=None,
        description="The whole draft as edited: `title`, `body` and `priority` for a ticket, "
        "`content` for a memory. Leave it out to approve the draft as it is.",
    )


class RejectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    approval_id: int = Field(description="The `id` of the approval the user was shown.")
    reason: str | None = Field(default=None, max_length=500, description="Kept with the draft.")


class MemoryResponse(BaseModel):
    id: int = Field(description="For deleting it.")
    content: str = Field(description="What the agent remembers.")
    source: str = Field(description="Where it came from: `conversation:<id>`.")
    conversation_title: str | None = Field(description="That conversation's title, if it has one.")
    created_at: datetime = Field(description="When it was approved.")


class AgentCall(BaseModel):
    id: str = Field(description="The call's ID within the answer.")
    name: str = Field(description="The tool.")
    arguments: dict[str, Any] = Field(description="As the model wrote them.")
    ok: bool = Field(description="False when the tool returned an error to the model.")
    summary: str = Field(description="The result in one line.")
    duration_ms: int = Field(description="How long the tool took.")
    draft: TicketDraft | None = Field(description="A ticket draft. Nothing was created.")


class AgentStep(BaseModel):
    step: int = Field(description="The step's number, from 1.")
    worker: str | None = Field(
        default=None, description="`researcher` or `writer`, when a supervisor shares the work."
    )
    calls: list[AgentCall] = Field(description="Its tool calls, which ran at the same time.")


class MessageResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": 12,
                    "role": "assistant",
                    "content": "ACME Corp sells its anvils to blacksmiths [1].",
                    "rewrite": "Who buys ACME Corp's anvils?",
                    "sources": [{"id": 1, **_EXAMPLE_PASSAGE}],
                    "refusal": None,
                    "created_at": "2025-11-01T09:30:04Z",
                }
            ]
        }
    )

    id: int = Field(description="The message's ID; later messages have larger ones.")
    role: Literal["user", "assistant"] = Field(description="Who wrote it.")
    content: str = Field(description="The question, or the answer.")
    rewrite: str | None = Field(
        description="The standalone question a follow-up was rewritten to before searching; "
        "null when it was not rewritten."
    )
    sources: list[SourceResponse] | None = Field(
        description="The passages an answer cites, as they were when it was written."
    )
    steps: list[AgentStep] | None = Field(
        default=None, description="The agent's steps; null when plain RAG answered."
    )
    refusal: str | None = Field(description="Why no answer was written, when none was.")
    approvals: list[ApprovalResponse] = Field(
        default=[], description="What the agent asked approval for while answering, in order."
    )
    created_at: datetime = Field(description="When it was stored.")


# The events of `POST /api/conversations/{id}/ask/stream`, in order: `rewrite` (follow-ups only),
# `retrieval`, `token`s, `answer` or `error`, then `done`.


class RewriteEvent(BaseModel):
    question: str = Field(description="The question as asked.")
    rewritten: str = Field(description="The standalone question searched for.")


class RetrievalEvent(BaseModel):
    passages: list[PassageResponse] = Field(description="Every passage retrieved.")
    gate: Literal["passed", "refused"] = Field(
        description="`refused` when no passage is relevant enough: no tokens follow, and the "
        "answer is a refusal."
    )
    cached: bool = Field(description="True when the answer comes from the answer cache.")


class RouteEvent(BaseModel):
    reason: str = Field(description="Why the agent answers this question.")


class StepEvent(BaseModel):
    step: int = Field(
        description="A model call begins. Any preview text before it was not the answer."
    )
    worker: str | None = Field(
        default=None, description="Who makes it, when a supervisor shares the work."
    )


class ToolCallEvent(BaseModel):
    step: int = Field(description="The step it belongs to.")
    id: str = Field(description="The call's ID.")
    name: str = Field(description="The tool.")
    arguments: dict[str, Any] = Field(description="As the model wrote them.")


class ToolResultEvent(AgentCall):
    step: int = Field(description="The step it belongs to.")


class ApprovalEvent(BaseModel):
    """The run waits for a decision. It takes the place of `answer`."""

    message_id: int = Field(description="The stored message its answer will fill.")
    approval: ApprovalResponse = Field(description="What it asks.")
    rewrite: str | None = Field(description="The standalone question a follow-up became.")
    steps: list[AgentStep] = Field(description="The steps so far.")


class TokenEvent(BaseModel):
    text: str = Field(
        description="Raw model text, a preview: its citations are unchecked until `answer`."
    )


class StreamTimings(Timings):
    first_token: int | None = Field(
        description="Milliseconds from the start of the request (the follow-up rewrite and "
        "the cache lookup included) to the model's first token; null when no token was streamed."
    )


class AnswerEvent(AnswerBody):
    """The checked answer. It replaces the streamed preview (D24)."""

    message_id: int = Field(description="The stored answer's ID in the conversation.")
    refusal: (
        Literal["gate", "model", "no_citations", "step_limit", "token_budget", "timeout"] | None
    ) = Field(
        description="Why no answer was written: the relevance gate, the model found no "
        "evidence, its reply cited nothing it was given, or the agent ran out of steps, tokens "
        "or time."
    )
    timings_ms: StreamTimings = Field(description="Where the time went; zeros for a cache hit.")
    cached: bool = Field(description="True when the answer comes from the answer cache.")
    rewrite: str | None = Field(
        description="The standalone question a follow-up was rewritten to; null otherwise."
    )
    steps: list[AgentStep] | None = Field(
        default=None, description="The agent's steps; null when plain RAG answered."
    )


class ErrorEvent(BaseModel):
    message: str = Field(description="A message that is safe to show to users.")


# The chunking lab (#80). Admin only.

ChunkerName = Literal["window", "semantic"]
ContextualizerName = Literal["none", "header", "llm", "header+llm"]
IndexStatusName = Literal["building", "ready", "retired", "failed"]
SearchModeName = Literal["reranked", "hybrid", "dense", "sparse"]


class CreateIndexRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "chunker": "window",
                    "chunker_params": {"chunk_tokens": 320, "chunk_overlap": 40},
                    "contextualizer": "header+llm",
                    "contextualizer_params": {"max_context_tokens": 80},
                }
            ]
        }
    )

    chunker: ChunkerName = Field(description="How documents are cut into chunks.")
    chunker_params: dict[str, JsonValue] = Field(
        description="The chunker's parameters, checked by the chunker itself (a 422 names what "
        "is wrong). window: `chunk_tokens`, `chunk_overlap`. semantic: `breakpoint` "
        "(percentile or std), `threshold`, `buffer` (0 or 1), `min_tokens`, `max_tokens`."
    )
    contextualizer: ContextualizerName = Field(
        default="header", description="What is prepended to each chunk for indexing."
    )
    contextualizer_params: dict[str, JsonValue] = Field(
        default={},
        description="The contextualizer's parameters: none for none and header; for llm and "
        "header+llm, optionally `max_context_tokens`, `max_document_tokens` and "
        "`requests_per_minute`.",
    )
    name: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9.+_-]{0,62}$")] | None = Field(
        default=None, description="The index's name; derived from its spec when left out."
    )


class IndexBuild(BaseModel):
    seconds: float | None = Field(description="How long the build took; null until it finished.")
    llm_cost_usd: float | None = Field(description="What the LLM contexts cost, in US dollars.")
    llm_input_tokens: int | None = Field(description="Tokens sent to the contextualizing LLM.")
    llm_output_tokens: int | None = Field(description="Tokens the contextualizing LLM wrote.")
    sentences_embedded: int | None = Field(
        description="Sentences the semantic chunker embedded to find its cuts."
    )


class IndexResponse(BaseModel):
    id: int = Field(description="The index's ID.")
    name: str = Field(description="The index's unique name.")
    chunker: str = Field(description="How documents are cut into chunks.")
    chunker_params: dict[str, JsonValue] = Field(description="The chunker's parameters.")
    contextualizer: str = Field(description="What is prepended to each chunk for indexing.")
    contextualizer_params: dict[str, JsonValue] = Field(
        description="The contextualizer's parameters."
    )
    embedder_model: str = Field(description="The model the chunks were embedded with.")
    dimension: int = Field(description="The embedding dimension.")
    status: IndexStatusName = Field(description="Where the index is in its life.")
    is_active: bool = Field(description="True for the index the app searches.")
    generation: int = Field(description="Moves each time the index's chunks are published.")
    chunks: int = Field(description="Chunks the index holds.")
    documents: int = Field(description="Documents the index holds chunks of.")
    missing_documents: int = Field(
        description="Documents the active index holds and this one lacks. Rebuild it to add them."
    )
    created_at: datetime = Field(description="When the index was created.")
    error: str | None = Field(description="Why the build failed; null unless it did.")
    build: IndexBuild = Field(description="What building the index took.")
    job_id: str | None = Field(description="The latest build job's ID; null for none.")


class LabDocument(BaseModel):
    id: str = Field(description="The document's ID.")
    title: str = Field(description="The document's title.")
    collection: str = Field(description="The collection the document belongs to.")


class LabChunkDocument(LabDocument):
    length: int = Field(description="Characters of text, as far as the chunks reach.")


class LabChunk(BaseModel):
    ordinal: int = Field(description="The chunk's position in the document, from 0.")
    text: str = Field(description="The chunk's text, verbatim: what is cited.")
    context: str | None = Field(description="What was prepended for indexing; never cited.")
    section_path: list[str] = Field(description="The headings the chunk sits under.")
    char_start: int = Field(description="Where the chunk starts in the document's text.")
    char_end: int = Field(description="Where the chunk ends in the document's text.")
    token_count: int | None = Field(description="The chunk's tokens; null if not recorded.")
    cut_distance: float | None = Field(
        description="The cosine distance a semantic chunk was cut at; null for window chunks."
    )


class LabChunkStats(BaseModel):
    count: int = Field(description="Chunks of the document in this index.")
    avg_tokens: float | None = Field(description="Mean tokens per chunk; null if not recorded.")
    min_tokens: int | None = Field(description="Fewest tokens in a chunk.")
    max_tokens: int | None = Field(description="Most tokens in a chunk.")


class LabIndexChunks(BaseModel):
    index_id: int = Field(description="The index's ID.")
    name: str = Field(description="The index's name.")
    chunks: list[LabChunk] = Field(description="The document's chunks in this index, in order.")
    stats: LabChunkStats = Field(description="Sizes of those chunks.")


class LabChunksResponse(BaseModel):
    document: LabChunkDocument = Field(description="The document.")
    indexes: list[LabIndexChunks] = Field(description="Its chunks, per index asked for.")


class CompareRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=1000, description="The question to search.")
    index_a: int = Field(description="The first index's ID.")
    index_b: int = Field(description="The second index's ID.")
    as_user: str = Field(description="Search with this user's access, not the admin's.")
    mode: SearchModeName = Field(default="reranked", description="Which retrieval to run.")
    evidence: str | None = Field(
        default=None,
        max_length=500,
        description="A regular expression; passages whose text matches it are marked.",
    )
    filters: AskFilters | None = Field(default=None, description="Limits on what is searched.")
    top_k: int | None = Field(default=None, ge=1, le=50, description="Passages per side.")


class ComparePassage(BaseModel):
    rank: int = Field(description="The passage's rank, from 1.")
    document_id: str = Field(description="The document's ID.")
    title: str = Field(description="The document's title.")
    collection: str = Field(description="The document's collection.")
    section: str | None = Field(description="The heading path, joined; null without headings.")
    char_start: int = Field(description="Where the chunk starts in the document's text.")
    char_end: int = Field(description="Where the chunk ends in the document's text.")
    excerpt: str = Field(description="The chunk's text.")
    dense_rank: int | None = Field(description="Rank in vector search; null if absent.")
    sparse_rank: int | None = Field(description="Rank in BM25; null if absent.")
    rrf_score: float = Field(description="The fused score.")
    rerank_rank: int | None = Field(description="Rank after re-ranking; null if not re-ranked.")
    rerank_score: float | None = Field(description="The re-ranker's score.")
    evidence: bool = Field(description="True when the text matches the evidence pattern.")


class CompareSide(BaseModel):
    index_id: int = Field(description="The index's ID.")
    name: str = Field(description="The index's name.")
    latency_ms: int = Field(description="How long the search took.")
    best_similarity: float | None = Field(
        description="The best dense similarity among the candidates; what the relevance gate "
        "checks."
    )
    evidence_rank: int | None = Field(
        description="The first passage matching the evidence pattern; null if none does."
    )
    passages: list[ComparePassage] = Field(description="The passages, best first.")


class CompareResponse(BaseModel):
    a: CompareSide = Field(description="The first index's ranking.")
    b: CompareSide = Field(description="The second index's ranking.")


# --- Evaluation (M7) --------------------------------------------------------------------------


class EvalGroup(BaseModel):
    collection: str = Field(description="The questions' collection.")
    type: str = Field(description="The question type, such as multi_hop or restricted.")
    questions: int = Field(description="Questions asked.")
    correct: int = Field(description="Questions with the right outcome.")
    refused: int = Field(description="Questions refused, rightly or not.")
    errors: int = Field(description="Questions that failed with an error.")
    context_precision: float | None = Field(
        description="How early the evidence comes in the passages given to the model; null when "
        "the questions have none."
    )
    context_recall: float | None = Field(
        description="Share of the evidence among those passages; null when there is none."
    )


class EvalRunSummary(BaseModel):
    run: str = Field(description="The run's name.")
    started_at: datetime = Field(description="When the run started.")
    index: str | None = Field(description="The index searched; null when not recorded.")
    prompt_version: str = Field(description="The answer prompt's version.")
    model: str = Field(description="The answer model.")
    corpora_version: str | None = Field(description="The corpora version; null when local.")
    asked: int = Field(description="Questions asked.")
    questions: int = Field(description="Questions in the set.")
    correct: int = Field(description="Questions with the right outcome.")
    cost_usd: float | None = Field(description="What the answers cost; null when unknown.")
    judged_claims: int = Field(description="Claims the judge checked.")
    calibrated: bool = Field(description="Whether enough of the judge's claims are hand-labelled.")
    faithfulness: float | None = Field(
        description="Supported claims / claims; null until the judge is calibrated."
    )
    citation_precision: float | None = Field(
        description="Citations that support their claim / citations; null until calibrated."
    )
    groups: list[EvalGroup] = Field(description="Outcomes by collection and question type.")


class EvalResult(BaseModel):
    id: str = Field(description="The question's ID.")
    collection: str = Field(description="The question's collection.")
    type: str = Field(description="The question type.")
    question: str = Field(description="The question.")
    answer: str = Field(description="The answer; empty for a refusal.")
    refusal: str | None = Field(description="Why it was refused; null when answered.")
    error: str | None = Field(description="Why asking failed; null when it did not.")
    correct: bool = Field(description="Whether the outcome is the right one.")
    missing_facts: list[str] = Field(description="Patterns of expected facts not stated.")
    context_recall: float | None = Field(description="Share of the evidence given to the model.")
    suggested_failure: str | None = Field(
        description="Where to start reading a failure; null when nothing is wrong."
    )
    label: str | None = Field(description="The label a person gave the failure; null for none.")


class EvalRunDetail(EvalRunSummary):
    results: list[EvalResult] = Field(description="Every question's outcome.")


class LabelPassage(BaseModel):
    id: int = Field(description="The passage's citation number.")
    title: str = Field(description="The document's title and date.")
    section: str = Field(description="The heading path; empty without headings.")
    text: str = Field(description="The passage's text.")


class JudgeVerdict(BaseModel):
    label: str = Field(description="supported, partial or unsupported.")
    reason: str = Field(description="The judge's reason, in a sentence.")


class LabelClaim(BaseModel):
    run: str = Field(description="The answer run.")
    question_id: str = Field(description="The question's ID.")
    question: str = Field(description="The question.")
    claim: str = Field(description="One claim of its answer.")
    passages: list[LabelPassage] = Field(description="The passages the claim cites.")
    label: str | None = Field(description="Your label; null until you give one.")
    note: str = Field(description="Your note; empty for none.")
    judge: JudgeVerdict | None = Field(description="The judge's verdict; null until labelled.")


class LabelFailure(BaseModel):
    run: str = Field(description="The answer run.")
    question_id: str = Field(description="The question's ID.")
    question: str = Field(description="The question.")
    collection: str = Field(description="The question's collection.")
    type: str = Field(description="The question type.")
    answer: str = Field(description="The answer; empty for a refusal.")
    refusal: str | None = Field(description="Why it was refused; null when answered.")
    missing_facts: list[str] = Field(description="Patterns of expected facts not stated.")
    context_recall: float | None = Field(description="Share of the evidence given to the model.")
    suggested: str = Field(description="Where to start reading: computed, not a verdict.")
    label: str | None = Field(description="Your label; null until you give one.")
    note: str = Field(description="Your note; empty for none.")


class LabelQueue(BaseModel):
    claims: list[LabelClaim] = Field(description="The judge's calibration sample.")
    failures: list[LabelFailure] = Field(description="Failed answers, newest run first.")


class LabelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["claim", "failure"] = Field(description="What is labelled.")
    run: str = Field(max_length=200, description="The answer run.")
    question_id: str = Field(max_length=100, description="The question's ID.")
    claim: str = Field(default="", max_length=5000, description="The claim, for kind claim.")
    label: str = Field(max_length=50, description="The label.")
    note: str = Field(default="", max_length=2000, description="An optional note.")


class PromptVersion(BaseModel):
    version: int = Field(description="The version number.")
    description: str = Field(description="What changed in it, and why.")
    text: str = Field(description="The prompt.")


class PromptFamily(BaseModel):
    name: str = Field(description="The prompt's name.")
    versions: list[PromptVersion] = Field(description="Newest first; the newest is in use.")
