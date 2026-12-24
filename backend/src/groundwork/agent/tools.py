"""The agent's tools. Each has a Pydantic input model, which writes its JSON schema and checks its
arguments, and each reads only what the requesting user may read: every call below goes through a
store or retriever method that takes the user's `Access`.

A tool never raises. Bad arguments, nothing found and unexpected failures go back to the model as
results it can act on. A document the user may not read gives the same result as a missing one.
"""

import asyncio
import html
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from groundwork.agent.calculator import CalculationError, calculate
from groundwork.agent.evidence import Evidence
from groundwork.domain.models import Access, ScoredPassage, SearchFilters
from groundwork.llm.base import ToolSpec, ToolUseBlock
from groundwork.observability.tracing import set_attributes, span
from groundwork.qa.prompt import format_passage
from groundwork.retrieval.hybrid import Retriever
from groundwork.retrieval.store import ChunkStore, matches

logger = logging.getLogger(__name__)

# Passages per search: several searches share one request's context.
DEFAULT_K = 4
MAX_K = 8
MAX_LISTED = 40
MAX_HEADINGS = 80
# Calls run in one step. Each search runs the re-ranker, so one reply could ask for minutes of work.
MAX_CALLS = 6


TOO_MANY_CALLS = (
    f"Not run: only the first {MAX_CALLS} calls of a step are. Call it again if you still need it."
)


class ToolError(Exception):
    """A result that tells the model what went wrong. The message is written here."""


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SearchDocs(_Input):
    """Search the documents. Returns the best passages, numbered for citing. Search for one thing
    at a time: to compare two things, call this twice in the same step."""

    query: str = Field(min_length=2, max_length=500, description="What to find, in plain words.")
    collections: list[str] | None = Field(
        default=None, description="Only these collections, by name. Leave out to search all."
    )
    date_from: date | None = Field(
        default=None, description="Only documents dated on or after this day, as YYYY-MM-DD."
    )
    date_to: date | None = Field(
        default=None, description="Only documents dated on or before this day, as YYYY-MM-DD."
    )
    k: int | None = Field(
        default=None,
        ge=1,
        le=MAX_K,
        description=f"How many passages, 1 to {MAX_K}. Default {DEFAULT_K}.",
    )


class GetPassage(_Input):
    """Read one passage in full by its chunk_id: a neighbour of one found (ids count up within a
    document, such as 12:7 after 12:6), or one from a document's outline."""

    chunk_id: str = Field(max_length=40, description="Such as 12:7.")


class GetDocumentOutline(_Input):
    """List a document's headings in order, each with the chunk_id where it starts."""

    document_id: str = Field(max_length=20, description="The document_id of a passage or list.")


class ListDocuments(_Input):
    """List the documents that can be searched: id, title, date and collection. Not citable."""

    collection: str | None = Field(default=None, max_length=100, description="Only this one.")


class Calculate(_Input):
    """Work out an arithmetic expression. Use it for every sum, difference or percentage."""

    expression: str = Field(max_length=200, description="Such as (150 - 120) / 120 * 100.")


class CreateTicket(_Input):
    """Draft a ticket, only when the user asks for one. Nothing is created: the user sees the
    draft."""

    title: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=3, max_length=4000)
    priority: Literal["low", "normal", "high"] = "normal"


@dataclass(frozen=True)
class ToolOutput:
    """What a handler found, before its passages are numbered."""

    text: str = ""
    passages: tuple[ScoredPassage, ...] = ()
    # For people: one line for the chat's step list.
    summary: str = ""
    draft: dict[str, str] | None = None


@dataclass(frozen=True)
class ToolResult:
    """One call's result: `content` for the model, the rest for the chat and the trace."""

    call: ToolUseBlock
    content: str
    ok: bool
    summary: str
    duration_ms: int
    draft: dict[str, str] | None = None


@dataclass
class RunState:
    """What code, not the transcript, remembers of a run."""

    evidence: Evidence = field(default_factory=Evidence)
    figures: list[str] = field(default_factory=list)
    drafts: list[dict[str, str]] = field(default_factory=list)
    listed: bool = False

    @property
    def uncited_allowed(self) -> bool:
        """A reply about a draft, or a list of documents, has no passage to cite. Once a tool
        has returned passages, only a draft excuses a reply that cites none of them."""
        return bool(self.drafts) or (self.listed and not self.evidence.passages)


def _problems(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}"
        for e in error.errors(include_input=False, include_url=False)
    )


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


class Toolbox:
    """The tools of one run, bound to its user. `filters` are the ones the user chose in the
    chat: a search may narrow them and never widen them, and a document outside them is missing to
    every other tool too."""

    def __init__(
        self,
        retriever: Retriever,
        store: ChunkStore,
        *,
        access: Access,
        filters: SearchFilters | None = None,
    ) -> None:
        self._retriever = retriever
        self._store = store
        self._access = access
        self._filters = filters or SearchFilters()
        self.state = RunState()
        self._tools: dict[str, tuple[type[_Input], Callable[[Any], Awaitable[ToolOutput]]]] = {
            "search_docs": (SearchDocs, self._search_docs),
            "get_passage": (GetPassage, self._get_passage),
            "get_document_outline": (GetDocumentOutline, self._get_document_outline),
            "list_documents": (ListDocuments, self._list_documents),
            "calculate": (Calculate, self._calculate),
            "create_ticket": (CreateTicket, self._create_ticket),
        }

    @property
    def specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(name, " ".join((model.__doc__ or "").split()), _schema(model))
            for name, (model, _) in self._tools.items()
        ]

    async def run(self, calls: Sequence[ToolUseBlock]) -> list[ToolResult]:
        """The first MAX_CALLS calls at once, their results in the calls' order; the others get an
        error. Passages are numbered after all have returned, so the numbers don't depend on which
        search was faster."""
        finished: list[tuple[ToolOutput | ToolError, int]] = [
            *await asyncio.gather(*(self._call(call) for call in calls[:MAX_CALLS])),
            *((ToolError(TOO_MANY_CALLS), 0) for _ in calls[MAX_CALLS:]),
        ]
        return [
            self._record(call, output, ms)
            for call, (output, ms) in zip(calls, finished, strict=True)
        ]

    async def _call(self, call: ToolUseBlock) -> tuple[ToolOutput | ToolError, int]:
        started = time.perf_counter()
        output: ToolOutput | ToolError
        with span("agent.tool", tool=call.name) as current:
            try:
                output = await self._dispatch(call)
            except ToolError as error:
                output = error
            except Exception:
                logger.exception("The agent's tool %s failed", call.name)
                output = ToolError("The tool failed. Try something else.")
            set_attributes(current, ok=isinstance(output, ToolOutput))
        return output, round((time.perf_counter() - started) * 1000)

    async def _dispatch(self, call: ToolUseBlock) -> ToolOutput:
        if call.name not in self._tools:
            raise ToolError(f"There is no such tool. The tools are {', '.join(self._tools)}.")
        model, handler = self._tools[call.name]
        try:
            arguments = model.model_validate(dict(call.input))
        except ValidationError as error:
            raise ToolError(f"Bad arguments: {_problems(error)}.") from error
        return await handler(arguments)

    def _record(self, call: ToolUseBlock, output: ToolOutput | ToolError, ms: int) -> ToolResult:
        if isinstance(output, ToolError):
            return ToolResult(call, str(output), ok=False, summary=str(output), duration_ms=ms)
        numbers = [self.state.evidence.add(passage) for passage in output.passages]
        blocks = [
            format_passage(number, passage, ids=True)
            for number, passage in zip(numbers, output.passages, strict=True)
        ]
        summary = output.summary
        if numbers:
            summary = f"{summary}: evidence {', '.join(f'[{n}]' for n in numbers)}"
        if call.name == "calculate":
            self.state.figures.append(output.text)
        if call.name == "list_documents":
            self.state.listed = True
        if output.draft is not None:
            self.state.drafts.append(output.draft)
        content = "\n\n".join([*([output.text] if output.text else []), *blocks])
        return ToolResult(
            call, content, ok=True, summary=summary, duration_ms=ms, draft=output.draft
        )

    # The tools

    def _narrowed(self, args: SearchDocs) -> SearchFilters:
        chosen = self._filters
        collections = chosen.collections
        if args.collections:
            wanted = tuple(args.collections)
            if chosen.collections:
                wanted = tuple(c for c in wanted if c in chosen.collections)
                if not wanted:
                    raise ToolError(
                        f"The user limited this chat to {', '.join(chosen.collections)}."
                    )
            collections = wanted
        starts = [d for d in (chosen.date_from, args.date_from) if d is not None]
        ends = [d for d in (chosen.date_to, args.date_to) if d is not None]
        return SearchFilters(
            collections=collections,
            doc_types=chosen.doc_types,
            date_from=max(starts, default=None),
            date_to=min(ends, default=None),
            metadata=chosen.metadata,
        )

    async def _search_docs(self, args: SearchDocs) -> ToolOutput:
        result = await self._retriever.retrieve(
            args.query, args.k or DEFAULT_K, self._narrowed(args), access=self._access
        )
        if not result.passages:
            raise ToolError(
                "No passages found. Try other words, or fewer filters: undated documents never "
                "match a date."
            )
        found = tuple(result.passages)
        return ToolOutput(passages=found, summary=_plural(len(found), "passage"))

    async def _get_passage(self, args: GetPassage) -> ToolOutput:
        found = None
        document_id, _, ordinal = args.chunk_id.partition(":")
        # The store parses the id, and Postgres refuses numbers past its types' range.
        if _is_id(document_id) and _is_id(ordinal):
            stored = await self._store.get([args.chunk_id], access=self._access)
            found = stored.get(args.chunk_id)
        if found is None or not matches(found[1], self._filters):
            raise ToolError("There is no such passage.")
        chunk, document = found
        passage = ScoredPassage(
            chunk=chunk,
            document=document,
            dense_rank=None,
            sparse_rank=None,
            rrf_score=0.0,
            dense_similarity=None,
        )
        return ToolOutput(passages=(passage,), summary="1 passage")

    async def _get_document_outline(self, args: GetDocumentOutline) -> ToolOutput:
        found = None
        if _is_id(args.document_id):
            found = await self._store.document(args.document_id, access=self._access)
        if found is None or not matches(found[0], self._filters):
            raise ToolError("There is no such document.")
        document, count = found
        lines: list[str] = []
        previous: tuple[str, ...] | None = None
        for ordinal, section in await self._store.sections(document.doc_id, access=self._access):
            if section != previous:
                heading = html.escape(" > ".join(section)) or "(no heading)"
                lines.append(f"{document.doc_id}:{ordinal} {heading}")
                previous = section
        shown = lines[:MAX_HEADINGS]
        if len(lines) > len(shown):
            shown.append(f"({len(lines) - len(shown)} more headings not shown)")
        title = html.escape(document.title)
        return ToolOutput(
            "\n".join([f"{title}: passages 0 to {count - 1}", *shown]),
            summary=f"{document.title}: {_plural(len(lines), 'heading')}",
        )

    async def _list_documents(self, args: ListDocuments) -> ToolOutput:
        listed = [
            document
            for document, _ in await self._store.documents(access=self._access)
            if (not args.collection or document.collection_id == args.collection)
            and matches(document, self._filters)
        ]
        if not listed:
            raise ToolError("No documents found.")
        lines = [
            f"{d.doc_id} {html.escape(d.title)} ({d.collection_id}, {d.doc_date or 'undated'})"
            for d in listed[:MAX_LISTED]
        ]
        if len(listed) > MAX_LISTED:
            lines.append(f"({len(listed) - MAX_LISTED} more not shown: search_docs finds them)")
        summary = _plural(len(listed), "document")
        return ToolOutput("\n".join([f"{summary}:", *lines]), summary=summary)

    async def _calculate(self, args: Calculate) -> ToolOutput:
        try:
            line = f"{args.expression} = {calculate(args.expression)}"
        except CalculationError as error:
            raise ToolError(str(error)) from error
        return ToolOutput(line, summary=line)

    async def _create_ticket(self, args: CreateTicket) -> ToolOutput:
        """Only a draft (M8): creating it needs a person's approval, which comes with M9."""
        return ToolOutput(
            "Drafted. Nothing has been created: tell the user it is a draft for them to review.",
            summary=f"Draft: {args.title}",
            draft=args.model_dump(),
        )


def _is_id(value: str) -> bool:
    return value.isascii() and value.isdigit() and len(value) <= 9


def _schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    # The docstring is the tool's description already.
    schema.pop("description", None)
    schema.pop("title", None)
    # Limits stay out: some providers check them and fail the whole request, where our own
    # validation gives the model an error it can read and correct. Descriptions state them.
    schema.pop("additionalProperties", None)
    for field_schema in schema["properties"].values():
        for part in (field_schema, *field_schema.get("anyOf", ())):
            for limit in ("minimum", "maximum", "minLength", "maxLength", "format"):
                part.pop(limit, None)
    return schema
