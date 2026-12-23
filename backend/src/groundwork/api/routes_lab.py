"""The chunking lab (#80): build, activate, retire and delete indexes, view a document's chunks
under several, and compare two indexes' rankings for one question.

Admin only: main.py mounts this router behind `require_admin`, so anyone else gets exactly what an
unknown route gives. Compare searches with another user's access, applied inside the retriever as
for that user's own searches.
"""

import asyncio
import hashlib
import json
import re
import shutil
import time
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Response, status
from fastapi import Path as PathParam
from psycopg import AsyncConnection
from psycopg.rows import TupleRow

from groundwork.api.deps import AdminUser, ContainerDep, LabDep
from groundwork.api.routes_ask import to_filters
from groundwork.api.schemas import (
    AskRequest,
    ComparePassage,
    CompareRequest,
    CompareResponse,
    CompareSide,
    CreateIndexRequest,
    ErrorResponse,
    IndexBuild,
    IndexResponse,
    LabChunk,
    LabChunkDocument,
    LabChunksResponse,
    LabChunkStats,
    LabDocument,
    LabIndexChunks,
)
from groundwork.container import bm25_root
from groundwork.domain.models import Access, SearchFilters
from groundwork.ingestion.chunkers import build_chunker
from groundwork.ingestion.contextualizers import check_params
from groundwork.ingestion.pg_jobs import insert_job
from groundwork.lab import LabRetrievers, chunk_stats, find_documents, get_document, index_chunks
from groundwork.retrieval.embedder import Embedder
from groundwork.retrieval.indexes import (
    BUILD_INDEX,
    IndexInfo,
    IndexListing,
    IndexMismatchError,
    IndexSpec,
    IndexStateError,
    activate,
    delete_retired_index,
    ensure_index,
    get_index_by_id,
    get_index_listing,
    latest_build_job,
    latest_build_jobs,
    list_indexes,
    model_slug,
    queue_build,
    retire_index,
)

router = APIRouter(prefix="/lab", tags=["lab"])

IndexId = Annotated[int, PathParam(description="The index's `id`.")]
NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse, "description": "No such index."}
}
CONFLICT: dict[int | str, dict[str, Any]] = {
    409: {"model": ErrorResponse, "description": "The index is not in a state that allows it."}
}


def _float_or_none(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _int_or_none(value: Any) -> int | None:
    return int(value) if isinstance(value, int | float) else None


def _stats_part(stats: Any, key: str) -> dict[str, Any]:
    """One part of `build_stats` (`chunking`, `context`), or {} when it is missing."""
    part = stats.get(key) if isinstance(stats, dict) else None
    return part if isinstance(part, dict) else {}


def build_of(stats: Any) -> IndexBuild:
    """From `indexes.build_stats`: {seconds, chunking: ChunkingCost, context: ContextCost, ...}.
    Anything missing is null."""
    chunking, context = _stats_part(stats, "chunking"), _stats_part(stats, "context")
    return IndexBuild(
        seconds=_float_or_none(stats.get("seconds")) if isinstance(stats, dict) else None,
        llm_cost_usd=_float_or_none(context.get("cost_usd")),
        llm_input_tokens=_int_or_none(context.get("input_tokens")),
        llm_output_tokens=_int_or_none(context.get("output_tokens")),
        sentences_embedded=_int_or_none(chunking.get("sentences_embedded")),
    )


def index_response(listing: IndexListing, job_id: str | None) -> IndexResponse:
    index = listing.index
    return IndexResponse(
        id=index.id,
        name=index.name,
        chunker=index.spec.chunker,
        chunker_params=index.spec.chunker_params,
        contextualizer=index.spec.contextualizer,
        contextualizer_params=index.spec.contextualizer_params,
        embedder_model=index.spec.embedder_model,
        dimension=index.dimension,
        status=index.status,
        is_active=index.is_active,
        generation=index.generation,
        chunks=listing.chunks,
        documents=listing.documents,
        missing_documents=listing.missing_documents,
        created_at=listing.created_at,
        error=index.error,
        build=build_of(index.build_stats),
        job_id=job_id,
    )


async def _responses(lab: LabRetrievers) -> list[IndexResponse]:
    jobs = await latest_build_jobs(lab.pool)
    return [
        index_response(listing, jobs.get(listing.index.id))
        for listing in await list_indexes(lab.pool)
    ]


async def _response(lab: LabRetrievers, index_id: int) -> IndexResponse:
    listing = await get_index_listing(lab.pool, index_id)
    if listing is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such index.")
    return index_response(listing, await latest_build_job(lab.pool, index_id))


async def _index(lab: LabRetrievers, index_id: int) -> IndexInfo:
    index = await get_index_by_id(lab.pool, index_id)
    if index is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such index.")
    return index


@router.get(
    "/indexes",
    summary="List the indexes",
    description="Every index with its parameters, status, size and what its build took.",
)
async def get_indexes(lab: LabDep) -> list[IndexResponse]:
    return await _responses(lab)


def _derived_name(request: CreateIndexRequest, model: str) -> str:
    params = request.chunker_params
    if request.chunker == "window":
        shape = f"window-{params['chunk_tokens']}-o{params['chunk_overlap']}"
    else:
        cut = "p" if params["breakpoint"] == "percentile" else "s"
        shape = (
            f"semantic-{cut}{float(str(params['threshold'])):g}-b{params['buffer']}"
            f"-{params['min_tokens']}-{params['max_tokens']}"
        )
    name = f"{shape}-{request.contextualizer}-{model_slug(model)}"
    if request.contextualizer_params:
        spelled = json.dumps(request.contextualizer_params, sort_keys=True)
        name += "-" + hashlib.sha256(spelled.encode()).hexdigest()[:6]
    return name


def _checked(request: CreateIndexRequest, embedder: Embedder) -> CreateIndexRequest:
    """The request with its parameters as the builders read them, or a 422 with their reason.
    The builders hold every limit: the API checks a spec by building its chunker and checking
    its contextualizer's parameters, as a build would."""
    try:
        chunker = build_chunker(request.chunker, request.chunker_params, embedder=embedder)
        check_params(request.contextualizer, request.contextualizer_params)
    except ValueError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from error
    return request.model_copy(update={"chunker_params": dict(chunker.params)})


@router.post(
    "/indexes",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Build a new index",
    description=(
        "Creates the index, embedded with the configured model, and queues a `build_index` job "
        "that fills it; follow it with the job's `job_id`. The same spec again returns the same "
        "index, and queues its build again only if it failed, its last build job stopped (its "
        "worker died, it failed or it was cancelled), or it lacks documents added since."
    ),
    responses={
        409: {"model": ErrorResponse, "description": "The name is taken by another spec."},
        422: {"model": ErrorResponse, "description": "Unknown or invalid parameters."},
    },
)
async def create_index(body: CreateIndexRequest, lab: LabDep, admin: AdminUser) -> IndexResponse:
    body = _checked(body, lab.embedder)
    model = lab.settings.embedding_model
    spec = IndexSpec(
        name=body.name or _derived_name(body, model),
        chunker=body.chunker,
        chunker_params=dict(body.chunker_params),
        contextualizer=body.contextualizer,
        contextualizer_params=dict(body.contextualizer_params),
        embedder_model=model,
        dimension=lab.dimension,
    )
    try:
        index = await ensure_index(lab.pool, spec)
    except IndexMismatchError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error

    async def enqueue(connection: AsyncConnection[TupleRow]) -> None:
        await insert_job(
            connection, BUILD_INDEX, {"index_id": index.id}, owner_id=admin.user_id, max_attempts=1
        )

    await queue_build(lab.pool, index.id, enqueue)
    return await _response(lab, index.id)


@router.post(
    "/indexes/{index_id}/activate",
    summary="Make an index the one the app searches",
    description=(
        "Every API worker and the ingest worker move to it from their next request or job. "
        "Only a ready index embedded with the configured model, holding every document the "
        "active one does, can be activated, and not while an upload is being indexed."
    ),
    responses=NOT_FOUND | CONFLICT,
)
async def activate_index(index_id: IndexId, lab: LabDep) -> IndexResponse:
    try:
        await activate(lab.pool, index_id, embedder_model=lab.settings.embedding_model)
    except LookupError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such index.") from error
    except IndexStateError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error
    return await _response(lab, index_id)


@router.post(
    "/indexes/{index_id}/retire",
    summary="Retire an index",
    description="It is no longer offered; its chunks stay until it is deleted. Not the active one.",
    responses=NOT_FOUND | CONFLICT,
)
async def retire(index_id: IndexId, lab: LabDep) -> IndexResponse:
    try:
        await retire_index(lab.pool, index_id)
    except LookupError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such index.") from error
    except IndexStateError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error
    return await _response(lab, index_id)


@router.delete(
    "/indexes/{index_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an index",
    description="Drops a retired or failed index's chunks, its HNSW index and its BM25 files.",
    responses=NOT_FOUND | CONFLICT,
)
async def delete_index(index_id: IndexId, lab: LabDep) -> Response:
    try:
        await delete_retired_index(lab.pool, index_id)
    except LookupError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such index.") from error
    except IndexStateError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error
    lab.forget(index_id)
    await asyncio.to_thread(
        shutil.rmtree, bm25_root(lab.settings) / str(index_id), ignore_errors=True
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/documents",
    summary="Find documents for the chunk viewer",
    description="Every document whose title or file name holds `q`, whatever its groups.",
)
async def documents(
    lab: LabDep,
    q: Annotated[str, Query(max_length=200, description="Part of a title or file name.")] = "",
    collection: Annotated[str | None, Query(description="Only this collection.")] = None,
) -> list[LabDocument]:
    found = await find_documents(lab.pool, q, collection)
    return [LabDocument(id=d.doc_id, title=d.title, collection=d.collection) for d in found]


@router.get(
    "/chunks",
    summary="A document's chunks under several indexes",
    description="Each index's chunks of the document, in order, with their contexts and sizes.",
    responses={404: {"model": ErrorResponse, "description": "No such document or index."}},
)
async def chunks(
    lab: LabDep,
    document_id: Annotated[str, Query(description="The document's ID.")],
    index: Annotated[list[int], Query(min_length=1, max_length=4, description="Index IDs.")],
) -> LabChunksResponse:
    found = await get_document(lab.pool, document_id)
    if found is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such document.")
    document, length = found
    sides = []
    for index_id in index:
        info = await _index(lab, index_id)
        items = await index_chunks(lab.pool, info.id, document.doc_id)
        sides.append(
            LabIndexChunks(
                index_id=info.id,
                name=info.name,
                chunks=[
                    LabChunk(
                        ordinal=c.ordinal,
                        text=c.text,
                        context=c.context,
                        section_path=list(c.section_path),
                        char_start=c.char_start,
                        char_end=c.char_end,
                        token_count=c.token_count,
                        cut_distance=c.cut_distance,
                    )
                    for c in items
                ],
                stats=LabChunkStats(**chunk_stats(items)),
            )
        )
    return LabChunksResponse(
        document=LabChunkDocument(
            id=document.doc_id,
            title=document.title,
            collection=document.collection,
            length=length,
        ),
        indexes=sides,
    )


def _evidence(pattern: str | None) -> re.Pattern[str] | None:
    if not pattern:
        return None
    try:
        return re.compile(pattern)
    except re.error as error:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"The evidence pattern is invalid: {error}"
        ) from error


async def _side(
    lab: LabRetrievers,
    index: IndexInfo,
    body: CompareRequest,
    filters: SearchFilters | None,
    evidence: re.Pattern[str] | None,
    access: Access,
) -> CompareSide:
    retriever = lab.retriever(index)
    top_k = body.top_k or lab.settings.top_k
    started = time.perf_counter()
    result = await retriever.retrieve(body.question, top_k, filters, body.mode, access=access)
    latency_ms = round((time.perf_counter() - started) * 1000)
    passages = []
    for rank, passage in enumerate(result.passages, start=1):
        chunk, document = passage.chunk, passage.document
        # As the retrieval eval matches evidence: on the text with its whitespace collapsed.
        matched = evidence is not None and bool(evidence.search(" ".join(chunk.text.split())))
        passages.append(
            ComparePassage(
                rank=rank,
                document_id=document.doc_id,
                title=document.title,
                collection=document.collection_id,
                section=" · ".join(chunk.section_path) or None,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                excerpt=chunk.text,
                dense_rank=passage.dense_rank,
                sparse_rank=passage.sparse_rank,
                rrf_score=passage.rrf_score,
                rerank_rank=passage.rerank_rank,
                rerank_score=passage.rerank_score,
                evidence=matched,
            )
        )
    return CompareSide(
        index_id=index.id,
        name=index.name,
        latency_ms=latency_ms,
        best_similarity=result.best_similarity,
        evidence_rank=next((p.rank for p in passages if p.evidence), None),
        passages=passages,
    )


@router.post(
    "/compare",
    summary="Compare two indexes on one question",
    description=(
        "Runs the question against both indexes with `as_user`'s access, as that user's own "
        "search would, and returns both rankings with each passage's dense, BM25, fused and "
        "re-ranked positions."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "No such index."},
        409: {"model": ErrorResponse, "description": "An index uses another embedding model."},
        422: {"model": ErrorResponse, "description": "Unknown user, or a bad evidence pattern."},
    },
)
async def compare(body: CompareRequest, lab: LabDep, container: ContainerDep) -> CompareResponse:
    user = container.users.get(body.as_user)
    if user is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "No such user.")
    evidence = _evidence(body.evidence)
    indexes = [await _index(lab, body.index_a), await _index(lab, body.index_b)]
    model = lab.settings.embedding_model
    for index in indexes:
        if index.spec.embedder_model != model:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                f"Index {index.name} was embedded with {index.spec.embedder_model}; questions "
                f"are embedded with {model}.",
            )
    filters = to_filters(AskRequest(question=body.question, filters=body.filters))
    a, b = [await _side(lab, index, body, filters, evidence, user.access) for index in indexes]
    return CompareResponse(a=a, b=b)
