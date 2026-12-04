"""Health endpoint."""

from fastapi import APIRouter, Request

from groundwork.api.deps import ContainerDep, OptionalUser, StoreDep
from groundwork.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    summary="Check the service and count what is indexed",
    description=(
        "Answers once startup has finished, so it also serves as the Docker healthcheck. The "
        "counts cover every document, so only an admin (by `X-User`) gets them (rule 8)."
    ),
)
async def health(
    request: Request, container: ContainerDep, store: StoreDep, user: OptionalUser
) -> HealthResponse:
    admin = user is not None and user.is_admin
    return HealthResponse(
        status="ok",
        llm_model=getattr(request.app.state, "llm_model", None),
        embedder=container.settings.embedding_model,
        documents=await store.count_documents() if admin else None,
        chunks=await store.count_chunks() if admin else None,
        active_index=store.index.name,
    )
