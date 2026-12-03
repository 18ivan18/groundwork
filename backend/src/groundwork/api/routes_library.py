"""What the library's filters offer: the values its documents have, and the collections."""

from fastapi import APIRouter

from groundwork.api.deps import CurrentUser, LibraryDep
from groundwork.api.schemas import CollectionResponse, LibraryFacetsResponse

router = APIRouter(tags=["documents"])


@router.get(
    "/library/facets",
    summary="The values the library's filters offer",
    description=(
        "The collections, types, formats, access groups and owners of the documents the user "
        "may read, each sorted. A value that only documents the user can't read have is not "
        "listed, so it says nothing about them."
    ),
)
async def library_facets(library: LibraryDep, user: CurrentUser) -> LibraryFacetsResponse:
    facets = await library.facets(user)
    return LibraryFacetsResponse(
        collections=facets.collections,
        doc_types=facets.doc_types,
        formats=facets.formats,
        access_groups=facets.access_groups,
        owners=facets.owners,
    )


@router.get(
    "/collections",
    summary="List the collections",
    description=(
        "Every collection, by id, whether or not the user may read any of its documents: a "
        "collection's name is not a document. Protected ones hold the corpora, which change "
        "only through the corpora."
    ),
)
async def list_collections(library: LibraryDep) -> list[CollectionResponse]:
    return [
        CollectionResponse(
            id=collection.id,
            name=collection.name,
            description=collection.description,
            protected=collection.protected,
        )
        for collection in await library.collections()
    ]
