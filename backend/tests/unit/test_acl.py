"""The ACL test matrix (#47): no user ever receives a chunk from a document outside their groups,
through any retrieval mode, on either store, or through the API.

Three documents share the query's words. The restricted ones score higher, and the scripted
re-ranker prefers them too, so a leak anywhere would put them at the top.
"""

import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import get_args

import httpx
import pytest
from conftest import empty_database
from fastapi.testclient import TestClient

from groundwork.agent.tools import Toolbox
from groundwork.api.deps import get_qa_service, get_rewriter
from groundwork.config import Settings
from groundwork.db.pool import Pool
from groundwork.domain.models import Access, Chunk, DocumentMeta, DocumentQuery
from groundwork.domain.users import load_users
from groundwork.llm.base import ToolUseBlock
from groundwork.llm.fake import FakeLLM, as_task
from groundwork.main import create_app
from groundwork.prompts.loader import load_prompt
from groundwork.qa.cache import AnswerCache
from groundwork.qa.conversations import ConversationStore
from groundwork.qa.rewrite import QueryRewriter
from groundwork.qa.service import QAService
from groundwork.retrieval.embedder import FakeEmbedder
from groundwork.retrieval.hybrid import HybridRetriever, SearchMode
from groundwork.retrieval.indexes import IndexSpec, ensure_index
from groundwork.retrieval.memory_store import MemoryStore, memory_index
from groundwork.retrieval.pgvector_store import PgVectorStore
from groundwork.retrieval.sparse import FixedSparse, build_sparse
from groundwork.retrieval.store import ChunkStore

USERS = load_users(Path(__file__).parents[2] / "conf" / "users.yaml")
QUERY = "bonus salary budget for 2026"
FAKE_DIMENSION = FakeEmbedder().dimension

DOCUMENTS = {
    "handbook": (("everyone",), ["The 2026 handbook mentions a bonus and the salary review."]),
    "salaries": (("hr",), ["Salary bands 2026: bonus salary salary budget.", "Salary review."]),
    "budget": (("finance",), ["Budget 2026: bonus budget budget salary costs."]),
    "pay-slip": (("private:filip",), ["Filip's pay slip: Salary and bonus, Budget 2026."]),
}
# What each demo user may read, from conf/users.yaml.
VISIBLE = {
    "alice": {"handbook"},
    "hana": {"handbook", "salaries"},
    "filip": {"handbook", "budget", "pay-slip"},
    # Admin reads everything, private uploads included.
    "admin": {"handbook", "salaries", "budget", "pay-slip"},
}


class PreferRestricted:
    """A re-ranker that scores restricted text highest, so it would surface any leak."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [p.count("Salary") + p.count("Budget") * 1.0 for p in passages]


@dataclass(frozen=True)
class Library:
    store: ChunkStore
    retriever: HybridRetriever


async def fill(store: ChunkStore) -> Library:
    embedder = FakeEmbedder()
    for title, (groups, texts) in DOCUMENTS.items():
        meta = DocumentMeta(
            title=title,
            collection_id="northwind",
            doc_type="policy",
            doc_date=None,
            filename=f"{title}.md",
            access_groups=groups,
        )
        chunks = [Chunk("x", "x", text, (), None, 0, len(text)) for text in texts]
        await store.add(meta, title, chunks, embedder.embed_documents(texts))
    sparse = FixedSparse(await build_sparse(store))
    retriever = HybridRetriever(
        embedder, store, sparse, candidates=20, rrf_k=60, reranker=PreferRestricted()
    )
    return Library(store, retriever)


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.db)])
async def library(request: pytest.FixtureRequest) -> AsyncIterator[Library]:
    dimension = FakeEmbedder().dimension
    if request.param == "memory":
        yield await fill(MemoryStore(memory_index(dimension)))
        return
    async with empty_database(request.getfixturevalue("database_url")) as pool:
        spec = IndexSpec(name="acl", chunker="window", embedder_model="fake", dimension=dimension)
        yield await fill(PgVectorStore(pool, await ensure_index(pool, spec)))


def access(user: str) -> Access:
    return USERS[user].access


@pytest.mark.parametrize("mode", get_args(SearchMode))
@pytest.mark.parametrize("user", sorted(VISIBLE))
async def test_search_returns_exactly_what_the_user_may_read(
    library: Library, user: str, mode: SearchMode
) -> None:
    passages = await library.retriever.search(QUERY, 20, mode=mode, access=access(user))

    # Every chunk the user may read, and nothing else: a restrictive ACL still fills n.
    assert {p.document.title for p in passages} == VISIBLE[user]


@pytest.mark.parametrize("mode", get_args(SearchMode))
@pytest.mark.parametrize("user", sorted(VISIBLE))
async def test_each_retriever_applies_the_acl_before_its_top_n(
    library: Library, user: str, mode: SearchMode
) -> None:
    """With n=1 the best match overall is restricted. A retriever that left the ACL to the fetch
    by id would return nothing here, though nothing would leak."""
    [passage] = await library.retriever.search(QUERY, 1, mode=mode, access=access(user))

    assert passage.document.title in VISIBLE[user]


async def test_fetching_by_id_checks_the_acl_again(library: Library) -> None:
    every = {chunk.chunk_id: document for chunk, document in await library.store.all_passages()}

    fetched = await library.store.get(list(every), access=access("alice"))

    assert {document.title for _, document in fetched.values()} == {"handbook"}


@pytest.mark.parametrize("user", sorted(VISIBLE))
async def test_the_document_list_shows_what_the_user_may_read(library: Library, user: str) -> None:
    listed = await library.store.documents(access=access(user))

    assert {document.title for document, _ in listed} == VISIBLE[user]


@pytest.mark.parametrize("user", sorted(VISIBLE))
async def test_the_library_filters_offer_only_what_the_user_may_read(
    library: Library, user: str
) -> None:
    """The facets name the groups of the documents the user may read, and no others: alice
    never learns that `hr` or `finance` documents exist."""
    facets = await library.store.library_facets(access=access(user))
    readable = {group for title in VISIBLE[user] for group in DOCUMENTS[title][0]}

    assert set(facets.access_groups) == readable


@pytest.mark.parametrize("user", sorted(VISIBLE))
async def test_a_library_filter_never_reaches_past_the_acl(library: Library, user: str) -> None:
    page, total = await library.store.library_page(
        DocumentQuery(access_groups=("hr", "finance", "private:filip")), access=access(user)
    )

    assert {document.title for document, _ in page} == VISIBLE[user] - {"handbook"}
    assert total == len(VISIBLE[user] - {"handbook"})


@pytest.mark.parametrize("user", sorted(VISIBLE))
def test_the_api_answers_from_what_the_user_may_read(
    library: Library, tmp_path: Path, user: str
) -> None:
    app = create_app(Settings(_env_file=None, data_dir=tmp_path), store=library.store)
    service = QAService(
        library.retriever,
        as_task(FakeLLM(["See [1] and [2]."])),
        load_prompt("answer"),
        top_k=6,
        min_relevance=0.0,
        max_tokens=50,
    )
    app.dependency_overrides[get_qa_service] = lambda: service
    client = TestClient(app, headers={"X-User": user})

    body = client.post("/api/ask", json={"question": QUERY}).json()
    listed = client.get("/api/documents").json()
    facets = client.get("/api/library/facets").json()

    assert {p["title"] for p in body["retrieved"]} == VISIBLE[user]
    assert {s["title"] for s in body["sources"]} <= VISIBLE[user]
    assert {d["title"] for d in listed} == VISIBLE[user]
    assert set(facets["access_groups"]) == {
        group for title in VISIBLE[user] for group in DOCUMENTS[title][0]
    }


@pytest.mark.db
@pytest.mark.parametrize("user", sorted(VISIBLE))
async def test_the_stream_answers_from_what_the_user_may_read(
    pool: Pool, tmp_path: Path, user: str
) -> None:
    """The streamed answer (#67), its passages, its sources and its stored copy, through the
    rewrite of a follow-up too."""
    spec = IndexSpec(name="acl", chunker="window", embedder_model="fake", dimension=FAKE_DIMENSION)
    library = await fill(PgVectorStore(pool, await ensure_index(pool, spec)))
    app = create_app(Settings(_env_file=None, data_dir=tmp_path), store=library.store)
    app.state.container = replace(
        app.state.container, conversations=ConversationStore(pool), answer_cache=AnswerCache(pool)
    )
    service = QAService(
        library.retriever,
        as_task(FakeLLM(["See [1] and [2].", "Again [1] and [2]."])),
        load_prompt("answer"),
        top_k=6,
        min_relevance=0.0,
        max_tokens=50,
    )
    rewriter = QueryRewriter(
        as_task(FakeLLM([json.dumps({"question": QUERY})]), "rewrite"),
        load_prompt("rewrite"),
        max_tokens=50,
    )
    app.dependency_overrides[get_qa_service] = lambda: service
    app.dependency_overrides[get_rewriter] = lambda: rewriter
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers={"X-User": user}
    ) as client:
        conversation = (await client.post("/api/conversations")).json()["id"]
        path = f"/api/conversations/{conversation}/ask/stream"
        first = (await client.post(path, json={"question": QUERY})).text
        follow_up = (await client.post(path, json={"question": "And those?"})).text
        stored = (await client.get(f"/api/conversations/{conversation}/messages")).json()

    for body in (first, follow_up):
        events = {
            line.removeprefix("event: "): json.loads(data.removeprefix("data: "))
            for line, data in (block.split("\n") for block in body.strip().split("\n\n"))
        }
        assert {p["title"] for p in events["retrieval"]["passages"]} == VISIBLE[user]
        assert {p["title"] for p in events["answer"]["retrieved"]} == VISIBLE[user]
        assert {s["title"] for s in events["answer"]["sources"]} <= VISIBLE[user]
    assert {s["title"] for m in stored for s in m["sources"] or []} <= VISIBLE[user]


@pytest.mark.parametrize("user", sorted(VISIBLE))
async def test_the_agent_s_tools_return_only_what_the_user_may_read(
    library: Library, user: str
) -> None:
    """Every tool that reads documents (M8), asked for each document by id as well as by search. A
    restricted document gives word for word what a missing one does."""
    tools = Toolbox(library.retriever, library.store, access=access(user))
    titles = {c.chunk_id: d.title for c, d in await library.store.all_passages()}
    documents = {chunk_id.split(":")[0]: title for chunk_id, title in titles.items()}

    async def call(name: str, **arguments: object) -> tuple[bool, str]:
        [result] = await tools.run([ToolUseBlock("a", name, arguments)])
        return result.ok, result.content

    missing_passage = await call("get_passage", chunk_id="999999:0")
    missing_document = await call("get_document_outline", document_id="999999")

    for chunk_id, title in titles.items():
        found = await call("get_passage", chunk_id=chunk_id)
        assert found[0] if title in VISIBLE[user] else found == missing_passage
    for document_id, title in documents.items():
        found = await call("get_document_outline", document_id=document_id)
        assert found[0] if title in VISIBLE[user] else found == missing_document
    _, listed = await call("list_documents")
    assert {title for title in DOCUMENTS if title in listed} == VISIBLE[user]
    for k in (1, 8):
        assert (await call("search_docs", query=QUERY, k=k))[0]

    # Whatever was asked, the run's evidence, and so its sources, is the user's own.
    assert {p.document.title for p in tools.state.evidence.passages} == VISIBLE[user]
