"""The MCP server (M9): what each user's token reaches, over HTTP and in process."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest
from db_stack import stack_settings
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from groundwork.config import Settings
from groundwork.container import FixedServices, Services, app_index, service_factory
from groundwork.db.pool import Pool
from groundwork.domain.models import Chunk, DocumentMeta
from groundwork.domain.users import load_users
from groundwork.llm.fake import FakeLLM, as_task
from groundwork.llm.routing import LLMRouter
from groundwork.main import create_app
from groundwork.mcp_server import MCP_PATH, McpTokens, build_server
from groundwork.retrieval.embedder import FakeEmbedder
from groundwork.retrieval.memory_store import MemoryStore, memory_index
from groundwork.retrieval.pgvector_store import PgVectorStore
from groundwork.retrieval.store import ChunkStore

USERS = load_users(Path(__file__).parents[2] / "conf" / "users.yaml")
# Exact text: no trimming and no escaping on the way to the client.
HANDBOOK = "The bonus <policy> & salary review:\n  see  chapter 3."
SALARIES = "Salary bands and bonus salary budget."
VISIBLE = {"alice": {"Handbook"}, "hana": {"Handbook", "Salaries"}}


async def fill(store: ChunkStore) -> None:
    embedder = FakeEmbedder()
    for title, group, text in (
        ("Handbook", "everyone", HANDBOOK),
        ("Salaries", "hr", SALARIES),
    ):
        meta = DocumentMeta(
            title=title,
            collection_id="northwind",
            doc_type="policy",
            doc_date=None,
            filename=f"{title}.md",
            access_groups=(group,),
        )
        chunk = Chunk("x", "x", text, ("Pay",), 3, 0, len(text))
        await store.add(meta, title, [chunk], embedder.embed_documents([text]))
    await store.publish()


async def call(client: Client, tool: str, **arguments: Any) -> Any:
    result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content
    return result.structured_content


async def error(client: Client, tool: str, **arguments: Any) -> str:
    result = await client.call_tool(tool, arguments)
    assert result.is_error
    return str(result.content[0].text)  # type: ignore[union-attr]


async def check_acl(clients: dict[str, Client]) -> None:
    """Every tool, for a user who may read one document and one who may read both."""
    for user, client in clients.items():
        found = await call(client, "search_documents", query="bonus salary budget")
        assert {p["title"] for p in found["passages"]} == VISIBLE[user]
        listed = await call(client, "list_documents")
        assert {d["title"] for d in listed["documents"]} == VISIBLE[user]
        assert listed["total"] == len(VISIBLE[user])

    found = await call(clients["hana"], "search_documents", query="bonus salary budget")
    ids = {p["title"]: p["chunk_id"] for p in found["passages"]}
    secret = await call(clients["hana"], "get_passage", chunk_id=ids["Salaries"])
    assert secret["text"] == SALARIES
    # A passage of a hidden document and one that does not exist give the same error.
    hidden = await error(clients["alice"], "get_passage", chunk_id=ids["Salaries"])
    assert hidden == await error(clients["alice"], "get_passage", chunk_id="999:0")
    open_to_all = await call(clients["alice"], "get_passage", chunk_id=ids["Handbook"])
    assert open_to_all["text"] == HANDBOOK
    assert (open_to_all["section"], open_to_all["page"]) == (["Pay"], 3)


def memory_services(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: ChunkStore, answers: Sequence[Any]
) -> Services:
    settings = stack_settings(tmp_path, "", monkeypatch).model_copy(update={"min_relevance": -1})
    tasks = {"answer": as_task(FakeLLM(list(answers))), "rewrite": as_task(FakeLLM([]))}
    router = LLMRouter(tasks, request_token_budget=10_000)
    return service_factory(settings, FakeEmbedder(), router=router).services(store)


async def test_the_tools_enforce_the_acl_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As over stdio, where one process is one user."""
    store = MemoryStore(memory_index(FakeEmbedder().dimension))
    await fill(store)
    services = FixedServices(
        memory_services(tmp_path, monkeypatch, store, ["The bonus is in chapter 3 [1]."])
    )
    servers = {name: build_server(services, lambda _, u=USERS[name]: u) for name in VISIBLE}  # type: ignore[misc]

    async with Client(servers["alice"]) as alice, Client(servers["hana"]) as hana:
        await check_acl({"alice": alice, "hana": hana})
        tools = {tool.name for tool in (await alice.list_tools()).tools}
        assert tools == {"search_documents", "get_passage", "list_documents", "ask"}
        answer = await call(alice, "ask", question="What about the bonus salary budget?")
        assert answer["answer"] == "The bonus is in chapter 3 [1]."
        assert [s["text"] for s in answer["sources"]] == [HANDBOOK]
        assert "not found" not in await error(alice, "search_documents", query="x")


# Over HTTP


@pytest.fixture
def settings(tmp_path: Path, database_url: str, monkeypatch: pytest.MonkeyPatch) -> Settings:
    return stack_settings(tmp_path, database_url, monkeypatch)


@asynccontextmanager
async def running(settings: Settings, pool: Pool) -> AsyncIterator[Any]:
    """Not a fixture: the MCP session manager must be closed by the task that opened it."""
    store = PgVectorStore(pool, await app_index(pool, settings, FakeEmbedder().dimension))
    await fill(store)
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        yield app


@asynccontextmanager
async def connect(app: Any, token: str) -> AsyncIterator[Client]:
    transport = httpx2.ASGITransport(app=app)
    headers = {"Authorization": f"Bearer {token}"}
    async with (
        httpx2.AsyncClient(transport=transport, headers=headers) as http_client,
        Client(
            streamable_http_client(f"http://any-host{MCP_PATH}", http_client=http_client)
        ) as client,
    ):
        yield client


@pytest.mark.db
async def test_the_bearer_token_decides_whose_documents_are_found(
    settings: Settings, pool: Pool
) -> None:
    tokens = {name: await McpTokens(pool).issue(name) for name in VISIBLE}

    async with (
        running(settings, pool) as app,
        connect(app, tokens["alice"]) as alice,
        connect(app, tokens["hana"]) as hana,
    ):
        await check_acl({"alice": alice, "hana": hana})


@pytest.mark.db
async def test_only_a_current_token_is_let_in(settings: Settings, pool: Pool) -> None:
    old = await McpTokens(pool).issue("alice")
    new = await McpTokens(pool).issue("alice")
    # A user who left conf/users.yaml since.
    gone = await McpTokens(pool).issue("nobody")
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    accept = {"Accept": "application/json, text/event-stream"}

    async with (
        running(settings, pool) as app,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):

        async def status(headers: dict[str, str]) -> int:
            response = await client.post(MCP_PATH, json=body, headers={**accept, **headers})
            return response.status_code

        # X-User is for the browser demo and proves nothing.
        for headers in (
            {},
            {"X-User": "admin"},
            {"Authorization": "Bearer "},
            {"Authorization": f"Bearer {old}"},
            {"Authorization": f"Bearer {gone}"},
            {"Authorization": f"Basic {new}"},
        ):
            assert await status(headers) == 401, headers
        assert await status({"Authorization": f"Bearer {new}"}) == 200
    async with pool.connection() as connection:
        cursor = await connection.execute("SELECT token_sha256 FROM mcp_tokens")
        assert new not in {row[0] for row in await cursor.fetchall()}


async def test_without_a_database_the_mcp_route_is_unavailable(tmp_path: Path) -> None:

    app = create_app(
        Settings(_env_file=None, data_dir=tmp_path),
        store=MemoryStore(memory_index(FakeEmbedder().dimension)),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.post(MCP_PATH, json={})).status_code == 503
