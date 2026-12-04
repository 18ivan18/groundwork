import itertools
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from conftest import recreate

from groundwork.db.pool import Pool
from groundwork.domain.models import UNRESTRICTED, Access, Chunk, Document, SearchFilters
from groundwork.retrieval.embedder import FakeEmbedder
from groundwork.retrieval.indexes import IndexSpec, ensure_index
from groundwork.retrieval.memory_store import MemoryData, MemoryStore, memory_index
from groundwork.retrieval.pgvector_store import PgVectorStore
from groundwork.retrieval.sparse import Positions, SparseCache, SparseIndex
from groundwork.retrieval.store import ChunkStore

DOCUMENT = Document(
    title="Report",
    collection_id="uploads",
    doc_type="10-K",
    doc_date=None,
    metadata={"company": "ACME Corp", "ticker": "ACME"},
    filename="acme.txt",
    doc_id="doc",
    ingested_at=datetime(2025, 1, 1, tzinfo=UTC),
)


def make_passages(*texts: str) -> list[tuple[Chunk, Document]]:
    return [
        (Chunk(f"doc:{i}", "doc", text, (), None, 0, 1), DOCUMENT) for i, text in enumerate(texts)
    ]


CHUNKS = make_passages(
    "ACME sells anvils to coyotes",
    "The warehouse roof leaks in winter",
    "Anvil sales and anvil returns rose",
)


def ids(hits: list[tuple[str, float]]) -> list[str]:
    return [chunk_id for chunk_id, _ in hits]


def test_stemming_matches_word_forms() -> None:
    assert "doc:0" in ids(SparseIndex.build(CHUNKS).search("selling", 5, access=UNRESTRICTED))


def test_best_match_comes_first() -> None:
    assert ids(SparseIndex.build(CHUNKS).search("anvil", 5, access=UNRESTRICTED))[0] == "doc:2"


def test_chunks_without_a_query_term_are_not_returned() -> None:
    assert ids(SparseIndex.build(CHUNKS).search("warehouse", 5, access=UNRESTRICTED)) == ["doc:1"]


def test_query_of_stopwords_returns_nothing() -> None:
    assert SparseIndex.build(CHUNKS).search("the and of", 5, access=UNRESTRICTED) == []


def test_unknown_word_returns_nothing() -> None:
    assert SparseIndex.build(CHUNKS).search("zebra", 5, access=UNRESTRICTED) == []


def test_results_respect_n() -> None:
    assert len(SparseIndex.build(CHUNKS).search("anvil", 1, access=UNRESTRICTED)) == 1


OTHER = replace(DOCUMENT, doc_id="other", collection_id="news", metadata={"ticker": "BETA"})
MIXED = [
    *CHUNKS,
    (Chunk("other:0", "other", "BETA anvil anvil anvil", (), None, 0, 1), OTHER),
]


def test_filters_apply_before_n() -> None:
    """The best match overall is BETA's; filtered to ACME, n=1 still finds ACME's best."""
    index = SparseIndex.build(MIXED)

    assert ids(index.search("anvil", 1, access=UNRESTRICTED)) == ["other:0"]
    assert ids(
        index.search("anvil", 1, SearchFilters(collections=("uploads",)), access=UNRESTRICTED)
    ) == ["doc:2"]
    assert ids(
        index.search("anvil", 5, SearchFilters(metadata={"ticker": "BETA"}), access=UNRESTRICTED)
    ) == ["other:0"]


def test_a_filter_matching_nothing_finds_nothing() -> None:
    index = SparseIndex.build(MIXED)

    assert (
        index.search("anvil", 5, SearchFilters(collections=("nowhere",)), access=UNRESTRICTED) == []
    )


def test_filters_survive_save_and_load(tmp_path: Path) -> None:
    SparseIndex.build(MIXED).save(tmp_path)

    loaded = SparseIndex.load(tmp_path)

    assert ids(
        loaded.search("anvil", 5, SearchFilters(collections=("news",)), access=UNRESTRICTED)
    ) == ["other:0"]


def test_groups_get_one_bit_each_per_build() -> None:
    hr = replace(OTHER, access_groups=("everyone", "hr"))
    positions = Positions.from_passages([CHUNKS[0], (MIXED[3][0], hr)])

    assert positions.group_bit == {"everyone": 0, "hr": 1}
    assert positions.group_bits.tolist() == [0b01, 0b11]


INDEX = memory_index(FakeEmbedder().dimension)


class GenerationStore(MemoryStore):
    """Counts how often BM25 is rebuilt from it."""

    builds = 0

    async def all_passages(self) -> list[tuple[Chunk, Document]]:
        self.builds += 1
        return await super().all_passages()


async def store_with(*texts: str) -> GenerationStore:
    store = GenerationStore(INDEX)
    chunks = [Chunk("x", "x", text, (), None, 0, 1) for text in texts]
    await store.add(DOCUMENT, "hash", chunks, FakeEmbedder().embed_documents(list(texts)))
    return store


async def add_beta(store: MemoryStore) -> None:
    await store.add(OTHER, "beta", [Chunk("x", "x", "BETA anvils", (), None, 0, 1)], [[1.0] * 64])


async def test_the_cache_rebuilds_only_when_the_generation_moves(tmp_path: Path) -> None:
    store = await store_with("ACME sells anvils")
    now = [0.0]
    cache = SparseCache(store, tmp_path, check_seconds=1.0, clock=lambda: now[0])

    first = await cache.current()
    await add_beta(store)
    same = await cache.current()
    await store.publish()
    still_cached = await cache.current()
    now[0] = 2.0
    rebuilt = await cache.current()

    assert same is first and still_cached is first
    assert len(rebuilt) == 2
    assert store.builds == 2


def saved_generations(root: Path) -> list[int]:
    return sorted(int(path.name.split("-")[0]) for path in (root / "1").iterdir())


async def test_a_second_worker_loads_the_saved_generation(tmp_path: Path) -> None:
    store = await store_with("ACME sells anvils")
    await store.publish()
    await SparseCache(store, tmp_path).current()

    loaded = await SparseCache(store, tmp_path).current()

    assert store.builds == 1
    assert ids(loaded.search("anvils", 5, access=UNRESTRICTED)) == ["1:0"]
    assert saved_generations(tmp_path) == [1]


async def publish_document(store: ChunkStore, title: str, text: str) -> None:
    """Store one document and publish it."""
    document = replace(DOCUMENT, title=title)
    chunk = Chunk("x", "x", text, (), None, 0, 1)
    vectors = FakeEmbedder().embed_documents([text])
    await store.add(document, title, [chunk], vectors, publish=True)


def backup_of(data: MemoryData) -> MemoryData:
    return replace(
        data,
        ids=itertools.count(len(data.documents) + 1),
        documents=dict(data.documents),
        chunks=dict(data.chunks),
    )


async def found(store: ChunkStore, root: Path, query: str) -> list[str]:
    """What a worker started now finds through BM25."""
    return ids((await SparseCache(store, root).current()).search(query, 5, access=UNRESTRICTED))


async def test_a_recreated_database_is_not_served_the_old_index(tmp_path: Path) -> None:
    """Both databases reach generation 1 of index 1, and number their first document 1."""
    old, new = GenerationStore(INDEX), GenerationStore(INDEX)
    await publish_document(old, "anvils", "ACME sells anvils")
    assert await found(old, tmp_path, "anvils") == ["1:0"]

    await publish_document(new, "roofs", "The warehouse roof leaks")

    assert await found(new, tmp_path, "anvils") == []
    assert await found(new, tmp_path, "roof") == ["1:0"]


@pytest.mark.db
async def test_a_recreated_postgres_database_is_not_served_the_old_index(
    pool: Pool, tmp_path: Path
) -> None:
    await recreate(pool)
    spec = IndexSpec(name="test", chunker="window", embedder_model="fake", dimension=64)
    old = PgVectorStore(pool, await ensure_index(pool, spec))
    await publish_document(old, "anvils", "ACME sells anvils")
    assert await found(old, tmp_path, "anvils") == ["1:0"]

    await recreate(pool)
    new = PgVectorStore(pool, await ensure_index(pool, spec))
    await publish_document(new, "roofs", "The warehouse roof leaks")

    assert (new.index.id, (await new.publication()).generation) == (old.index.id, 1)
    assert await found(new, tmp_path, "anvils") == []
    assert await found(new, tmp_path, "roof") == ["1:0"]


async def test_a_restored_database_is_not_served_a_later_index(tmp_path: Path) -> None:
    data = MemoryData()
    store = MemoryStore(INDEX, data)
    await publish_document(store, "lease", "The lease ends in May")
    backup = backup_of(data)
    await publish_document(store, "anvils", "ACME sells anvils")
    assert await found(store, tmp_path, "anvils") == ["2:0"]

    restored = MemoryStore(INDEX, backup)
    await publish_document(restored, "roofs", "The warehouse roof leaks")

    assert await found(restored, tmp_path, "anvils") == []
    assert await found(restored, tmp_path, "roof") == ["2:0"]


async def test_unpublished_writes_are_not_saved_under_the_publication_before_them(
    tmp_path: Path,
) -> None:
    """A backup from before an interrupted ingest has the publication BM25 was built under, but
    not the writes it was built from."""
    data = MemoryData()
    store = MemoryStore(INDEX, data)
    await publish_document(store, "lease", "The lease ends in May")
    backup = backup_of(data)
    await add_beta(store)
    assert await found(store, tmp_path, "anvils") == ["2:0"]

    assert await found(MemoryStore(INDEX, backup), tmp_path, "anvils") == []


async def test_a_running_worker_notices_a_restored_database(tmp_path: Path) -> None:
    """The generation it has loaded comes back with other documents."""
    data = MemoryData()
    store = MemoryStore(INDEX, data)
    backup = backup_of(data)
    await publish_document(store, "anvils", "ACME sells anvils")
    cache = SparseCache(store, tmp_path, check_seconds=0)
    assert ids((await cache.current()).search("anvils", 5, access=UNRESTRICTED)) == ["1:0"]

    vars(data).update(vars(backup))
    await publish_document(store, "roofs", "The warehouse roof leaks")

    assert ids((await cache.current()).search("anvils", 5, access=UNRESTRICTED)) == []


async def test_old_generations_are_removed(tmp_path: Path) -> None:
    store = await store_with("ACME sells anvils")
    for _ in range(3):
        await SparseCache(store, tmp_path).current()
        await add_beta(store)
        await store.publish()

    assert saved_generations(tmp_path) == [1, 2]


async def test_indexes_of_recreated_databases_do_not_pile_up(
    tmp_path: Path,
) -> None:
    """Each of them reaches generation 1 again."""
    for _ in range(3):
        store = GenerationStore(INDEX)
        await publish_document(store, "anvils", "ACME sells anvils")
        await SparseCache(store, tmp_path).current()

    assert saved_generations(tmp_path) == [1]


def test_the_chunks_context_is_searchable() -> None:
    """What the index's contextualizer wrote, such as the title and heading header; a chunk
    without a context is searched by its text alone."""
    path = ("Item 1 — Business",)
    with_header = Chunk(
        "doc:0", "doc", "Headcount grew.", path, None, 0, 1, context="Annual report · Item 1"
    )
    bare = Chunk("doc:1", "doc", "Revenue fell.", path, None, 1, 2)
    index = SparseIndex.build([(with_header, DOCUMENT), (bare, DOCUMENT)])

    assert ids(index.search("annual", 5, access=UNRESTRICTED)) == ["doc:0"]
    assert ids(index.search("business", 5, access=UNRESTRICTED)) == []
    assert ids(index.search("revenue", 5, access=UNRESTRICTED)) == ["doc:1"]


def test_empty_index_returns_nothing(tmp_path: Path) -> None:
    index = SparseIndex.build([])
    index.save(tmp_path)

    assert index.search("anvil", 5, access=UNRESTRICTED) == []
    assert SparseIndex.load(tmp_path).search("anvil", 5, access=UNRESTRICTED) == []


def test_save_and_load_keep_results(tmp_path: Path) -> None:
    index = SparseIndex.build(CHUNKS)
    index.save(tmp_path)

    assert SparseIndex.load(tmp_path).search("anvil", 5, access=UNRESTRICTED) == index.search(
        "anvil", 5, access=UNRESTRICTED
    )


HR = replace(DOCUMENT, doc_id="hr", access_groups=("hr",))
FINANCE = replace(DOCUMENT, doc_id="fin", access_groups=("finance", "hr"))
GROUPED = [
    (Chunk("doc:0", "doc", "anvil price list", (), None, 0, 1), DOCUMENT),
    (Chunk("hr:0", "hr", "anvil anvil anvil salaries", (), None, 0, 1), HR),
    (Chunk("fin:0", "fin", "anvil anvil budget", (), None, 0, 1), FINANCE),
]
ALICE = Access.of({"everyone"})
HANA = Access.of({"everyone", "hr"})


def test_the_acl_applies_before_n() -> None:
    """#40. hr's chunk is the best match; alice still gets n results, all of them hers."""
    index = SparseIndex.build(GROUPED)

    assert ids(index.search("anvil", 1, access=UNRESTRICTED)) == ["hr:0"]
    assert ids(index.search("anvil", 1, access=ALICE)) == ["doc:0"]
    assert ids(index.search("anvil", 5, access=ALICE)) == ["doc:0"]


def test_any_shared_group_is_enough() -> None:
    index = SparseIndex.build(GROUPED)

    assert set(ids(index.search("anvil", 5, access=HANA))) == {"doc:0", "hr:0", "fin:0"}
    assert ids(index.search("anvil", 5, access=Access.of({"finance"}))) == ["fin:0"]


def test_a_group_no_document_has_reads_nothing() -> None:
    index = SparseIndex.build(GROUPED)

    assert index.search("anvil", 5, access=Access.of({"legal"})) == []
    assert index.search("anvil", 5, access=Access.of(set())) == []


def test_the_acl_and_filters_combine(tmp_path: Path) -> None:
    SparseIndex.build(GROUPED).save(tmp_path)
    loaded = SparseIndex.load(tmp_path)

    found = loaded.search("anvil", 5, SearchFilters(collections=("uploads",)), access=HANA)

    assert set(ids(found)) == {"doc:0", "hr:0", "fin:0"}
    assert loaded.search("anvil", 5, SearchFilters(collections=("news",)), access=HANA) == []
