import math
import sys
from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from groundwork.config import Settings
from groundwork.container import query_embedder
from groundwork.retrieval.embedder import (
    CachingEmbedder,
    FakeEmbedder,
    QueryEmbeddingCache,
    SentenceTransformerEmbedder,
)


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_fake_embedder_is_deterministic_and_normalized() -> None:
    embedder = FakeEmbedder()

    vector = embedder.embed_query("ACME sells anvils")

    assert vector == FakeEmbedder().embed_documents(["ACME sells anvils"])[0]
    assert len(vector) == embedder.dimension
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0)


def test_fake_embedder_scores_shared_words_higher() -> None:
    embedder = FakeEmbedder()
    query = embedder.embed_query("anvil revenue")

    related = embedder.embed_query("revenue from anvil sales")
    unrelated = embedder.embed_query("the warehouse roof leaks")

    assert cosine(query, related) > cosine(query, unrelated)


def test_fake_embedder_handles_empty_text() -> None:
    assert FakeEmbedder(dimension=4).embed_query("") == [0.0] * 4


def test_sentence_transformers_explains_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    # None in sys.modules makes the import fail, as it does when the extra is not installed.
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    with pytest.raises(ImportError, match="uv sync --extra sentence-transformers"):
        SentenceTransformerEmbedder("any-model", "cpu")


class CountingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__(dimension=8)
        self.queries: list[str] = []
        self.documents: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return super().embed_query(text)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents.extend(texts)
        return super().embed_documents(texts)


def test_a_repeated_query_is_embedded_once() -> None:
    inner = CountingEmbedder()
    embedder = CachingEmbedder(inner, "model-a", QueryEmbeddingCache(max_size=4))

    first = embedder.embed_query("travel allowance")
    second = embedder.embed_query("travel allowance")

    assert first == second == FakeEmbedder(dimension=8).embed_query("travel allowance")
    assert inner.queries == ["travel allowance"]


def test_another_text_or_model_misses() -> None:
    cache = QueryEmbeddingCache(max_size=4)
    inner_a, inner_b = CountingEmbedder(), CountingEmbedder()
    model_a = CachingEmbedder(inner_a, "model-a", cache)
    model_b = CachingEmbedder(inner_b, "model-b", cache)

    model_a.embed_query("travel allowance")
    model_a.embed_query("meal allowance")
    model_b.embed_query("travel allowance")

    assert inner_a.queries == ["travel allowance", "meal allowance"]
    assert inner_b.queries == ["travel allowance"]


def test_the_least_recently_used_query_is_evicted_at_the_bound() -> None:
    inner = CountingEmbedder()
    embedder = CachingEmbedder(inner, "model-a", QueryEmbeddingCache(max_size=2))

    embedder.embed_query("one")
    embedder.embed_query("two")
    embedder.embed_query("one")  # now "two" is the least recently used
    embedder.embed_query("three")  # evicts "two"
    embedder.embed_query("one")
    embedder.embed_query("two")

    assert inner.queries == ["one", "two", "three", "two"]


def test_a_caller_changing_its_vector_does_not_change_the_cache() -> None:
    embedder = CachingEmbedder(CountingEmbedder(), "model-a", QueryEmbeddingCache(max_size=2))

    embedder.embed_query("one").append(99.0)

    assert len(embedder.embed_query("one")) == 8


def test_documents_and_counts_pass_through_uncached() -> None:
    inner = CountingEmbedder()
    embedder = CachingEmbedder(inner, "model-a", QueryEmbeddingCache(max_size=2))

    embedder.embed_documents(["a b", "c"])
    embedder.embed_documents(["a b"])

    assert inner.documents == ["a b", "c", "a b"]
    assert embedder.count("a b c") == 3
    assert embedder.dimension == 8


def test_the_cache_needs_room_for_one_entry() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        QueryEmbeddingCache(max_size=0)


def test_the_apps_query_embedder_caches_up_to_the_configured_size() -> None:
    inner = CountingEmbedder()
    embedder = query_embedder(Settings(query_embedding_cache_size=1), inner)

    for text in ["one", "one", "two", "one"]:
        embedder.embed_query(text)

    assert inner.queries == ["one", "two", "one"]


def test_the_cache_size_setting_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        Settings(query_embedding_cache_size=0)
