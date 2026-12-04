import itertools
from collections.abc import Sequence
from typing import Any

import pytest

from groundwork.domain.models import Chunk
from groundwork.ingestion.chunkers import Chunker, build_chunker
from groundwork.ingestion.structure import Section


class WordCounter:
    def count(self, text: str) -> int:
        return len(text.split())


class TopicEmbedder:
    """A vector of how often each topic word appears, so the distance between two texts is the
    change in topic and nothing else."""

    dimension = 2
    max_input_tokens = 512

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(t.count("anvil")), float(t.count("tax"))] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def count(self, text: str) -> int:
        return len(text.split())


ANVILS = [f"The anvil number {i} fell off the cliff again." for i in range(6)]
TAXES = [f"The tax return {i} was filed late this spring." for i in range(6)]
SHIFT_TEXT = " ".join(ANVILS + TAXES)


def semantic(embedder: Any = None, **overrides: Any) -> Chunker:
    params = {
        "breakpoint": "percentile",
        "threshold": 90,
        "buffer": 0,
        "min_tokens": 5,
        "max_tokens": 200,
    }
    params.update(overrides)
    return build_chunker("semantic", params, embedder=embedder or TopicEmbedder())


def chunk_one_section(chunker: Chunker, text: str) -> list[Chunk]:
    return chunker.chunk("doc", text, [Section(("Body",), 0, len(text))], WordCounter())


@pytest.mark.parametrize(
    ("breakpoint", "threshold", "buffer"),
    [("percentile", 90, 0), ("percentile", 95, 1), ("std", 1.0, 0), ("std", 1.5, 1)],
)
def test_cuts_at_the_topic_shift(breakpoint: str, threshold: float, buffer: int) -> None:
    chunker = semantic(breakpoint=breakpoint, threshold=threshold, buffer=buffer)

    chunks = chunk_one_section(chunker, SHIFT_TEXT)

    assert [c.text for c in chunks] == [" ".join(ANVILS), " ".join(TAXES)]
    assert chunks[0].cut_distance is None
    assert chunks[1].cut_distance == pytest.approx(1.0 if buffer == 0 else 0.2)
    assert [c.chunk_id for c in chunks] == ["doc:0", "doc:1"]
    assert all(SHIFT_TEXT[c.char_start : c.char_end] == c.text for c in chunks)


def test_records_what_the_sentence_embeddings_cost() -> None:
    embedder = TopicEmbedder()
    chunker = semantic(embedder, buffer=1)

    chunk_one_section(chunker, SHIFT_TEXT)
    chunk_one_section(chunker, SHIFT_TEXT)

    embedded = [text for call in embedder.calls for text in call]
    assert chunker.cost.sentences_embedded == 24
    assert len(embedded) == 24
    # With buffer 1 the first sentence is embedded with its right neighbour.
    assert embedded[0] == f"{ANVILS[0]} {ANVILS[1]}"
    assert chunker.cost.embedding_tokens == sum(len(t.split()) for t in embedded)
    assert chunker.cost.seconds > 0


def test_never_cuts_across_a_section() -> None:
    first, second = " ".join(ANVILS), " ".join(ANVILS[:3] + TAXES[:3])
    text = f"{first}\n\n{second}"
    boundary = len(first) + 2
    sections = [Section(("A",), 0, boundary), Section(("B",), boundary, len(text))]

    chunks = semantic(threshold=50).chunk("doc", text, sections, WordCounter())

    assert [c.section_path for c in chunks] == [("A",), ("B",), ("B",)]
    assert chunks[0].text == first
    assert chunks[1].cut_distance is None
    assert chunks[2].text == " ".join(TAXES[:3])
    for c in chunks:
        section = next(s for s in sections if s.path == c.section_path)
        assert section.start <= c.char_start < c.char_end <= section.end


def test_a_chunk_below_min_tokens_is_merged_into_a_neighbour() -> None:
    # A lone tax sentence between anvil sentences is a chunk of its own at a low threshold.
    text = " ".join([*ANVILS[:3], TAXES[0], *ANVILS[3:]])

    assert len(chunk_one_section(semantic(threshold=50), text)) == 3

    chunks = chunk_one_section(semantic(threshold=50, min_tokens=20), text)

    assert len(chunks) == 2
    assert all(WordCounter().count(c.text) >= 20 for c in chunks)
    assert "".join(c.text for c in chunks).replace(" ", "") == text.replace(" ", "")


def test_no_chunk_exceeds_max_tokens() -> None:
    # One topic throughout, so there is no semantic cut and only the cap splits it.
    text = " ".join(f"The anvil number {i} fell off the cliff again." for i in range(40))

    chunks = chunk_one_section(semantic(max_tokens=30, min_tokens=0), text)

    assert len(chunks) > 1
    assert all(WordCounter().count(c.text) <= 30 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)
    # Pieces split by size alone overlap nothing and record no semantic cut.
    assert all(b.char_start >= a.char_end for a, b in itertools.pairwise(chunks))
    assert all(c.cut_distance is None for c in chunks)


def test_an_oversized_sentence_is_split_on_words() -> None:
    text = " ".join(["anvil"] * 100) + "."

    chunks = chunk_one_section(semantic(max_tokens=30, min_tokens=0), text)

    assert len(chunks) > 1
    assert all(WordCounter().count(c.text) <= 30 for c in chunks)


def test_reports_its_name_and_params() -> None:
    chunker = semantic(breakpoint="std", threshold=1.5, buffer=1, min_tokens=40, max_tokens=320)

    assert chunker.name == "semantic"
    assert dict(chunker.params) == {
        "breakpoint": "std",
        "threshold": 1.5,
        "buffer": 1,
        "min_tokens": 40,
        "max_tokens": 320,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"breakpoint": "gradient"},
        {"threshold": 0},
        {"threshold": 101},
        {"breakpoint": "std", "threshold": -1.0},
        {"threshold": "95"},
        {"buffer": -1},
        {"buffer": True},
        {"min_tokens": -1},
        {"max_tokens": 0},
        {"min_tokens": 300, "max_tokens": 200},
        {"overlap": 10},
    ],
)
def test_rejects_bad_params(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        semantic(**overrides)


def test_rejects_missing_params() -> None:
    with pytest.raises(ValueError):
        build_chunker("semantic", {"breakpoint": "percentile"}, embedder=TopicEmbedder())


def test_requires_an_embedder() -> None:
    params = {
        "breakpoint": "percentile",
        "threshold": 95,
        "buffer": 1,
        "min_tokens": 50,
        "max_tokens": 400,
    }
    with pytest.raises(ValueError):
        build_chunker("semantic", params)
