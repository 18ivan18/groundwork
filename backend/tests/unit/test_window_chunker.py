import pytest

from groundwork.ingestion.chunkers import ChunkingCost, build_chunker
from groundwork.ingestion.chunking import chunk_document
from groundwork.ingestion.loaders.base import PageSpan
from groundwork.ingestion.structure import Section


class WordCounter:
    def count(self, text: str) -> int:
        return len(text.split())


def sentences(count: int, label: str = "ACME") -> str:
    return " ".join(
        f"{label} sold {i} anvils to the road runner this quarter." for i in range(count)
    )


def two_sections() -> tuple[str, list[Section]]:
    first, second = sentences(30, "ACME"), sentences(30, "Wile")
    text = f"{first}\n\n{second}"
    boundary = len(first) + 2
    return text, [Section(("A",), 0, boundary), Section(("B",), boundary, len(text))]


def test_window_matches_chunk_document() -> None:
    text, sections = two_sections()
    pages = [PageSpan(1, 0, 200), PageSpan(2, 201, len(text))]
    chunker = build_chunker("window", {"chunk_tokens": 50, "chunk_overlap": 10})

    chunks = chunker.chunk("doc", text, sections, WordCounter(), page_spans=pages)

    expected = chunk_document(
        "doc", text, sections, WordCounter(), chunk_tokens=50, chunk_overlap=10, page_spans=pages
    )
    assert chunks == expected
    assert len(chunks) > 4
    assert {c.page for c in chunks} == {1, 2}


def test_window_respects_sections_and_caps() -> None:
    text, sections = two_sections()
    chunker = build_chunker("window", {"chunk_tokens": 50, "chunk_overlap": 10})

    chunks = chunker.chunk("doc", text, sections, WordCounter())

    for c in chunks:
        section = next(s for s in sections if s.path == c.section_path)
        assert section.start <= c.char_start < c.char_end <= section.end
        assert WordCounter().count(c.text) <= 50
        assert c.cut_distance is None
    assert {c.section_path for c in chunks} == {("A",), ("B",)}


def test_window_reports_its_name_params_and_no_cost() -> None:
    chunker = build_chunker("window", {"chunk_tokens": 320, "chunk_overlap": 40})

    assert chunker.name == "window"
    assert dict(chunker.params) == {"chunk_tokens": 320, "chunk_overlap": 40}
    assert chunker.cost == ChunkingCost()


@pytest.mark.parametrize(
    "params",
    [
        {"chunk_tokens": 0, "chunk_overlap": 0},
        {"chunk_tokens": 100, "chunk_overlap": 100},
        {"chunk_tokens": 100, "chunk_overlap": -1},
        {"chunk_tokens": "100", "chunk_overlap": 10},
        {"chunk_tokens": True, "chunk_overlap": 0},
        {"chunk_tokens": 100},
        {"chunk_tokens": 100, "chunk_overlap": 10, "stride": 5},
    ],
)
def test_window_rejects_bad_params(params: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        build_chunker("window", params)


def test_unknown_chunker_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_chunker("recursive", {})
