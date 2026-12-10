"""Cut where the topic changes: between consecutive sentences whose embeddings are far apart.

Each sentence is embedded with `buffer` neighbours either side, so one short sentence does not
look like a change of topic. A cut goes where the cosine distance between consecutive sentences
exceeds a threshold set per document: a percentile of the document's distances, or their mean
plus `threshold` standard deviations. Chunks never cross a section. A chunk below `min_tokens` is
merged into a neighbour across the weaker cut; one above `max_tokens` is split by the window
packer without overlap, so no chunk exceeds the cap.
"""

import itertools
import math
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from groundwork.domain.models import Chunk, make_chunk_id
from groundwork.ingestion.chunkers.base import (
    MAX_CHUNK_TOKENS,
    ChunkingCost,
    check_keys,
    integer,
)
from groundwork.ingestion.chunking import (
    _BOUNDARY,
    _FALLBACK_BOUNDARIES,
    MIN_SECTION_TOKENS,
    TokenCounter,
    _fit,
    _pack,
    _split,
    page_at,
)
from groundwork.ingestion.loaders.base import PageSpan
from groundwork.ingestion.structure import Section
from groundwork.retrieval.embedder import Embedder

BREAKPOINTS = ("percentile", "std")
# Neighbours embedded either side of each sentence: none or one (the handoff's 0/1).
MAX_BUFFER = 1
_KEYS = {"breakpoint", "threshold", "buffer", "min_tokens", "max_tokens"}


@dataclass
class _Group:
    """Consecutive sentences `first:last` of one section that become one chunk, before the cap."""

    first: int
    last: int
    # The distance at the cut before `first`; None at the start of the section.
    cut_distance: float | None


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if not norm:
        # An empty vector says nothing about a change of topic.
        return 0.0
    return 1.0 - sum(x * y for x, y in zip(a, b, strict=True)) / norm


def _percentile(values: Sequence[float], percent: float) -> float:
    """Linear interpolation between the closest ranks, as numpy's default."""
    ordered = sorted(values)
    rank = percent / 100 * (len(ordered) - 1)
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


class SemanticChunker:
    name = "semantic"

    def __init__(self, params: Mapping[str, Any], embedder: Embedder) -> None:
        check_keys(self.name, params, _KEYS)
        breakpoint_ = params.get("breakpoint")
        if breakpoint_ not in BREAKPOINTS:
            raise ValueError(f"breakpoint must be one of {BREAKPOINTS}, got {breakpoint_!r}")
        threshold = params.get("threshold")
        if not isinstance(threshold, int | float) or isinstance(threshold, bool):
            raise ValueError(f"threshold must be a number, got {threshold!r}")
        if breakpoint_ == "percentile" and not 0 < threshold <= 100:
            raise ValueError("a percentile threshold must be above 0 and at most 100")
        if breakpoint_ == "std" and threshold < 0:
            raise ValueError("a std threshold must not be negative")
        self.breakpoint: str = breakpoint_
        self.threshold = float(threshold)
        self.buffer = integer(params, "buffer", minimum=0, maximum=MAX_BUFFER)
        self.min_tokens = integer(params, "min_tokens", minimum=0)
        self.max_tokens = integer(params, "max_tokens", minimum=1, maximum=MAX_CHUNK_TOKENS)
        if self.min_tokens > self.max_tokens:
            raise ValueError("min_tokens must not exceed max_tokens")
        self.params: Mapping[str, Any] = {
            "breakpoint": self.breakpoint,
            "threshold": self.threshold,
            "buffer": self.buffer,
            "min_tokens": self.min_tokens,
            "max_tokens": self.max_tokens,
        }
        self.cost = ChunkingCost()
        self._embedder = embedder

    def chunk(
        self,
        doc_id: str,
        text: str,
        sections: Sequence[Section],
        counter: TokenCounter,
        *,
        page_spans: Sequence[PageSpan] = (),
    ) -> list[Chunk]:
        started = time.perf_counter()
        sentences = [_split(text, s.start, s.end, _BOUNDARY) for s in sections]
        distances, cost = self._distances(text, sentences, counter)
        cut_above = self._cut_above([d for section in distances for d in section])

        chunks: list[Chunk] = []
        for section, spans, gaps in zip(sections, sentences, distances, strict=True):
            if not spans:
                continue
            groups = self._groups(gaps, cut_above)
            groups = self._merge_small(text, spans, groups, counter)
            if len(groups) == 1 and self._tokens(text, spans, groups[0], counter) < (
                MIN_SECTION_TOKENS
            ):
                # As in the window chunker: a heading with "None." or a page footer.
                continue
            for group in groups:
                for start, end, cut_distance in self._cap(text, spans, group, counter):
                    chunks.append(
                        Chunk(
                            chunk_id=make_chunk_id(doc_id, len(chunks)),
                            doc_id=doc_id,
                            text=text[start:end],
                            section_path=section.path,
                            page=page_at(page_spans, start),
                            char_start=start,
                            char_end=end,
                            cut_distance=cut_distance,
                        )
                    )
        self.cost += ChunkingCost(
            cost.sentences_embedded, cost.embedding_tokens, time.perf_counter() - started
        )
        return chunks

    def _distances(
        self, text: str, sentences: list[list[tuple[int, int]]], counter: TokenCounter
    ) -> tuple[list[list[float]], ChunkingCost]:
        """Per section, the distance between each sentence and the next. Sections of one sentence
        have none and cost nothing."""
        windows: list[str] = []
        for spans in sentences:
            if len(spans) < 2:
                continue
            for i in range(len(spans)):
                first = spans[max(0, i - self.buffer)][0]
                last = spans[min(len(spans) - 1, i + self.buffer)][1]
                windows.append(text[first:last])
        vectors = self._embedder.embed_documents(windows) if windows else []

        distances: list[list[float]] = []
        position = 0
        for spans in sentences:
            if len(spans) < 2:
                distances.append([])
                continue
            own = vectors[position : position + len(spans)]
            position += len(spans)
            distances.append([_cosine_distance(a, b) for a, b in itertools.pairwise(own)])
        tokens = sum(counter.count(window) for window in windows)
        return distances, ChunkingCost(len(windows), tokens)

    def _cut_above(self, distances: list[float]) -> float:
        """The distance a cut must exceed, from all of the document's distances."""
        if not distances:
            return math.inf
        if self.breakpoint == "percentile":
            return _percentile(distances, self.threshold)
        return statistics.fmean(distances) + self.threshold * statistics.pstdev(distances)

    @staticmethod
    def _groups(gaps: list[float], cut_above: float) -> list[_Group]:
        groups = [_Group(0, 0, None)]
        for i, distance in enumerate(gaps):
            if distance > cut_above:
                groups.append(_Group(i + 1, i + 1, distance))
            else:
                groups[-1].last = i + 1
        return groups

    @staticmethod
    def _tokens(
        text: str, spans: list[tuple[int, int]], group: _Group, counter: TokenCounter
    ) -> int:
        return counter.count(text[spans[group.first][0] : spans[group.last][1]])

    def _merge_small(
        self, text: str, spans: list[tuple[int, int]], groups: list[_Group], counter: TokenCounter
    ) -> list[_Group]:
        """Merge each group below min_tokens into the neighbour across its weaker cut."""
        while len(groups) > 1:
            small = next(
                (
                    i
                    for i, group in enumerate(groups)
                    if self._tokens(text, spans, group, counter) < self.min_tokens
                ),
                None,
            )
            if small is None:
                break
            left = groups[small].cut_distance if small > 0 else None
            right = groups[small + 1].cut_distance if small + 1 < len(groups) else None
            # Ties go left, so a group joins the text it follows.
            into_left = right is None or (left is not None and left <= right)
            if into_left:
                groups[small - 1].last = groups[small].last
                del groups[small]
            else:
                groups[small + 1].first = groups[small].first
                groups[small + 1].cut_distance = groups[small].cut_distance
                del groups[small]
        return groups

    def _cap(
        self, text: str, spans: list[tuple[int, int]], group: _Group, counter: TokenCounter
    ) -> list[tuple[int, int, float | None]]:
        """The group as (start, end, cut_distance), split by the window packer, without overlap,
        if it exceeds max_tokens. Only the first piece starts at a semantic cut."""
        start, end = spans[group.first][0], spans[group.last][1]
        if counter.count(text[start:end]) <= self.max_tokens:
            return [(start, end, group.cut_distance)]
        units = []
        for s, e in spans[group.first : group.last + 1]:
            units.extend(_fit(text, s, e, counter, self.max_tokens, _FALLBACK_BOUNDARIES))
        windows = _pack(units, self.max_tokens, 0)
        return [
            (window[0].start, window[-1].end, group.cut_distance if i == 0 else None)
            for i, window in enumerate(windows)
        ]
