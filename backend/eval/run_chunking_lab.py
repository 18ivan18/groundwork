"""The chunking lab: build an index per configuration and measure retrieval on each (M6).

Run from backend/:

    uv run python eval/run_chunking_lab.py

It reads eval/chunking_matrix.yaml, builds one index per configuration in the eval database (the
app's database name with `_eval` added: never the app's database, and never its active index),
scores retrieval per collection and mode, and writes eval/chunking_results.md with each
configuration's ingest cost beside its scores.
"""

import argparse
import asyncio
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from run_eval import (
    K_VALUES,
    MRR_DEPTH,
    DocumentKeys,
    EvidenceRanks,
    Question,
    Scores,
    corpora_label,
    evidence_ranks,
    gate_table,
    load_questions,
    normalize,
    question_access,
    score,
    validate,
)

from groundwork.config import Settings
from groundwork.container import Pipelines, build_embedder, build_reranker, make_retriever
from groundwork.db.databases import WrongDatabaseError, eval_database_name, open_eval_database
from groundwork.db.pool import Pool
from groundwork.domain.models import SearchFilters
from groundwork.ingestion.contextualizers import LLM_NAMES
from groundwork.ingestion.corpora_bundle import corpora_version, ensure_corpora
from groundwork.ingestion.corpus import CorpusEntry, corpus_entries
from groundwork.ingestion.index_build import BuildFailed, build_index, corpus_sources
from groundwork.ingestion.loaders import load_file
from groundwork.ingestion.pipeline import PipelineError
from groundwork.llm.base import RateLimitError
from groundwork.llm.routing import LLMRouter
from groundwork.retrieval.embedder import Embedder
from groundwork.retrieval.hybrid import HybridRetriever, SearchMode
from groundwork.retrieval.indexes import (
    IndexInfo,
    IndexMismatchError,
    IndexSpec,
    drop_index,
    ensure_index,
    fail_index,
    finish_index,
    get_index,
    record_build_stats,
)
from groundwork.retrieval.pgvector_store import PgVectorStore
from groundwork.retrieval.sparse import FixedSparse, build_sparse

EVAL_DIR = Path(__file__).parent
MATRIX = EVAL_DIR / "chunking_matrix.yaml"
RECORDS = EVAL_DIR / "chunking_runs" / "lab.jsonl"
REPORT = EVAL_DIR / "chunking_results.md"
# Success@k at the depth every report scores (run_eval.SCORED_K).
TOP_K = 6


# The matrix


class EmbedderChoice(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # The app's embedder unless the configuration names another.
    provider: Literal["fastembed", "sentence_transformers"] = Field(
        default_factory=lambda: Settings().embedding_provider
    )
    model: str = Field(default_factory=lambda: Settings().embedding_model)


class LabConfig(BaseModel):
    """One index: how it is chunked, contextualized and embedded, and the collections it holds
    (empty: the matrix's)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    chunker: Literal["window", "semantic"] | None = None
    chunker_params: dict[str, Any] = Field(default_factory=dict)
    contextualizer: Literal["none", "header", "llm", "header+llm"] = "header"
    contextualizer_params: dict[str, Any] = Field(default_factory=dict)
    collections: tuple[str, ...] = ()
    embedder: EmbedderChoice = Field(default_factory=EmbedderChoice)
    # Take the chunker and its parameters from the best of these configurations.
    best_of: tuple[str, ...] = ()
    baseline: bool = False

    @property
    def uses_llm(self) -> bool:
        return self.contextualizer in LLM_NAMES


class Sweeps(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rrf_k: tuple[int, ...] = ()
    rerank_candidates: tuple[int, ...] = ()


class Matrix(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    collections: tuple[str, ...]
    configs: tuple[LabConfig, ...]
    embedder_comparison: tuple[str, ...] = ()
    sweeps: Sweeps = Field(default_factory=Sweeps)
    answer_eval_best: int = 3

    @model_validator(mode="after")
    def _check(self) -> "Matrix":
        seen: set[str] = set()
        for config in self.configs:
            if config.name in seen:
                raise ValueError(f"Configuration {config.name} is listed twice")
            if unknown := set(config.collections) - set(self.collections):
                raise ValueError(f"{config.name}: unknown collections {', '.join(sorted(unknown))}")
            for name in config.best_of:
                if name not in seen:
                    raise ValueError(f"{config.name}: best_of names {name}, not listed before it")
                if self.config(name).best_of:
                    raise ValueError(f"{config.name}: best_of names {name}, itself a best_of")
            if not config.best_of and config.chunker is None:
                raise ValueError(f"{config.name} names no chunker")
            seen.add(config.name)
        if sum(config.baseline for config in self.configs) != 1:
            raise ValueError("The matrix needs exactly one baseline configuration")
        for name in self.embedder_comparison:
            self.config(name)
        return self

    def config(self, name: str) -> LabConfig:
        for config in self.configs:
            if config.name == name:
                return config
        raise ValueError(f"No configuration {name}")

    @property
    def baseline(self) -> LabConfig:
        return next(config for config in self.configs if config.baseline)

    def collections_of(self, config: LabConfig) -> tuple[str, ...]:
        return config.collections or self.collections

    def resolve(self, config: LabConfig, best: str) -> LabConfig:
        """A best_of configuration with the chunking of `best`, one of those it names."""
        if best not in config.best_of:
            raise ValueError(f"{config.name} does not take its chunking from {best}")
        source = self.config(best)
        return config.model_copy(
            update={
                "chunker": source.chunker,
                "chunker_params": source.chunker_params,
                "best_of": (),
            }
        )


def load_matrix(path: Path) -> Matrix:
    return Matrix.model_validate(yaml.safe_load(path.read_text()))


def index_spec(config: LabConfig, dimension: int) -> IndexSpec:
    """The configuration's index, named after it. A best_of configuration must be resolved."""
    if config.chunker is None:
        raise ValueError(f"{config.name} takes its chunking from the best of others: resolve it")
    return IndexSpec(
        name=config.name,
        chunker=config.chunker,
        chunker_params=dict(config.chunker_params),
        contextualizer=config.contextualizer,
        contextualizer_params=dict(config.contextualizer_params),
        embedder_model=config.embedder.model,
        dimension=dimension,
    )


# Records: one JSON line per configuration measured, per sweep point and per environment check,
# appended to eval/chunking_runs/. The newest record of each key counts, so `--only` measures one
# configuration again and the report still shows every other.

Record = dict[str, Any]
MODES: tuple[SearchMode, ...] = ("dense", "hybrid", "reranked")
# Each search returns this many passages: enough for S@20 and Recall@20.
DEPTH = max(K_VALUES)


def read_records(path: Path) -> list[Record]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_record(path: Path, record: Record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write(json.dumps(record) + "\n")


def record_key(record: Record) -> tuple[Any, ...]:
    if record["type"] == "sweep":
        return ("sweep", record["config"], record["mode"], record["rrf_k"], record["candidates"])
    return (record["type"], record.get("name"))


def latest(records: Sequence[Record]) -> dict[tuple[Any, ...], Record]:
    """The newest record of each configuration, sweep point and environment check."""
    return {record_key(record): record for record in records}


def config_records(records: Sequence[Record]) -> dict[str, Record]:
    return {r["name"]: r for key, r in latest(records).items() if key[0] == "config"}


def collection_scores(ranks: Sequence[Sequence[int | None]]) -> Scores:
    return score([tuple(r) for r in ranks], K_VALUES)


def mean_scores(record: Record, mode: str) -> tuple[float, float] | None:
    """Mean MRR and S@6 over the configuration's collections, or None if it has no scores."""
    by_collection = record.get("ranks") or {}
    if not by_collection:
        return None
    scores = [collection_scores(modes[mode]) for modes in by_collection.values()]
    return (
        statistics.mean(s.mrr for s in scores),
        statistics.mean(s.success[TOP_K] for s in scores),
    )


def best_config(
    records: Mapping[str, Record], names: Sequence[str], mode: str = "reranked"
) -> str | None:
    """Of the named configurations measured in full, the one with the highest mean MRR over
    its collections, then the highest S@6. None if none was."""
    measured = [
        (scores, name)
        for name in names
        if (record := records.get(name)) is not None
        and record["stopped"] is None
        and (scores := mean_scores(record, mode)) is not None
    ]
    return max(measured)[1] if measured else None


# Running


class Lab:
    """One run: the eval database, the corpora, the questions and the models."""

    def __init__(
        self,
        settings: Settings,
        pool: Pool,
        version: str | None,
        entries: Sequence[CorpusEntry],
        questions: Sequence[Question],
        router: LLMRouter | None,
        log: Callable[[str], None],
        sweeps: Sweeps | None = None,
    ) -> None:
        self.sweeps = sweeps or Sweeps()
        self.settings = settings
        self.pool = pool
        self.version = version
        self.entries = entries
        self.questions = questions
        self.keys = DocumentKeys(entries)
        self.access = question_access(settings, questions)
        self.reranker = build_reranker(settings)
        self.router = router
        self.log = log
        self._embedders: dict[EmbedderChoice, Embedder] = {}

    def embedder(self, choice: EmbedderChoice) -> Embedder:
        if choice not in self._embedders:
            settings = self.settings.model_copy(
                update={"embedding_provider": choice.provider, "embedding_model": choice.model}
            )
            self._embedders[choice] = build_embedder(settings)
        return self._embedders[choice]

    async def prepare(self, config: LabConfig, collections: Sequence[str]) -> "Prepared":
        """The configuration's index, holding `collections`: reused when an index of the same
        spec holds them already, built for those it lacks otherwise. A build that fails stops
        there; the collections built before it stay usable."""
        embedder = self.embedder(config.embedder)
        spec = index_spec(config, embedder.dimension)
        index = await self._index(spec)
        built: dict[str, Record] = dict(index.build_stats.get("lab", {}).get("collections", {}))
        missing = [c for c in collections if c not in built]
        stopped = None
        pipelines = Pipelines(self.settings, embedder, self.pool, router=self.router)
        for collection in missing:
            self.log(f"{config.name}: building {collection}")
            sources = corpus_sources(
                [e for e in self.entries if e.meta.collection_id == collection]
            )
            try:
                stats = await build_index(sources, pipelines(spec), PgVectorStore(self.pool, index))
            except (BuildFailed, PipelineError) as error:
                stopped = stop_reason(error)
                self.log(f"{config.name}: {stopped}")
                await fail_index(self.pool, index.id, stopped)
                break
            built[collection] = stats.to_json()
            await self._save(index.id, built)
        if stopped is None:
            await finish_index(
                self.pool, index.id, {**sum_stats(built.values()), "lab": self._lab(built)}
            )
        return Prepared(
            store=PgVectorStore(self.pool, index),
            embedder=embedder,
            collections=[c for c in collections if c in built],
            build={c: built[c] for c in collections if c in built},
            reused=not missing,
            stopped=stopped,
        )

    async def require_built(self, config: LabConfig, collections: Sequence[str]) -> None:
        """Raises ValueError unless the configuration's index is built, with this spec, for
        these collections: the held-out set never builds or rebuilds one."""
        spec = index_spec(config, self.embedder(config.embedder).dimension)
        index = await get_index(self.pool, spec.name)
        lab = index.build_stats.get("lab", {}) if index is not None else {}
        if (
            index is None
            or index.spec != spec
            or index.status != "ready"
            or lab.get("corpora_version", "") != (self.version or "")
            or set(collections) - set(lab.get("collections", {}))
        ):
            raise ValueError(
                f"{config.name} is not built for {', '.join(collections)}: run it first"
            )

    async def _index(self, spec: IndexSpec) -> IndexInfo:
        """The index of this spec, emptied first if it was built another way or on other
        corpora."""
        try:
            index = await ensure_index(self.pool, spec)
        except IndexMismatchError:
            index = None
        if index is not None and index.build_stats.get("lab", {}).get("corpora_version", "") in (
            "",
            self.version,
        ):
            return index
        old = await get_index(self.pool, spec.name)
        if old is not None:
            await drop_index(self.pool, old.id)
        return await ensure_index(self.pool, spec)

    def _lab(self, built: Mapping[str, Record]) -> Record:
        # "" stands for local corpora, which name no version.
        return {"corpora_version": self.version or "", "collections": dict(built)}

    async def _save(self, index_id: int, built: Mapping[str, Record]) -> None:
        await record_build_stats(
            self.pool, index_id, {**sum_stats(built.values()), "lab": self._lab(built)}
        )

    def retriever(
        self,
        prepared: "Prepared",
        sparse: FixedSparse,
        *,
        rrf_k: int | None = None,
        rerank_candidates: int | None = None,
    ) -> HybridRetriever:
        settings = self.settings.model_copy(
            update={
                "rrf_k": rrf_k or self.settings.rrf_k,
                "rerank_candidates": rerank_candidates or self.settings.rerank_candidates,
            }
        )
        return make_retriever(settings, prepared.embedder, prepared.store, sparse, self.reranker)

    def scored_questions(self, collections: Sequence[str]) -> list[Question]:
        """Answerable questions of these collections. Restricted ones are asked by a user who
        may not read their documents, so they are left out, as in the CI gate."""
        return [
            q
            for q in self.questions
            if q.collection in collections and q.answerable and q.type != "restricted"
        ]

    async def ranks(
        self,
        retriever: HybridRetriever,
        mode: SearchMode,
        collections: Sequence[str],
        seconds: list[float] | None = None,
    ) -> dict[str, list[EvidenceRanks]]:
        """Each question's evidence ranks by collection, searched within its collection as its
        user."""
        found: dict[str, list[EvidenceRanks]] = {c: [] for c in collections}
        for q in self.scored_questions(collections):
            started = time.perf_counter()
            passages = await retriever.search(
                q.question,
                DEPTH,
                SearchFilters(collections=(q.collection,)),
                mode,
                access=self.access[q.id],
            )
            if seconds is not None:
                seconds.append(time.perf_counter() - started)
            found[q.collection].append(evidence_ranks(passages, q, self.keys))
        return found

    async def gate(self, prepared: "Prepared") -> dict[str, list[float]]:
        """The best dense similarity of each question, by kind, for tuning MIN_RELEVANCE."""
        kinds: dict[str, list[float]] = {"answerable": [], "off_topic": [], "in_domain": []}
        for q in self.questions:
            if q.collection not in prepared.collections or q.type == "restricted":
                continue
            vector = await asyncio.to_thread(prepared.embedder.embed_query, q.question)
            hits = await prepared.store.search(
                vector, 1, SearchFilters(collections=(q.collection,)), access=self.access[q.id]
            )
            if not hits:
                continue
            kind = (
                "answerable"
                if q.answerable
                else "off_topic"
                if q.type == "unanswerable_off_topic"
                else "in_domain"
            )
            kinds[kind].append(hits[0].similarity)
        return kinds

    async def measure(self, config: LabConfig, collections: Sequence[str]) -> Record:
        prepared = await self.prepare(config, collections)
        record: Record = {
            "type": "config",
            "name": config.name,
            "chunker": config.chunker,
            "chunker_params": config.chunker_params,
            "contextualizer": config.contextualizer,
            "contextualizer_params": config.contextualizer_params,
            "embedder": config.embedder.model_dump(),
            "collections": list(collections),
            "reused": prepared.reused,
            "stopped": prepared.stopped,
            "build": prepared.build,
            "ranks": {},
            "latency_ms": {},
            "gate": {},
            "corpora_version": self.version,
            "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        record["dimension"] = prepared.embedder.dimension
        # A stopped build is still measured on the collections it finished.
        if not prepared.collections:
            return record
        sparse = FixedSparse(await build_sparse(prepared.store))
        retriever = self.retriever(prepared, sparse)
        ranks: dict[str, dict[str, list[EvidenceRanks]]] = {c: {} for c in prepared.collections}
        for mode in MODES:
            seconds: list[float] = []
            for collection, found in (
                await self.ranks(retriever, mode, prepared.collections, seconds)
            ).items():
                ranks[collection][mode] = found
            if seconds:
                record["latency_ms"][mode] = round(statistics.median(seconds) * 1000, 1)
        record["ranks"] = ranks
        record["gate"] = await self.gate(prepared)
        return record

    async def sweep(self, config: LabConfig, collections: Sequence[str]) -> list[Record]:
        """RRF k with and without the re-ranker, and the re-ranker's candidates."""
        prepared = await self.prepare(config, collections)
        if not prepared.collections:
            return []
        sparse = FixedSparse(await build_sparse(prepared.store))
        defaults = self.settings
        points: list[tuple[SearchMode, int, int]] = [
            (mode, k, defaults.rerank_candidates)
            for k in self.sweeps.rrf_k
            for mode in ("hybrid", "reranked")
        ] + [("reranked", defaults.rrf_k, n) for n in self.sweeps.rerank_candidates]
        records = []
        for mode, k, candidates in points:
            retriever = self.retriever(prepared, sparse, rrf_k=k, rerank_candidates=candidates)
            found = await self.ranks(retriever, mode, prepared.collections)
            records.append(
                {
                    "type": "sweep",
                    "config": config.name,
                    "mode": mode,
                    "rrf_k": k,
                    "candidates": candidates,
                    "ranks": found,
                }
            )
        return records


@dataclass(frozen=True)
class Prepared:
    store: PgVectorStore
    embedder: Embedder
    # Those the index holds in full, of those asked for.
    collections: list[str]
    build: dict[str, Record]
    reused: bool
    stopped: str | None


def stop_reason(error: Exception) -> str:
    """Why a build stopped, naming a rate limit and how long the provider asked to wait."""
    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, RateLimitError):
            wait = f", retry after {cause.retry_after:.0f}s" if cause.retry_after else ""
            return f"Stopped by a rate limit{wait}: {error}"
        cause = cause.__cause__
    return f"The build failed: {error}"


def sum_stats(stats: Iterable[Mapping[str, Any]]) -> Record:
    """BuildStats.to_json() of several builds, added up field by field."""
    total: Record = {}
    for item in stats:
        for name, value in item.items():
            if isinstance(value, Mapping):
                total[name] = sum_stats([total.get(name, {}), value])
            elif isinstance(value, int | float) and not isinstance(value, bool):
                total[name] = total.get(name, 0) + value
    return total


async def check_eval_database(pool: Pool, app_database_url: str) -> None:
    """Raises WrongDatabaseError unless the pool is on the app's eval database."""
    expected = eval_database_name(app_database_url)
    async with pool.connection() as connection:
        cursor = await connection.execute("SELECT current_database()")
        row = await cursor.fetchone()
    if row != (expected,):
        raise WrongDatabaseError(f"The lab runs in {expected}, not {row and row[0]}")


async def run_lab(
    settings: Settings,
    matrix: Matrix,
    *,
    records_path: Path,
    report_path: Path,
    only: set[str] | None = None,
    collections: set[str] | None = None,
    sweeps: bool = True,
    keep: bool = True,
    router: LLMRouter | None = None,
    environment: Record | None = None,
    heldout: bool = False,
    log: Callable[[str], None] = print,
) -> None:
    """Build and measure the matrix's configurations (those in `only`, on `collections`), then
    the sweeps, and write the report from every record so far.

    With `heldout`, score eval/heldout.jsonl instead, on the indexes of the configurations in
    `only`, which must be built already, and record it apart: the held-out set is used once."""
    if only and (unknown := only - {c.name for c in matrix.configs}):
        raise ValueError(f"No configuration {', '.join(sorted(unknown))}")
    if heldout and not only:
        raise ValueError("The held-out set is scored only on the configurations named in --only")
    wanted = [c for c in matrix.collections if collections is None or c in collections]
    questions_file = "heldout.jsonl" if heldout else "questions.jsonl"
    questions = [q for q in load_questions(EVAL_DIR / questions_file) if q.collection in wanted]
    if heldout:
        wanted = [c for c in wanted if any(q.collection == c for q in questions)]
        sweeps = False
    raw_dir = ensure_corpora(settings)
    version = corpora_version(raw_dir)
    entries = corpus_entries(raw_dir, frozenset(wanted))
    validate(
        questions,
        {(e.meta.collection_id, e.key): normalize(load_file(e.path).text) for e in entries},
    )
    records = read_records(records_path)
    if environment is not None:
        append_record(records_path, environment)
        records.append(environment)
    pool = await open_eval_database(settings.database_url, empty=False)
    try:
        await check_eval_database(pool, settings.database_url)
        run = Lab(settings, pool, version, entries, questions, router, log, matrix.sweeps)
        llm_stopped: str | None = None
        measured: list[str] = []
        for config in matrix.configs:
            if only and config.name not in only:
                continue
            if config.best_of:
                best = best_config(config_records(records), config.best_of)
                if best is None:
                    log(f"{config.name}: none of {', '.join(config.best_of)} is measured yet")
                    continue
                config = matrix.resolve(config, best)
            config_collections = [c for c in matrix.collections_of(config) if c in wanted]
            if not config_collections:
                continue
            if config.uses_llm and llm_stopped is not None:
                log(f"{config.name}: skipped, the LLM is rate limited")
                continue
            if heldout:
                await run.require_built(config, config_collections)
            record = await run.measure(config, config_collections)
            if heldout:
                record["type"] = "heldout"
            append_record(records_path, record)
            records.append(record)
            measured.append(config.name)
            if config.uses_llm and record["stopped"] and "rate limit" in record["stopped"]:
                llm_stopped = record["stopped"]
        if sweeps:
            by_name = config_records(records)
            full = [
                c.name
                for c in matrix.configs
                if not c.baseline
                and not c.best_of
                and c.embedder == matrix.baseline.embedder
                and set(matrix.collections_of(c)) == set(matrix.collections)
            ]
            targets = [matrix.baseline.name]
            if (best := best_config(by_name, full)) is not None:
                targets.append(best)
            for name in targets:
                if only and name not in only:
                    continue
                config = matrix.config(name)
                log(f"Sweeping {name}")
                for record in await run.sweep(
                    config, [c for c in matrix.collections_of(config) if c in wanted]
                ):
                    append_record(records_path, record)
                    records.append(record)
        if not keep:
            for name in measured:
                if (index := await get_index(pool, name)) is not None:
                    await drop_index(pool, index.id)
    finally:
        await pool.close()
    report_path.write_text(render_report(matrix, records, version) + "\n")


# The report


def suggest_min_relevance(answerable: Sequence[float], off_topic: Sequence[float]) -> float | None:
    """As MIN_RELEVANCE was first chosen (eval/decisions.md): halfway between the highest
    off-topic similarity and the lowest answerable one, to two places. None when they overlap."""
    if not answerable or not off_topic or max(off_topic) >= min(answerable):
        return None
    return round((max(off_topic) + min(answerable)) / 2, 2)


def gate_thresholds(answerable: Sequence[float], off_topic: Sequence[float]) -> list[float]:
    """Steps of 0.05 around where the answerable and off-topic similarities meet."""
    low = math.floor((max(off_topic, default=0.5) - 0.1) * 20) / 20
    high = math.ceil((min(answerable, default=0.5) + 0.1) * 20) / 20
    steps = round((high - low) * 20)
    return [round(low + i * 0.05, 2) for i in range(steps + 1)]


def _two_places(value: float) -> str:
    return f"{value:.2f}"


def _scores_cells(scores: Scores) -> str:
    s1, s6 = _two_places(scores.success[1]), _two_places(scores.success[TOP_K])
    return f"{s1} | {s6} | {scores.mrr:.3f}"


def _thousands(value: Any) -> str:
    """A count with thousands separators; 0 when missing."""
    return f"{int(value):,}" if value else "0"


def _describe_chunker(record: Record) -> str:
    params = record.get("chunker_params") or {}
    if record.get("chunker") == "window":
        return f"window {params.get('chunk_tokens')}/{params.get('chunk_overlap')}"
    if record.get("chunker") == "semantic":
        kind = "p" if params.get("breakpoint") == "percentile" else "std "
        return (
            f"semantic {kind}{params.get('threshold')} buffer {params.get('buffer')} "
            f"{params.get('min_tokens')}-{params.get('max_tokens')}"
        )
    return str(record.get("chunker"))


def _model(record: Record) -> str:
    return str(record["embedder"]["model"]).rsplit("/", 1)[-1]


def _partial(record: Record) -> bool:
    """The build stopped: the index holds only the collections built before it did."""
    return bool(record["stopped"])


def _status(record: Record) -> str:
    if _partial(record):
        return "partial" if record.get("build") else "stopped"
    return "reused" if record["reused"] else "built"


def _label(name: str, record: Record) -> str:
    return f"{name} (partial)" if _partial(record) else name


def headline_table(matrix: Matrix, configs: Mapping[str, Record]) -> str:
    """Per collection: the baseline, and the configuration with the best re-ranked MRR (then
    S@6) embedded by the baseline's model. A partial build is never the best: its scores are
    in the collection tables, marked partial."""
    baseline = configs.get(matrix.baseline.name)
    lines = [
        "| Collection | Questions | Baseline S@1 | S@6 | MRR | Best configuration | S@1 | S@6 "
        "| MRR |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    model = matrix.baseline.embedder.model_dump()
    for collection in matrix.collections:
        candidates = []
        for name, record in configs.items():
            ranks = (record.get("ranks") or {}).get(collection)
            if ranks and record["embedder"] == model and not _partial(record):
                scores = collection_scores(ranks["reranked"])
                key = (scores.mrr, scores.success[TOP_K], name == matrix.baseline.name)
                candidates.append((key, name, scores))
        if not candidates:
            continue
        _, best, best_scores = max(candidates)
        base_ranks = ((baseline or {}).get("ranks") or {}).get(collection)
        base_cells = (
            _scores_cells(collection_scores(base_ranks["reranked"])) if base_ranks else "- | - | -"
        )
        count = len(best_scores_ranks(configs[best], collection))
        lines.append(
            f"| {collection} | {count} | {base_cells} | {best} | {_scores_cells(best_scores)} |"
        )
    return "\n".join(lines)


def best_scores_ranks(record: Record, collection: str) -> list[Any]:
    return list(record["ranks"][collection]["reranked"])


def cost_table(configs: Mapping[str, Record]) -> str:
    lines = [
        "| Configuration | Chunker | Context | Embedder | Collections | Status | Documents "
        "| Chunks | Build s | Embedding s | Sentences embedded | LLM calls | Cache hits "
        "| Input tokens | Output tokens | LLM cost |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, record in configs.items():
        total = sum_stats(record["build"].values())
        chunking = total.get("chunking", {})
        context = total.get("context", {})
        lines.append(
            f"| {name} | {_describe_chunker(record)} | {record['contextualizer']} "
            f"| {_model(record)} | {', '.join(record['collections'])} | {_status(record)} "
            f"| {_thousands(total.get('documents'))} | {_thousands(total.get('chunks'))} "
            f"| {total.get('seconds', 0):.0f} | {total.get('embedding_seconds', 0):.0f} "
            f"| {_thousands(chunking.get('sentences_embedded'))} "
            f"| {_thousands(context.get('llm_calls'))} "
            f"| {_thousands(context.get('cache_hits'))} "
            f"| {_thousands(context.get('input_tokens'))} "
            f"| {_thousands(context.get('output_tokens'))} | ${context.get('cost_usd', 0.0):.4f} |"
        )
    return "\n".join(lines)


def collection_table(collection: str, configs: Mapping[str, Record]) -> str:
    lines = [
        "| Configuration | Chunks | Mode | S@1 | S@3 | S@6 | S@10 | Recall@6 | Recall@20 | MRR |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, record in configs.items():
        ranks = (record.get("ranks") or {}).get(collection)
        if not ranks:
            continue
        chunks = _thousands(record["build"].get(collection, {}).get("chunks"))
        for mode in MODES:
            s = collection_scores(ranks[mode])
            lines.append(
                f"| {_label(name, record)} | {chunks} | {mode} "
                f"| {_two_places(s.success[1])} | {_two_places(s.success[3])} "
                f"| {_two_places(s.success[6])} | {_two_places(s.success[10])} "
                f"| {_two_places(s.recall[6])} "
                f"| {_two_places(s.recall[20])} | {s.mrr:.3f} |"
            )
    return "\n".join(lines)


def sweep_table(sweeps: Sequence[Record], collections: Sequence[str]) -> str:
    lines = [
        "| Configuration | RRF k | Re-rank candidates | Mode | Questions | S@1 | S@6 | MRR | "
        + " | ".join(f"{c} MRR" for c in collections)
        + " |",
        "|---|---|---|---|---|---|---|---|" + "---|" * len(collections),
    ]
    for record in sweeps:
        ranks = record["ranks"]
        pooled = collection_scores([r for c in collections for r in ranks.get(c, [])])
        count = sum(len(ranks.get(c, [])) for c in collections)
        per = " | ".join(
            f"{collection_scores(ranks[c]).mrr:.3f}" if ranks.get(c) else "-" for c in collections
        )
        lines.append(
            f"| {record['config']} | {record['rrf_k']} | {record['candidates']} "
            f"| {record['mode']} | {count} | {_scores_cells(pooled)} | {per} |"
        )
    return "\n".join(lines)


def embedder_section(
    matrix: Matrix, configs: Mapping[str, Record], environment: Record | None
) -> str:
    rows = [configs[name] for name in matrix.embedder_comparison if name in configs]
    if not rows:
        return "Not measured yet."
    footprint = (environment or {}).get("models", {})
    lines = [
        "| Index | Embedder | Dimension | Chunks | Build s | Embedding s | Median query ms "
        "(dense) | Median ms (re-ranked) | Install footprint | Suggested MIN_RELEVANCE |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    gates = []
    for record in rows:
        total = sum_stats(record["build"].values())
        gate = record.get("gate") or {}
        answerable, off_topic = gate.get("answerable", []), gate.get("off_topic", [])
        suggested = suggest_min_relevance(answerable, off_topic)
        model = record["embedder"]["model"]
        lines.append(
            f"| {record['name']} | `{model}` | {record.get('dimension', '-')} "
            f"| {_thousands(total.get('chunks'))} | {total.get('seconds', 0):.0f} "
            f"| {total.get('embedding_seconds', 0):.0f} "
            f"| {record['latency_ms'].get('dense', '-')} "
            f"| {record['latency_ms'].get('reranked', '-')} "
            f"| {footprint.get(model, '-')} "
            f"| {suggested if suggested is not None else 'none separates them'} |"
        )
        if answerable:
            gates.append(
                f"### {record['name']}\n\nBest dense similarity: answerable min "
                f"{min(answerable):.3f}, median {statistics.median(answerable):.3f}; off-topic "
                f"max {max(off_topic, default=float('nan')):.3f}; in-domain unanswerable max "
                f"{max(gate.get('in_domain', []), default=float('nan')):.3f}.\n\n"
                + gate_table(
                    list(answerable),
                    list(off_topic),
                    list(gate.get("in_domain", [])),
                    gate_thresholds(answerable, off_topic),
                )
            )
    scores = [
        "| Index | " + " | ".join(f"{c} S@6 / MRR" for c in matrix.collections) + " |",
        "|---|" + "---|" * len(matrix.collections),
    ]
    for record in rows:
        cells = []
        for c in matrix.collections:
            ranks = (record.get("ranks") or {}).get(c)
            if ranks:
                s = collection_scores(ranks["reranked"])
                cells.append(f"{_two_places(s.success[TOP_K])} / {s.mrr:.3f}")
            else:
                cells.append("-")
        scores.append(f"| {record['name']} | " + " | ".join(cells) + " |")
    notes = (environment or {}).get("notes", "")
    return "\n\n".join(
        [
            "\n".join(lines),
            notes,
            "Re-ranked scores per collection:\n\n" + "\n".join(scores),
            *gates,
        ]
    )


def render_report(matrix: Matrix, records: Sequence[Record], version: str | None) -> str:
    newest = latest(records)
    configs = {
        c.name: newest[("config", c.name)] for c in matrix.configs if ("config", c.name) in newest
    }
    sweeps = [r for key, r in newest.items() if key[0] == "sweep"]
    environment = newest.get(("env", "footprint"))
    stopped = [
        f"- **{name}** ({_status(r)}: {', '.join(r['build']) or 'nothing'} built): {r['stopped']}"
        for name, r in configs.items()
        if _partial(r)
    ]
    resolved = [
        f"- **{c.name}** took its chunking from the best of {', '.join(c.best_of)}: "
        f"{_describe_chunker(configs[c.name])}."
        for c in matrix.configs
        if c.best_of and c.name in configs
    ]
    sections = [
        "# Chunking lab",
        corpora_label(version),
        "Written by `uv run python eval/run_chunking_lab.py` from eval/chunking_matrix.yaml; the "
        "measurements are in eval/chunking_runs/lab.jsonl. Each configuration is its own index in "
        "the eval database. Every question is searched within its own collection (as the answer "
        "eval does) and as its own user, so a configuration measured on fewer collections is "
        "scored the same way as one measured on all four. Restricted questions are left out, as "
        f"in the CI gate. S@k, Recall@k and MRR (to rank {MRR_DEPTH}) as in eval/results.md. "
        "The best configuration of a collection is the one with the highest re-ranked MRR, then "
        "S@6, of those built in full: a build that stopped is marked partial and scored only on "
        "the collections it finished.",
        "## Headline",
        "Re-ranked (the full pipeline), against the 400/header baseline.\n\n"
        + headline_table(matrix, configs),
        "## Ingest cost",
        "Build seconds include chunking, contexts and embedding. *Sentences embedded* is the "
        "semantic chunker's own embedding cost. LLM figures are the `contextualize` task's; "
        "cache hits are contexts read from `chunk_contexts` instead of asked again. A reused "
        "index shows the cost of the build that made it.\n\n" + cost_table(configs),
        *(["Stopped:\n\n" + "\n".join(stopped)] if stopped else []),
        *(resolved and ["\n".join(resolved)]),
        "## Retrieval by collection",
    ]
    for collection in matrix.collections:
        sections += [f"### {collection}", collection_table(collection, configs)]
    sections += [
        "## Sweeps",
        "RRF k with and without the re-ranker, and how many fused passages the re-ranker reads, "
        "on the baseline and the best configuration measured on every collection. Scores are "
        "pooled over all questions; the app runs RRF k 60 with 20 candidates.\n\n"
        + (sweep_table(sweeps, matrix.collections) if sweeps else "Not measured yet."),
        "## Embedder comparison",
        "The same chunking embedded by each model, each its own index. Latency is the median wall "
        "time of one search on this machine (CPU), embedding the question included. The "
        "suggested MIN_RELEVANCE is halfway between the highest off-topic and the lowest "
        "answerable best similarity, the way 0.58 was chosen; here each question is searched in "
        "its own collection.\n\n" + embedder_section(matrix, configs, environment),
    ]
    held = {
        c.name: newest[("heldout", c.name)] for c in matrix.configs if ("heldout", c.name) in newest
    }
    if held:
        sections += [
            "## Held-out set (run once)",
            "eval/heldout.jsonl, scored once per milestone on the chosen configuration's index, "
            "the same way as above (`--heldout`). Restricted questions are left out.",
        ]
        for collection in matrix.collections:
            table = collection_table(collection, held)
            if table.count("\n") > 1:
                sections += [f"### {collection} (held out)", table]
    return "\n\n".join(section for section in sections if section)


# The embedder comparison's install footprint


def _canonical(name: str) -> str:
    """A distribution's name as the package index compares them (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _required(line: str) -> str | None:
    """The distribution a `Requires-Dist` line names, or None when only an extra needs it.
    Other markers (platform, Python version) are kept: a distribution they leave out is not
    installed, and `_closure` skips it."""
    requirement, _, marker = line.partition(";")
    if "extra" in marker:
        return None
    name = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return _canonical(name.group(1)) if name else None


def _closure(names: Iterable[str]) -> set[str]:
    """The installed distributions these need, themselves included, without optional extras."""
    seen: set[str] = set()
    pending = [_canonical(name) for name in names]
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        try:
            distribution = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        seen.add(name)
        pending += [r for line in distribution.requires or [] if (r := _required(line))]
    return seen


def _megabytes(size: float) -> str:
    return f"{size / 1e6:,.0f} MB"


def _installed_size(name: str) -> int:
    files = metadata.distribution(name).files or []
    return sum(file.size or 0 for file in files)


def model_caches() -> list[Path]:
    """Where fastembed and sentence-transformers keep downloaded models: fastembed's cache, and
    the Hugging Face hub cache (HF_HUB_CACHE, else HF_HOME/hub, else ~/.cache/huggingface/hub)."""
    hf_home = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return [
        Path(os.getenv("FASTEMBED_CACHE_PATH", Path(tempfile.gettempdir()) / "fastembed_cache")),
        Path(os.getenv("HF_HUB_CACHE", hf_home / "hub")),
    ]


def model_size(model: str, cache_dirs: Sequence[Path]) -> int | None:
    """Bytes of the model's files in a Hugging Face style cache (`models--<org>--<name>...`),
    matched by its name. Symlinks into `blobs/` are not counted twice."""
    wanted = model.rsplit("/", 1)[-1].lower()
    for cache_dir in cache_dirs:
        if not cache_dir.is_dir():
            continue
        for repo in sorted(cache_dir.glob("models--*")):
            if repo.name.split("--")[-1].lower().startswith(wanted):
                files = (path for path in repo.rglob("*") if not path.is_symlink())
                return sum(path.stat().st_size for path in files if path.is_file())
    return None


def footprint(models: Sequence[str], app_model: str) -> Record:
    """What each embedder adds to the API image, estimated from this machine: the model's files
    and, for any but the app's model (`app_model`, served by fastembed), the packages the
    sentence-transformers extra adds. Builds no image."""
    base = _closure(["groundwork"])
    extra = _closure(["sentence-transformers", "torch"]) - base
    extra_size = sum(_installed_size(name) for name in extra)
    caches = model_caches()
    sizes: dict[str, str] = {}
    for model in models:
        size = model_size(model, caches)
        text = f"model {_megabytes(size)}" if size is not None else "model not cached"
        if model != app_model:
            text += f" + {_megabytes(extra_size)} of packages"
        sizes[model] = text
    biggest = sorted(extra, key=_installed_size, reverse=True)[:3]
    notes = (
        f"Install footprint: model files on disk, plus, for the sentence-transformers models, "
        f"the {len(extra)} packages the extra adds ({', '.join(biggest)} the largest), measured "
        f"on this machine ({platform.system()} {platform.machine()}, Python "
        f"{platform.python_version()}). The image installs Linux wheels, whose torch differs in "
        "size; this is an estimate, no image was built. bge-small's model is baked into the image "
        "today (Dockerfile)."
    )
    return {"type": "env", "name": "footprint", "models": sizes, "notes": notes}


# The answer eval on the best configurations


def best_three(matrix: Matrix, configs: Mapping[str, Record], count: int) -> list[str]:
    """The best `count` configurations embedded with the app's model, by mean re-ranked MRR
    (then S@6) over their collections."""
    ranked = sorted(
        (
            (scores, name)
            for name, record in configs.items()
            if record["embedder"] == matrix.baseline.embedder.model_dump()
            and (scores := mean_scores(record, "reranked")) is not None
        ),
        reverse=True,
    )
    return [name for _, name in ranked[:count]]


def answer_eval_commands(
    matrix: Matrix, configs: Mapping[str, Record], today: str
) -> list[list[str]]:
    """`run_answer_eval.py ask` on each of the best configurations' eval-database index."""
    return [
        [
            sys.executable,
            str(EVAL_DIR / "run_answer_eval.py"),
            "ask",
            "--index",
            name,
            "--run",
            f"{today}-lab-{name}",
            "--collections",
            ",".join(configs[name]["collections"]),
        ]
        for name in best_three(matrix, configs, matrix.answer_eval_best)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--matrix", type=Path, default=MATRIX)
    parser.add_argument("--only", help="Comma-separated configurations to build and measure.")
    parser.add_argument("--collections", help="Comma-separated collections to build and measure.")
    parser.add_argument(
        "--drop", action="store_true", help="Drop the indexes measured once the run is done."
    )
    parser.add_argument(
        "--no-sweeps", action="store_true", help="Skip the RRF k and re-ranker sweeps."
    )
    parser.add_argument(
        "--report-only", action="store_true", help="Write the report from the records only."
    )
    parser.add_argument(
        "--heldout",
        action="store_true",
        help="Score eval/heldout.jsonl on the --only configurations' built indexes. Once.",
    )
    parser.add_argument(
        "--answer-eval",
        action="store_true",
        help="Then ask the answer eval (real LLM calls) on the best configurations' indexes.",
    )
    args = parser.parse_args()
    settings = Settings()
    matrix = load_matrix(args.matrix)
    if args.report_only:
        version = corpora_version(ensure_corpora(settings))
        REPORT.write_text(render_report(matrix, read_records(RECORDS), version) + "\n")
        return
    only = set(args.only.split(",")) if args.only else None
    models = sorted({matrix.config(name).embedder.model for name in matrix.embedder_comparison})
    measuring_embedders = only is None or bool(only & set(matrix.embedder_comparison))
    asyncio.run(
        run_lab(
            settings,
            matrix,
            records_path=RECORDS,
            report_path=REPORT,
            only=only,
            collections=set(args.collections.split(",")) if args.collections else None,
            sweeps=not args.no_sweeps,
            keep=not args.drop,
            environment=footprint(models, settings.embedding_model)
            if measuring_embedders and not args.heldout
            else None,
            heldout=args.heldout,
        )
    )
    print(f"Wrote {REPORT}")
    if args.answer_eval:
        configs = config_records(read_records(RECORDS))
        for command in answer_eval_commands(matrix, configs, datetime.now(UTC).date().isoformat()):
            print(" ".join(command))
            if subprocess.run(command, check=False).returncode == 2:
                sys.exit("The answer eval stopped on a rate limit. Run it again later to resume.")


if __name__ == "__main__":
    main()
