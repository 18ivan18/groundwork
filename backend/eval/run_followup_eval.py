"""Does rewriting a follow-up question help retrieval? Writes eval/followup_results.md.

Run from backend/, after scripts/ingest.py has built the index:

    uv run python eval/run_followup_eval.py

Each item of eval/followups.jsonl is a short conversation (a question from questions.jsonl and an
answer quoting the corpus), then a follow-up that needs it, such as "And what about the year
before?". The follow-up is searched twice on the app's active index, as the item's user and within
its collection: (a) as asked, (b) as the rewrite task's first model rewrote it (qa/rewrite.py).

Scored at each depth k: **document** recall, a passage from one of the item's documents in the
top k; and **evidence** recall, such a passage that also holds one of its evidence patterns, as
in the retrieval eval. Each rewrite is listed with how many of the item's keywords it contains.

Rewrites are kept in eval/followup_runs/<run>.jsonl, so a second run asks only for those missing
and the LLM is called at most once per item. A rate-limit error stops the run; run it again later.
"""

import argparse
import asyncio
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict
from run_eval import (
    DocumentKeys,
    Question,
    corpora_label,
    normalize,
    question_access,
    validate,
)

from groundwork.config import Settings
from groundwork.container import (
    bm25_root,
    build_reranker,
    build_rewriter,
    build_router,
    make_retriever,
    open_app_store,
)
from groundwork.domain.models import ScoredPassage, SearchFilters
from groundwork.ingestion.corpora_bundle import corpora_version, ensure_corpora
from groundwork.ingestion.corpus import corpus_entries
from groundwork.ingestion.loaders import load_file
from groundwork.llm.base import RateLimitError
from groundwork.qa.rewrite import Turn
from groundwork.retrieval.sparse import SparseCache

EVAL_DIR = Path(__file__).parent
FOLLOWUPS = EVAL_DIR / "followups.jsonl"
RUNS_DIR = EVAL_DIR / "followup_runs"
RESULTS = EVAL_DIR / "followup_results.md"
K_VALUES = (1, 3, 6)


class _TurnRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["user", "assistant"]
    content: str


class _FollowUpRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    collection: str
    history: tuple[_TurnRecord, ...]
    question: str
    documents: tuple[str, ...]
    evidence: tuple[str, ...]
    # Case-insensitive patterns a good standalone question contains.
    keywords: tuple[str, ...]
    user: str = "alice"


@dataclass(frozen=True)
class FollowUp:
    id: str
    collection: str
    history: tuple[Turn, ...]
    question: str
    documents: tuple[str, ...]
    evidence: tuple[str, ...]
    keywords: tuple[str, ...]
    user: str = "alice"


def load_followups(path: Path) -> list[FollowUp]:
    items = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = _FollowUpRecord.model_validate(json.loads(line))
        history = tuple(Turn(turn.role, turn.content) for turn in record.history)
        items.append(FollowUp(**{**record.model_dump(), "history": history}))
    ids = [item.id for item in items]
    if duplicates := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"Follow-up ids used twice: {', '.join(duplicates)}")
    return items


def as_question(item: FollowUp) -> Question:
    """The item as a retrieval-eval question, to check its ground truth against the corpora and
    to search as its user."""
    return Question(
        id=item.id,
        collection=item.collection,
        question=item.question,
        type="single",
        documents=item.documents,
        evidence=item.evidence,
        user=item.user,
    )


# Scoring


@dataclass(frozen=True)
class Ranks:
    """The rank of the first passage from one of the item's documents, and of the first such
    passage holding its evidence; None when not retrieved."""

    document: int | None
    evidence: int | None


def ranks(passages: Sequence[ScoredPassage], item: FollowUp, keys: DocumentKeys) -> Ranks:
    wanted = {(item.collection, key) for key in item.documents}
    hits = [
        (rank, normalize(p.chunk.text))
        for rank, p in enumerate(passages, start=1)
        if keys(p.document) in wanted
    ]
    document = hits[0][0] if hits else None
    evidence = next(
        (rank for rank, text in hits if any(re.search(e, text) for e in item.evidence)), None
    )
    return Ranks(document, evidence)


def recall_at(found: Sequence[int | None], k: int) -> float:
    if not found:
        return 0.0
    return sum(rank is not None and rank <= k for rank in found) / len(found)


def keyword_hits(text: str, keywords: Sequence[str]) -> int:
    return sum(bool(re.search(pattern, text, re.IGNORECASE)) for pattern in keywords)


@dataclass(frozen=True)
class Outcome:
    item: FollowUp
    rewrite: str
    raw: Ranks
    rewritten: Ranks


def _count(found: Sequence[int | None], k: int) -> str:
    return f"{sum(rank is not None and rank <= k for rank in found)}/{len(found)}"


def _rank(rank: int | None) -> str:
    return "—" if rank is None else str(rank)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def report(outcomes: Sequence[Outcome], *, header: str, k_values: Sequence[int] = K_VALUES) -> str:
    columns = [f"Document@{k}" for k in k_values] + [f"Evidence@{k}" for k in k_values]
    table = [f"| Searched with | {' | '.join(columns)} |", "|---|" + "---|" * len(columns)]
    for label, pick in (
        ("Raw follow-up", lambda o: o.raw),
        ("Rewritten", lambda o: o.rewritten),
    ):
        chosen = [pick(o) for o in outcomes]
        cells = [_count([r.document for r in chosen], k) for k in k_values]
        cells += [_count([r.evidence for r in chosen], k) for k in k_values]
        table.append(f"| {label} | {' | '.join(cells)} |")

    rows = [
        "| Item | Follow-up | Rewrite | Keywords | Raw: document / evidence rank "
        "| Rewritten: document / evidence rank |",
        "|---|---|---|---|---|---|",
    ]
    for o in outcomes:
        unchanged = o.rewrite.strip() == o.item.question.strip()
        rewrite = "(unchanged)" if unchanged else _cell(o.rewrite)
        hits = keyword_hits(o.rewrite, o.item.keywords)
        rows.append(
            f"| {o.item.id} | {_cell(o.item.question)} | {rewrite} "
            f"| {hits}/{len(o.item.keywords)} "
            f"| {_rank(o.raw.document)} / {_rank(o.raw.evidence)} "
            f"| {_rank(o.rewritten.document)} / {_rank(o.rewritten.evidence)} |"
        )
    return "\n\n".join(
        [
            "# Follow-up rewriting",
            header,
            "Each follow-up is searched as asked and as rewritten, on the app's active index, as "
            "its user and within its collection. **Document@k**: a passage from one of the "
            "item's documents is in the top k. **Evidence@k**: such a passage also holds the "
            "item's evidence. **Keywords**: how many of the item's expected keywords the rewrite "
            "contains.",
            "## Recall",
            "\n".join(table),
            "## Per item",
            "\n".join(rows),
        ]
    )


# Running


def read_rewrites(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["id"]: r["rewrite"] for r in records if r.get("type") == "rewrite"}


def append(path: Path, record: dict[str, object]) -> None:
    with path.open("a") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


async def run(
    settings: Settings,
    items: list[FollowUp],
    keys: DocumentKeys,
    args: argparse.Namespace,
    version: str | None,
) -> tuple[list[Outcome], str]:
    router = build_router(settings)
    # One model, so the numbers are that model's.
    first = router.for_task("rewrite").only_first()
    rewriter = build_rewriter(settings, replace(router, tasks={**router.tasks, "rewrite": first}))
    route = first.chain[0]
    name = args.run or f"{datetime.now(UTC).date().isoformat()}-{route.name or route.model}"
    path = RUNS_DIR / f"{name}.jsonl"
    rewrites = read_rewrites(path)
    if not path.exists():
        RUNS_DIR.mkdir(exist_ok=True)
        started = datetime.now(UTC).isoformat(timespec="seconds")
        header = {"type": "run", "model": route.model, "prompt": rewriter.prompt.label}
        append(path, {**header, "corpora_version": version, "started_at": started})
    for item in items:
        if item.id in rewrites:
            continue
        try:
            text = await rewriter.rewrite(item.question, item.history)
        except RateLimitError as error:
            sys.exit(f"Stopped at {item.id}: {error} Run again later to resume.")
        append(path, {"type": "rewrite", "id": item.id, "rewrite": text})
        rewrites[item.id] = text
        print(f"{item.id}: {text}")

    access = question_access(settings, [as_question(item) for item in items])
    outcomes = []
    async with open_app_store(settings) as opened:
        sparse = SparseCache(opened.store, bm25_root(settings), check_seconds=0)
        retriever = make_retriever(
            settings, opened.embedder, opened.store, sparse, build_reranker(settings)
        )

        async def search(query: str, item: FollowUp) -> Ranks:
            filters = SearchFilters(collections=(item.collection,))
            found = await retriever.search(query, max(K_VALUES), filters, access=access[item.id])
            return ranks(found, item, keys)

        for item in items:
            rewrite = rewrites[item.id]
            raw, rewritten = await search(item.question, item), await search(rewrite, item)
            outcomes.append(Outcome(item, rewrite, raw, rewritten))
        chunks = await opened.store.count_chunks()
    header = (
        f"{corpora_label(version)} Rewrites by `{route.model}` with prompt "
        f"`{rewriter.prompt.label}`, run `{name}` (`eval/followup_runs/{name}.jsonl`). Embedder "
        f"`{settings.embedding_model}`, re-ranker `{settings.reranker_model or 'none'}`, index of "
        f"{chunks} chunks."
    )
    return outcomes, header


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", help="Run name. Default: today and the rewrite model.")
    args = parser.parse_args()

    settings = Settings()
    items = load_followups(FOLLOWUPS)
    questions = [as_question(item) for item in items]
    raw_dir = ensure_corpora(settings)
    version = corpora_version(raw_dir)
    entries = corpus_entries(raw_dir, frozenset(item.collection for item in items))
    by_key = {(e.meta.collection_id, e.key): e for e in entries}
    validate(questions, {key: normalize(load_file(e.path).text) for key, e in by_key.items()})

    outcomes, header = asyncio.run(run(settings, items, DocumentKeys(entries), args, version))
    text = report(outcomes, header=header)
    RESULTS.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
