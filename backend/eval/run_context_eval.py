"""How much of the evidence reaches the answer model, by the number of passages it is given and the
number re-ranked (M7). Retrieval only: no LLM call.

    uv run python eval/run_context_eval.py             # the development questions
    uv run python eval/run_context_eval.py --heldout   # once, for the setting chosen

Reads the index `--index` of the eval database, which must be built from the locked corpora
(eval/run_chunking_lab.py), and changes nothing in it. Each question is asked as its own user.
Writes eval/context_results.md (or context_heldout_results.md).

Context recall is the share of a question's evidence patterns found in its passages, averaged over
questions; "all evidence" counts the questions with every pattern found, which is what a multi-hop
answer needs.
"""

import argparse
import asyncio
import statistics
import time
from pathlib import Path
from typing import Any

from answer_metrics import context_precision, context_recall
from run_answer_eval import SourceKeys, open_eval_index, passage_record
from run_eval import Question, eval_collections, load_questions, question_access

from groundwork.config import Settings
from groundwork.container import build_reranker, make_retriever
from groundwork.ingestion.corpora_bundle import corpora_version, ensure_corpora
from groundwork.ingestion.corpus import corpus_entries
from groundwork.retrieval.sparse import FixedSparse, build_sparse

EVAL_DIR = Path(__file__).parent
DEFAULT_INDEX = "window-400-header"
PASSAGES = (4, 6, 8, 10, 12)
RERANKED = (20, 40)

Record = dict[str, Any]


async def retrieve_all(
    settings: Settings, index: str, questions: list[Question], depths: tuple[int, ...]
) -> dict[int, tuple[list[list[Record]], float]]:
    """For each re-ranking depth: every question's passages, best first, and the median time."""
    access = question_access(settings, questions)
    found = {}
    async with open_eval_index(settings, index) as opened:
        reranker = await asyncio.to_thread(build_reranker, settings)
        sparse = FixedSparse(await build_sparse(opened.store))
        for depth in depths:
            # Each retriever has to offer as many as are re-ranked, or the depth changes little.
            tried = settings.model_copy(
                update={
                    "rerank_candidates": depth,
                    "retrieval_candidates": max(settings.retrieval_candidates, depth),
                }
            )
            retriever = make_retriever(tried, opened.embedder, opened.store, sparse, reranker)
            rows, times = [], []
            for question in questions:
                started = time.perf_counter()
                passages = await retriever.search(
                    question.question, max(PASSAGES), access=access[question.id]
                )
                times.append(time.perf_counter() - started)
                rows.append(
                    [{**passage_record(p), "tokens": len(p.chunk.text) // 4} for p in passages]
                )
            found[depth] = (rows, statistics.median(times))
    return found


def table(
    questions: list[Question],
    found: dict[int, tuple[list[list[Record]], float]],
    keys: SourceKeys,
) -> str:
    multi = [i for i, q in enumerate(questions) if len(q.evidence) > 1]
    lines = [
        "| Re-ranked | Passages | Context recall | All evidence | Same, several facts "
        "| Context precision | Passage tokens (about) | Median time |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for depth, (rows, seconds) in found.items():
        for k in PASSAGES:
            recalls = [context_recall(r[:k], q, keys) for r, q in zip(rows, questions, strict=True)]
            precisions = [
                context_precision(r[:k], q, keys) for r, q in zip(rows, questions, strict=True)
            ]
            tokens = [sum(p["tokens"] for p in r[:k]) for r in rows]
            lines.append(
                f"| {depth} | {k} | {statistics.mean(recalls):.3f} "
                f"| {sum(r == 1 for r in recalls)}/{len(questions)} "
                f"| {sum(recalls[i] == 1 for i in multi)}/{len(multi)} "
                f"| {statistics.mean(precisions):.3f} | {statistics.mean(tokens):,.0f} "
                f"| {seconds * 1000:.0f} ms |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--index", default=DEFAULT_INDEX, help="An index of the eval database.")
    parser.add_argument("--heldout", action="store_true", help="The held-out questions.")
    args = parser.parse_args()
    settings = Settings()
    name = "heldout" if args.heldout else "questions"
    loaded = load_questions(EVAL_DIR / f"{name}.jsonl")
    # A restricted question's user must not get its evidence, so it has no recall to measure.
    questions = [q for q in loaded if q.answerable and q.type != "restricted"]
    raw_dir = ensure_corpora(settings)
    keys = SourceKeys(corpus_entries(raw_dir, eval_collections(questions)))
    # The held-out questions check the number of passages at the app's own depth, nothing else.
    depths = (settings.rerank_candidates,) if args.heldout else RERANKED
    found = asyncio.run(retrieve_all(settings, args.index, questions, depths))
    text = (
        "# Evidence that reaches the model\n\n"
        f"Written by `eval/run_context_eval.py` on `{name}.jsonl`: {len(questions)} answerable "
        f"questions, index `{args.index}`, corpora `{corpora_version(raw_dir) or 'local'}`. When "
        f"this ran, the app re-ranked {settings.rerank_candidates} and gave the model "
        f"{settings.top_k}. Times "
        "are for the whole search on a laptop.\n\n" + table(questions, found, keys) + "\n"
    )
    out = "context_heldout_results.md" if args.heldout else "context_results.md"
    (EVAL_DIR / out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
