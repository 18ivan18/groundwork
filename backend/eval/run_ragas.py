"""RAGAS's own metrics on the answers of a recorded run, to compare with our judge (M7, D26).

Optional, and never in the Docker image: RAGAS brings LangChain, which the RAG pipeline does not
use. It lives in the `ragas` dependency group. Run from backend/:

    uv run --group ragas python eval/run_ragas.py ask --run 2026-12-03-answer-4 --limit 5
    uv run --group ragas python eval/run_ragas.py score --run 2026-12-03-answer-4    # offline

`ask` scores faithfulness, answer relevancy, context precision and context recall with the `judge`
task's model and appends one record per answer to eval/ragas_runs/<run>.jsonl; answers already
scored are skipped. It makes many calls per answer (one per passage for context precision alone),
so on Groq's free tier a few answers use up most of a day's requests.

`score` compares, answer by answer, with our judge and our evidence-pattern metrics. RAGAS checks
the answer against every retrieved passage, ours each claim against the passages it cites, so an
answer with the right fact and the wrong citation is faithful to RAGAS and not to us.
"""

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from answer_metrics import context_precision, context_recall
from judge import faithfulness
from run_answer_eval import SourceKeys, append, latest_records, read_run
from run_eval import Question, eval_collections, load_questions

from groundwork.config import Settings
from groundwork.container import build_embedder
from groundwork.evals import judged_claims, read_jsonl
from groundwork.ingestion.corpora_bundle import ensure_corpora
from groundwork.ingestion.corpus import corpus_entries
from groundwork.llm.routing import load_models
from groundwork.retrieval.embedder import Embedder

EVAL_DIR = Path(__file__).parent
RAGAS_DIR = EVAL_DIR / "ragas_runs"
RESULTS = EVAL_DIR / "ragas_results.md"
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
MAX_TOKENS = 4096

Record = dict[str, Any]


def reference(question: Question) -> str:
    """RAGAS wants a reference answer. We have patterns, so the reference is the evidence they
    match, with the regular expression syntax taken out. An approximation, and the first place to
    look where RAGAS's context metrics and ours disagree."""
    texts = [p.replace("\\b", "").replace("\\", "") for p in question.evidence]
    return f"{question.question} {'; '.join(texts)}"


def build_metrics(settings: Settings, embedder: Embedder) -> dict[str, Any]:
    import openai
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    class LocalEmbedding(BaseRagasEmbedding):  # type: ignore[misc]
        """The app's embedder, so relevancy needs no other provider."""

        def embed_text(self, text: str, **_: Any) -> list[float]:
            return embedder.embed_documents([text])[0]

        async def aembed_text(self, text: str, **_: Any) -> list[float]:
            return await asyncio.to_thread(self.embed_text, text)

    config = load_models(settings.models_file)
    model = config.models[config.tasks["judge"][0]]
    provider = config.providers[model.provider]
    key = settings.llm_api_key.get_secret_value()
    if provider.kind != "openai_compatible" or not key:
        sys.exit("RAGAS needs the judge task's first model on an OpenAI-compatible provider.")
    # RAGAS paces nothing itself, so the SDK's retries, which honour retry-after, stay on here.
    client = openai.AsyncOpenAI(base_url=provider.base_url, api_key=key, max_retries=8)
    llm = llm_factory(model.model, client=client, max_tokens=MAX_TOKENS)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=LocalEmbedding(), strictness=1),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


async def score_answer(metrics: dict[str, Any], question: Question, record: Record) -> Record:
    contexts = [p["text"] for p in record["retrieved"]]
    ask = {"user_input": question.question}
    inputs: dict[str, Record] = {
        "faithfulness": {**ask, "response": record["answer"], "retrieved_contexts": contexts},
        "answer_relevancy": {**ask, "response": record["answer"]},
        "context_precision": {
            **ask,
            "reference": reference(question),
            "retrieved_contexts": contexts,
        },
        "context_recall": {**ask, "reference": reference(question), "retrieved_contexts": contexts},
    }
    scores = {}
    for name in METRICS:
        # One after another: the rate limit is per minute.
        scores[name] = float((await metrics[name].ascore(**inputs[name])).value)
    return scores


async def ask(args: argparse.Namespace, questions: dict[str, Question]) -> None:
    settings = Settings()
    records = latest_records(read_run(EVAL_DIR / "answer_runs" / f"{args.run}.jsonl"))
    path = RAGAS_DIR / f"{args.run}.jsonl"
    done = {r["id"] for r in read_jsonl(path)}
    answers = [r for r in records.values() if r["type"] == "answer" and r["refusal"] is None][
        : args.limit
    ]
    pending = [r for r in answers if r["id"] not in done]
    if not pending:
        print("Nothing left to score.")
        return
    metrics = build_metrics(settings, await asyncio.to_thread(build_embedder, settings))
    RAGAS_DIR.mkdir(exist_ok=True)
    for record in pending:
        try:
            scores = await score_answer(metrics, questions[record["id"]], record)
        except Exception as error:
            # RAGAS wraps provider errors in its own; only their type is safe to print.
            sys.exit(f"Stopped at {record['id']}: {type(error).__name__}. Run it again to resume.")
        now = datetime.now(UTC).isoformat(timespec="seconds")
        append(path, {"id": record["id"], **scores, "scored_at": now})
        print(record["id"], json.dumps({k: round(v, 2) for k, v in scores.items()}))


def comparison(run: str, questions: dict[str, Question], keys: SourceKeys) -> str:
    records = latest_records(read_run(EVAL_DIR / "answer_runs" / f"{run}.jsonl"))
    claims = judged_claims(EVAL_DIR / "judge_runs" / f"{run}.jsonl")
    scored = {r["id"]: r for r in read_jsonl(RAGAS_DIR / f"{run}.jsonl")}
    lines = [
        "# RAGAS against our metrics",
        "",
        f"Run `{run}`, {len(scored)} answers, each cell RAGAS / ours. Written by "
        "`eval/run_ragas.py score`. The judge behind both faithfulness columns is not calibrated "
        "by this comparison: they share a model, so they can agree and both be wrong.",
        "",
        "| Question | Faithfulness | Context precision | Context recall | Answer relevancy |",
        "|---|---|---|---|---|",
    ]
    for question_id, scores in scored.items():
        question, record = questions[question_id], records[question_id]
        ours = faithfulness([c for c in claims if c.question_id == question_id])
        lines.append(
            f"| {question_id} | {scores['faithfulness']:.2f} / "
            f"{'—' if ours is None else f'{ours:.2f}'} "
            f"| {scores['context_precision']:.2f} / "
            f"{context_precision(record['retrieved'], question, keys):.2f} "
            f"| {scores['context_recall']:.2f} / "
            f"{context_recall(record['retrieved'], question, keys):.2f} "
            f"| {scores['answer_relevancy']:.2f} / — |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["ask", "score"])
    parser.add_argument("--run", required=True, help="The recorded answer run.")
    parser.add_argument("--limit", type=int, help="Only the run's first answers.")
    args = parser.parse_args()
    loaded = load_questions(EVAL_DIR / "questions.jsonl")
    questions = {q.id: q for q in loaded}
    if args.command == "ask":
        asyncio.run(ask(args, questions))
        return
    entries = corpus_entries(ensure_corpora(Settings()), eval_collections(loaded))
    text = comparison(args.run, questions, SourceKeys(entries))
    RESULTS.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
