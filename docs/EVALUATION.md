# Evaluating answers

How groundwork's answers are measured, what the measurements say so far, and what they can't say
yet. Retrieval has its own documents: [RETRIEVAL.md](RETRIEVAL.md), [CHUNKING.md](CHUNKING.md) and
`backend/eval/results.md`. Decisions: D26 and D34 in [DECISIONS.md](DECISIONS.md).

**Not measured yet:** the judge has no hand labels, so no faithfulness number is given here; the
change below is measured on retrieval, not on answers.

## The steps

Every step reads files the one before it wrote, so a run can be scored again without asking again.
From `backend/`:

| Step | Command | Calls an LLM | Writes |
|---|---|---|---|
| Ask | `uv run python eval/run_answer_eval.py ask --run NAME` | yes | `eval/answer_runs/NAME.jsonl` |
| Judge | `uv run python eval/run_judge.py judge --run NAME` | yes | `eval/judge_runs/NAME.jsonl` |
| Label | the lab, `/lab/labelling`, then `eval/run_judge.py labels` | no | `eval/judge_labels.jsonl`, `eval/failure_labels.jsonl` |
| Calibrate | `uv run python eval/run_judge.py calibrate` | no | prints the agreement |
| Report | `uv run python eval/run_eval_report.py --run NAME` | no | `eval/evaluation_results.md`, `eval/reports/NAME.json` |
| RAGAS | `uv run --group ragas python eval/run_ragas.py ask --run NAME --limit 5`, then `score` | `ask` does | `eval/ragas_runs/NAME.jsonl`, `eval/ragas_results.md` |

Asking and judging keep to the provider's rate limit and stop when they hit it (exit status 2);
the same command resumes. The lab's Evaluations screen shows the reports.

## What is measured

- **Right outcome.** An answerable question's answer states every expected fact
  (`eval/questions.jsonl`). An unanswerable question is refused. A restricted question, asked by a
  user who may not read its documents, is refused and none of its passages reached that user.
- **Context recall:** the share of the question's evidence patterns among the passages the model
  was given. **Context precision:** how early the passages that hold evidence come (average
  precision). Both are deterministic. A passage that helps without matching a pattern counts as
  noise, so precision is a lower bound.
- **Faithfulness:** supported claims / claims. **Citation precision:** citations that support
  their claim / citations. Both come from the judge.

## The judge

`eval/judge.py`, prompts `judge-split` and `judge-check`. The first call splits an answer into
claims with their citations; the second checks each claim against the passages it cites, and only
those: `supported`, `partial` or `unsupported`, with a reason. A claim that cites nothing is
unsupported without a call. An answer whose verdicts don't cover its claims is an error, not a
score.

The judge is of another model family than the answer model, because a model is a poor critic of its
own mistakes: `gpt-oss-120b` answers and `qwen3.8-27b` judges. `run_judge.py` refuses a judge of
the answer model's family.

**Calibration.** The judge's scores stay out of the report and the lab until 30 of its claims have
hand labels. That includes a failure's suggested label: `unfaithful claim` is not suggested before.
The sample is the same for the same judge runs; a new run may change the claims still to label, but
labelled ones stay in it. A claim an answer states twice counts once. The sample holds up to half doubtful claims, since a sample of the
judge's easy cases would say nothing about its hard ones; that also means the sample's own share of
supported claims is not the run's. Reported: the agreement, Cohen's kappa (agreement beyond
chance), and the confusion matrix. The lab hides the judge's verdict until a claim is labelled.

*Pending: no claim is labelled yet.*

## Results

`eval/evaluation_results.md` holds the newest report. The recorded run, `2026-12-03-answer-4`
(`gpt-oss-120b`, prompt `answer-4`, 6 passages), asked 62 of the 126 questions: sec-10k and part of
engineering. It says nothing about northwind, books, multi-hop or restricted questions.

| Collection | Type | Right | Context recall | Context precision |
|---|---|---|---|---|
| sec-10k | single | 39/45 | 0.87 | 0.68 |
| sec-10k | unanswerable, off topic | 3/3 | — | — |
| sec-10k | unanswerable, in domain | 5/5 | — | — |
| engineering | single | 8/9 | 0.89 | 0.78 |

## One weakness: the evidence never reaches the model

Of the 7 wrong outcomes, 6 had evidence missing from the 6 passages the model was given: 5 refusals
(`a01`, `n04`, `m21`, `m25`, `k8s-01`) and one incomplete answer (`n24`). In the seventh, `m04`, the
evidence came first and the answer left a fact out. The model mostly refuses when it should; the
search lets it down.

These are computed suggestions. The taxonomy labels, which tell a retrieval miss from a re-ranking
miss, bad chunking or a gap in the corpus, are a person's and are *pending*.

## One change: 8 passages instead of 6

The re-ranker already scores 20 passages, so keeping more of them costs no search time.
`eval/run_context_eval.py` measures how much evidence then reaches the model, with no LLM
(`eval/context_results.md`, 108 development questions of all four collections):

| Re-ranked | Passages | Context recall | All evidence | Same, questions needing several facts | Context precision | Passage tokens | Median search |
|---|---|---|---|---|---|---|---|
| 20 | **6 (before)** | 0.852 | 89/108 | 5/11 | 0.739 | 1,927 | 528 ms |
| 20 | **8 (after)** | 0.903 | 96/108 | 8/11 | 0.736 | 2,580 | 528 ms |
| 20 | 10 | 0.917 | 98/108 | 9/11 | 0.734 | 3,270 | 528 ms |
| 40 | 6 | 0.870 | 91/108 | 5/11 | 0.745 | 1,931 | 1,038 ms |
| 40 | 8 | 0.903 | 96/108 | 8/11 | 0.738 | 2,601 | 1,038 ms |

Eight takes most of the gain. Ten adds two questions for about 700 more tokens on every question,
and re-ranking 40 doubles the search time for nothing at 8.

**On the 18 held-out questions, 6 and 8 are equal** (15/18, recall 0.833;
`eval/context_heldout_results.md`), so the gain rests on the 7 development questions.

**Not known yet:** whether the answers improve. More passages are also more noise, and about 650
more tokens per question. The before-and-after on answers is the next answer run against
`2026-12-03-answer-4`; note that the prompt has moved to `answer-5` since, so for a clean comparison
ask twice, with `TOP_K=6` and `TOP_K=8`:

```sh
TOP_K=6 uv run python eval/run_answer_eval.py ask --run m7-top6
TOP_K=8 uv run python eval/run_answer_eval.py ask --run m7-top8
```

The CI gate and every retrieval report still score the first 6 passages, so their numbers compare
with earlier ones.

## RAGAS

`eval/run_ragas.py` scores the same answers with RAGAS 0.4: faithfulness, answer relevancy, context
precision and context recall. It lives in the optional `ragas` dependency group, because it brings
LangChain, and is never in the Docker image.

Where the two differ by design: RAGAS checks an answer against every retrieved passage, ours each
claim against the passages it cites, so the right fact with the wrong citation is faithful to RAGAS
and not to us. RAGAS's context metrics ask a model whether a passage helps; ours match patterns.
RAGAS also wants a reference answer, which we approximate from the evidence patterns.

## Every night

`.github/workflows/nightly-eval.yml` asks a fixed sample of 24 questions, one of each collection
and type in turn, judges them and posts the report as an artifact and in the run's summary. It never
gates: its numbers vary from run to run. It needs the repository secret `LLM_API_KEY` and does
nothing without it. The retrieval gate stays on every pull request.
