# Evaluation report

Written by `eval/run_eval_report.py`. Corpora version: `corpora-v1`.

Run `2026-12-03-answer-4`: model `openai/gpt-oss-120b`, prompt `answer-4`, index `not recorded`, commit `b0e5af3`. 62 of the 126 questions asked, 55 with the right outcome, cost $0.0619.

**Right**: an answerable question's answer states every expected fact; an unanswerable or restricted one is refused, and no passage of a restricted document reached the user. **Context recall**: the share of a question's evidence among the passages the model was given. **Context precision**: how early that evidence comes (average precision).

## By collection and question type

| Collection | Type | Asked | Right | Refused | Errors | Context precision | Context recall |
|---|---|---|---|---|---|---|---|
| sec-10k | single | 45 | 39 | 4 | 0 | 0.68 | 0.87 |
| sec-10k | unanswerable_off_topic | 3 | 3 | 3 | 0 | — | — |
| sec-10k | unanswerable_in_domain | 5 | 5 | 5 | 0 | — | — |
| engineering | single | 9 | 8 | 1 | 0 | 0.78 | 0.89 |

## Failures

The suggestion is computed from the evidence patterns and the judge; it can't tell a retrieval miss from a re-ranking miss, bad chunking or a gap in the corpus. The label is a person's.

| Question | Type | Outcome | Suggested start | Label, by hand |
|---|---|---|---|---|
| a01: How many people worked at Apple at the end of fiscal 2000? | single | refused (model) | retrieval miss | *not labelled* |
| a05: What is the technical foundation of Apple's next operating system? | single | answered | unfaithful claim | *not labelled* |
| a07: What was Apple's effective tax rate for 2000? | single | answered | bad citation | *not labelled* |
| m04: Does Microsoft return cash to shareholders through dividends? | single | wrong answer | generation error | *not labelled* |
| n04: What did NVIDIA buy from its former graphics rival? | single | refused (model) | retrieval miss | *not labelled* |
| n06: What interest rate do NVIDIA's convertible notes pay? | single | answered | bad citation | *not labelled* |
| a21: How many full-time equivalent employees did Apple have at the end of fiscal 2026? | single | answered | unfaithful claim | *not labelled* |
| a24: What was Apple's effective tax rate in 2026? | single | answered | unfaithful claim | *not labelled* |
| a26: Where are Apple's manufacturing partners located? | single | answered | unfaithful claim | *not labelled* |
| m21: How many people did Microsoft employ at the end of fiscal 2026? | single | refused (model) | retrieval miss | *not labelled* |
| m25: What was Microsoft's net income in fiscal 2026? | single | refused (model) | retrieval miss | *not labelled* |
| m28: What cash dividends per share did Microsoft declare in fiscal 2026? | single | answered | bad citation | *not labelled* |
| n24: How dependent is NVIDIA on a few large customers? | single | wrong answer | retrieval miss | *not labelled* |
| k8s-01: How many times does Kubernetes retry a failing Job by default before marking it failed? | single | refused (model) | retrieval miss | *not labelled* |

## Faithfulness

130 claims of 49 answers judged. The numbers are held back until the judge is calibrated (below).

## Judge calibration

Not calibrated: no claim has a hand label yet. Label them in the lab (`/lab/labelling`), then run `run_judge.py labels`.
