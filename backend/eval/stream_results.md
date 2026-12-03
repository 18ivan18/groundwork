# Streamed answers: latency, answer cache, highlights

Run `2026-12-03` (`eval/stream_runs/2026-12-03.jsonl`), started 2026-12-03T17:50:01+00:00, against `http://localhost:8012` as `admin`. 30 first-turn questions (books 8, engineering 8, northwind 7, sec-10k 7), asked without filters, each in a new conversation; pass 2 asks them again. Pass 1 waited 30.0 s after each question to stay under the provider's tokens-per-minute limit. Measured at commit `f05ce35` of `gw/m5-chat`. Later review fixes change what is measured: `first_token` now counts from the request start (including a rewrite), filtered questions are cached, and answers from a fallback model are not; highlights are still deterministic only.

Client times run from sending `ask/stream` to the event, measured by this script over HTTP on the same machine (conversation creation not included). **First text**: the first `token` event, or the `answer` event when no token streams (cached and gated answers). Percentiles are nearest-rank.

## Latency

| Measure | n | Median ms | p90 ms | Min ms | Max ms |
|---|---|---|---|---|---|
| Pass 1 uncached: first text (client) | 30 | 1,826 | 2,633 | 1,031 | 3,884 |
| Pass 1 uncached: first token (client) | 30 | 1,826 | 2,633 | 1,031 | 3,884 |
| Pass 1 uncached: total (client) | 30 | 1,949 | 2,753 | 1,096 | 4,043 |
| Pass 2 cached: first text (client) | 29 | 11 | 13 | 9 | 22 |
| Pass 2 cached: total (client) | 29 | 11 | 13 | 9 | 22 |

Server `timings_ms` of the uncached answers:

| Measure | n | Median ms | p90 ms | Min ms | Max ms |
|---|---|---|---|---|---|
| Pass 1 uncached: retrieval | 30 | 694 | 921 | 542 | 2,347 |
| Pass 1 uncached: first token | 30 | 1,816 | 2,622 | 1,022 | 3,872 |
| Pass 1 uncached: generation | 30 | 1,180 | 1,932 | 402 | 3,292 |

## Answer cache

- Pass 1 cache hits: 0/30 (0%) (should be 0: a hit means the question was answered before this run).
- Pass 2 cache hits: **29/30 (97%)**.
- Pass 2 misses: nw-16 (pass-1 refusal `no_citations`).

## Models and refusals

- Pass 1: `openai/gpt-oss-120b`: 21
- Pass 1: `openai/gpt-oss-20b`: 9
- Pass 2: `openai/gpt-oss-120b`: 22
- Pass 2: `openai/gpt-oss-20b`: 8
- Prompt versions: `answer-5`
- Pass 1 refusals: `model`: 2, `no_citations`: 1
- Failed (an `error` event instead of an answer; left out above): none

## Highlights

Checked by hand in `eval/highlight_check.md`: 40 cited sources of the pass-1 answers.

| Verdict | Sources |
|---|---|
| correct | 17 |
| partial | 5 |
| wrong | 3 |
| missing | 15 |

- Of the sources with a highlight, correct: 17/25 (68%); correct or partial: 22/25 (88%).
- Sources with support but no highlight: 15/40 (38%).

## Per question (pass 1)

| Question | Type | Model | Refusal | First text ms | Total ms | Server first token ms | Sources | Highlighted sources | Cached total ms |
|---|---|---|---|---|---|---|---|---|---|
| bk-01 | single | openai/gpt-oss-120b | — | 1,853 | 1,925 | 1,842 | 2 | 0 | 18 |
| bk-02 | single | openai/gpt-oss-120b | — | 1,498 | 1,681 | 1,488 | 1 | 1 | 13 |
| bk-04 | single | openai/gpt-oss-120b | — | 2,233 | 2,371 | 2,226 | 2 | 0 | 12 |
| bk-05 | single | openai/gpt-oss-120b | — | 1,961 | 2,084 | 1,950 | 1 | 0 | 11 |
| bk-07 | single | openai/gpt-oss-120b | — | 2,633 | 3,187 | 2,622 | 1 | 1 | 10 |
| bk-09 | single | openai/gpt-oss-120b | — | 2,508 | 2,593 | 2,497 | 1 | 0 | 10 |
| bk-10 | single | openai/gpt-oss-120b | — | 2,680 | 2,753 | 2,658 | 1 | 0 | 11 |
| bk-12 | multi_hop | openai/gpt-oss-120b | — | 2,316 | 2,455 | 2,308 | 3 | 0 | 11 |
| k8s-01 | single | openai/gpt-oss-120b | model | 1,578 | 1,615 | 1,566 | 0 | 0 | 12 |
| k8s-04 | single | openai/gpt-oss-120b | — | 1,349 | 1,468 | 1,338 | 2 | 2 | 11 |
| k8s-07 | single | openai/gpt-oss-120b | — | 1,583 | 1,709 | 1,571 | 1 | 1 | 10 |
| k8s-11 | single | openai/gpt-oss-120b | — | 1,192 | 1,258 | 1,185 | 1 | 1 | 22 |
| k8s-14 | single | openai/gpt-oss-120b | — | 3,791 | 3,903 | 3,761 | 1 | 0 | 10 |
| k8s-17 | single | openai/gpt-oss-120b | — | 2,013 | 2,632 | 1,999 | 3 | 1 | 11 |
| k8s-21 | single | openai/gpt-oss-120b | — | 2,187 | 2,268 | 2,176 | 1 | 1 | 10 |
| k8s-24 | single | openai/gpt-oss-120b | — | 1,869 | 1,973 | 1,854 | 2 | 2 | 11 |
| nw-01 | single | openai/gpt-oss-120b | — | 1,790 | 1,810 | 1,776 | 1 | 0 | 12 |
| nw-05 | single | openai/gpt-oss-120b | — | 1,525 | 1,686 | 1,517 | 1 | 1 | 9 |
| nw-09 | single | openai/gpt-oss-120b | — | 1,538 | 1,728 | 1,527 | 2 | 2 | 10 |
| nw-13 | single | openai/gpt-oss-120b | — | 3,884 | 4,043 | 3,872 | 1 | 1 | 10 |
| nw-15 | contradiction | openai/gpt-oss-120b | — | 1,800 | 1,977 | 1,790 | 2 | 2 | 10 |
| nw-16 | contradiction | openai/gpt-oss-20b | no_citations | 1,031 | 1,096 | 1,022 | 0 | 0 | — |
| nw-19 | multi_hop | openai/gpt-oss-20b | — | 1,131 | 1,255 | 1,118 | 1 | 0 | 12 |
| a01 | single | openai/gpt-oss-20b | model | 1,496 | 1,525 | 1,486 | 0 | 0 | 11 |
| a07 | single | openai/gpt-oss-20b | — | 1,368 | 1,408 | 1,355 | 2 | 2 | 10 |
| m05 | single | openai/gpt-oss-20b | — | 2,163 | 2,186 | 2,150 | 1 | 1 | 12 |
| n05 | single | openai/gpt-oss-20b | — | 1,721 | 1,772 | 1,708 | 2 | 2 | 12 |
| a25 | single | openai/gpt-oss-20b | — | 2,066 | 2,125 | 2,051 | 1 | 1 | 10 |
| m24 | single | openai/gpt-oss-20b | — | 1,164 | 1,191 | 1,153 | 1 | 1 | 10 |
| n22 | single | openai/gpt-oss-20b | — | 2,338 | 2,372 | 2,319 | 2 | 2 | 11 |

## Notes (written by hand after the run)

- **Streaming barely moves the first text.** `gpt-oss` reasons before it writes and the reasoning
  is not streamed, so the first token arrives only about 120 ms (median) before the answer is
  complete. Of the 1.8 s median first text, retrieval (with the re-ranker on CPU) is 0.7 s.
- **A cache hit answers in about 11 ms** (median, p90 13 ms) from sending the request to `done`.
- **The one pass-2 miss is by design:** nw-16's pass-1 reply (from the fallback model) was
  discarded for citing nothing (`no_citations`), which is not cached (D32), so pass 2 asked again.
  This time `gpt-oss-120b` answered from the 2026 policy (30 days) and named the 2024 one
  (60 days), both cited and both highlighted correctly.
- **Fallback:** from nw-16 on, Groq rate-limited `gpt-oss-120b` and the chain answered with
  `gpt-oss-20b` (9 of 30 pass-1 answers, among them the `a01` refusal). At `f05ce35` those answers
  were cached under the key of the primary model, so pass 2 served them as hits; `gw/m5-chat` has
  since stopped caching fallback answers.
- **An unpaced first attempt was discarded.** Asked back to back, Groq answered 429 with short
  retry-afters, which put about 22 s into some first-token times, and one answer failed with
  "ran out of output tokens". That attempt's six cached answers were deleted from the answer cache
  before this run, so pass 1 started cold.
- Questions are asked without a collection filter (only those were cached at `f05ce35`), so each
  searches all four collections. `k8s-01` and `a01` were refused by the model instead of answered.
