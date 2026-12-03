# Highlight check, by hand

The 30 pass-1 answers of run `2026-12-03` (`eval/stream_runs/2026-12-03.jsonl`, code at `f05ce35`),
each cited source read against the answer sentence citing it. Highlights come from the
deterministic matcher only (D32). Verdicts:

- **correct**: the highlighted sentence(s) support the citing sentence (extra text only if it is
  part of the same sentence).
- **partial**: the highlight supports part of the citing sentence, or adds an unrelated sentence
  next to the right one.
- **wrong**: the highlight does not support the citing sentence (the support is elsewhere in the
  passage).
- **missing**: nothing is highlighted, though the passage supports the citing sentence.

No cited passage lacked support entirely, so no "nothing to highlight" verdict was needed. Three
answers cite nothing (refusals) and are listed as n/a.

| Question | Source | Verdict | Note |
|---|---|---|---|
| bk-01 | [1] | missing | "There is not a finer county in England than Derbyshire" / Pemberley lines in the passage; nothing lit. |
| bk-01 | [2] | missing | "a man of very large property in Derbyshire" supports the county; nothing lit. |
| bk-02 | [1] | partial | Lit "A single man of large fortune; four or five thousand a year." but not "Netherfield is taken by a young man…" / "Bingley". |
| bk-04 | [1] | missing | "Farewell, my dear, excellent Margaret … Your affectionate brother, R. Walton" not lit (answer quotes it almost verbatim). |
| bk-04 | [2] | missing | "I love you very tenderly … Your affectionate brother, Robert Walton" not lit. |
| bk-05 | [1] | missing | "the professors at Ingolstadt, my residence there" not lit; answer paraphrases. |
| bk-07 | [1] | wrong | Lit "Chapter 5" only: the answer's "Chapter 5" matched a heading; the creature-awakening text is not there. |
| bk-09 | [1] | missing | "something in the cellar … many hours a day for months on end" supports the sentence (the answer itself is wrong about the League's work). |
| bk-10 | [1] | missing | "she died of pure fear and nervous shock" is in the passage; nothing lit. |
| bk-12 | [1] | missing | "Mr. Hatherley's thumb" names the engineer; nothing lit. |
| bk-12 | [2] | missing | "a newly severed human thumb upon a window-sill" not lit. |
| bk-12 | [3] | missing | "my thumb had been cut off and the blood was pouring" not lit. |
| k8s-01 | — | n/a | Model refusal, no sources. |
| k8s-04 | [1] | correct | NodePort range sentence with "(default: 30000-32767)". |
| k8s-04 | [2] | correct | "When using the default NodePort range 30000-32767 …". |
| k8s-07 | [1] | partial | Right sentence ("waits 5 minutes …") plus "checks the state of each node every 5 seconds", lit for the shared "5". |
| k8s-11 | [1] | wrong | Lit the NodePort sentence that mentions `type: ClusterIP`; the passage's "This is the default that is used if you don't explicitly specify a `type`" is not lit. |
| k8s-14 | [1] | missing | "must be 63 characters or less" not lit; the citation sits on the sentence naming the document and its date. |
| k8s-17 | [1] | missing | "runs the Pod's init containers in the order they appear in the Pod's spec" not lit (one long answer sentence cites [1][2][3]). |
| k8s-17 | [2] | correct | "starts the next init container from the ordered `.spec.initContainers` list". |
| k8s-17 | [3] | missing | "Each init container must complete successfully before the next one starts" not lit. |
| k8s-21 | [1] | correct | "The possible QoS classes are `Guaranteed`, `Burstable`, and `BestEffort`." |
| k8s-24 | [1] | partial | Lit "determine when to restart" and "the kubelet restarts that container"; missed the next sentence, "liveness probes could catch a deadlock". |
| k8s-24 | [2] | partial | Same as [1]: the deadlock sentence is in the passage, not lit. |
| nw-01 | [1] | missing | "allowance is **€350 per week** as primary" not lit; the citation sits on "This amount is stated in the On-call handbook dated …". |
| nw-05 | [1] | correct | `OrdersApiLatencyHigh` fires above 800 ms for 10 minutes. |
| nw-09 | [1] | correct | Three lit sentences: window, no-deploy days, SEV1/SEV2 exception; each matches an answer sentence. |
| nw-09 | [2] | correct | "no production deploys on the working day before an office holiday". |
| nw-13 | [1] | correct | One hour in #security-reports, lost device in 24 hours. |
| nw-15 | [1] | correct | "up to **€55 per day** for meals while travelling" (2026 policy). |
| nw-15 | [2] | correct | "meals are reimbursed up to **€40 per day**" (2024 policy). |
| nw-16 | — | n/a | Pass-1 reply discarded for citing nothing (`no_citations`, fallback model). |
| nw-19 | [1] | missing | "the incident commander can grant production write access for **24 hours** without the form" not lit; the citation sits on the closing "This rule applies regardless of the time of day …". |
| a01 | — | n/a | Model refusal (fallback model), no sources. |
| a07 | [1] | partial | Lit the statutory-rate sentence (35%, wrong) and the bare "28% 11% 6%" cells, cut from their "Effective tax rate" label. |
| a07 | [2] | correct | "Effective tax rate … 28%". |
| m05 | [1] | correct | Desktop Applications revenue sentence. |
| n05 | [1] | correct | 458 employees in R&D at January 28, 2001 (span ends at "January 30,"; split at the comma-year). |
| n05 | [2] | correct | "458 full-time employees engaged in research and development". |
| a25 | [1] | correct | 297 million shares for $85.8 billion. |
| m24 | [1] | correct | "effective tax rate for fiscal years 2026 and 2025 was 19% and 18%". |
| n22 | [1] | correct | "Revenue for fiscal year 2026 was $215.9 billion". |
| n22 | [2] | wrong | Lit two footnotes about revenue by geography; the support is the table row "Total revenue \| $215,938" (millions), which shares no number with "$215.9 billion". |

## Totals

40 cited sources in 27 answers (3 answers cite nothing).

| Verdict | Sources |
|---|---|
| correct | 17 |
| partial | 5 |
| wrong | 3 |
| missing | 15 |

Of the 25 sources with a highlight, 17 are correct (68%) and 22 correct or partial (88%). 15 of
40 (38%) have support but nothing lit. By collection: SEC filings 7 correct, 1 partial, 1 wrong
of 9 (no misses); Northwind 6 correct, 2 missing; Kubernetes 4 correct, 3 partial, 1 wrong,
3 missing; books 0 correct, 1 partial, 1 wrong, 10 missing.

## Failure patterns

1. **Paraphrase in prose (books, 10 of 15 misses).** The model restates the novel in its own
   words ("pursues his studies at the University of Ingolstadt"), so word overlap with the source
   sentence stays below the threshold and nothing is lit. Fictional dialogue also splits the
   support over quoted fragments. This is the case the embedding fallback was meant for, and it
   is not wired (D32).
2. **The citation sits on a meta sentence.** gpt-oss often ends with "This amount is stated in
   the On-call handbook dated 2026-01-12 [1]" or "This rule applies regardless of the time of day
   [1]" and cites only there. The matcher looks at the citing sentence, so it compares the
   passage with the document title and date instead of the fact (nw-01, nw-19, k8s-14).
3. **One long sentence citing several sources.** k8s-17 cites [1][2][3] at the end of one
   sentence; only the source sharing the most words got a highlight.
4. **Shared numbers that mean something else.** "Chapter 5" (bk-07), "5 seconds" next to
   "5 minutes" (k8s-07) and "35%" next to "28%" (a07) are lit for a shared number or word.
5. **Units the matcher cannot convert.** "$215.9 billion" vs the table's "$215,938" (millions):
   no shared number, so the matcher fell back on words and lit two unrelated footnotes (n22).
6. **Table rows split into cells.** a07's "28% 11% 6%" was lit without its row label, because
   the sentence splitter cut the flattened table row.
7. **The right sentence's neighbour missed.** k8s-24 lit "Liveness probes determine when to
   restart a container" but not the next sentence, which holds the deadlock example the answer
   gives.
