# Chunking lab

Corpora version: `corpora-v1`.

Written by `uv run python eval/run_chunking_lab.py` from eval/chunking_matrix.yaml; the measurements are in eval/chunking_runs/lab.jsonl. Each configuration is its own index in the eval database. Every question is searched within its own collection (as the answer eval does) and as its own user, so a configuration measured on fewer collections is scored the same way as one measured on all four. Restricted questions are left out, as in the CI gate. S@k, Recall@k and MRR (to rank 10) as in eval/results.md. The best configuration of a collection is the one with the highest re-ranked MRR, then S@6, of those built in full: a build that stopped is marked partial and scored only on the collections it finished.

## Headline

Re-ranked (the full pipeline), against the 400/header baseline.

| Collection | Questions | Baseline S@1 | S@6 | MRR | Best configuration | S@1 | S@6 | MRR |
|---|---|---|---|---|---|---|---|---|
| books | 13 | 0.38 | 0.54 | 0.484 | window-400-header | 0.38 | 0.54 | 0.484 |
| engineering | 27 | 0.70 | 0.96 | 0.820 | semantic-p95-b1-header | 0.70 | 1.00 | 0.822 |
| northwind | 23 | 0.96 | 1.00 | 0.978 | semantic-p90-b1-header | 1.00 | 1.00 | 1.000 |
| sec-10k | 45 | 0.62 | 0.87 | 0.724 | window-400-header | 0.62 | 0.87 | 0.724 |

## Ingest cost

Build seconds include chunking, contexts and embedding. *Sentences embedded* is the semantic chunker's own embedding cost. LLM figures are the `contextualize` task's; cache hits are contexts read from `chunk_contexts` instead of asked again. A reused index shows the cost of the build that made it.

| Configuration | Chunker | Context | Embedder | Collections | Status | Documents | Chunks | Build s | Embedding s | Sentences embedded | LLM calls | Cache hits | Input tokens | Output tokens | LLM cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| window-400-header | window 400/60 | header | bge-small-en-v1.5 | books, engineering, northwind, sec-10k | built | 205 | 4,800 | 317 | 301 | 0 | 0 | 0 | 0 | 0 | $0.0000 |
| window-200-header | window 200/60 | header | bge-small-en-v1.5 | books, engineering, northwind, sec-10k | built | 205 | 9,379 | 297 | 276 | 0 | 0 | 0 | 0 | 0 | $0.0000 |
| window-320-header | window 320/60 | header | bge-small-en-v1.5 | books, engineering, northwind, sec-10k | built | 205 | 5,765 | 291 | 275 | 0 | 0 | 0 | 0 | 0 | $0.0000 |
| semantic-p90-b0-header | semantic p90 buffer 0 64-320 | header | bge-small-en-v1.5 | books, engineering, northwind, sec-10k | built | 205 | 6,436 | 823 | 293 | 41,583 | 0 | 0 | 0 | 0 | $0.0000 |
| semantic-p90-b1-header | semantic p90 buffer 1 64-320 | header | bge-small-en-v1.5 | books, engineering, northwind, sec-10k | built | 205 | 6,510 | 1168 | 280 | 41,583 | 0 | 0 | 0 | 0 | $0.0000 |
| semantic-p95-b0-header | semantic p95 buffer 0 64-320 | header | bge-small-en-v1.5 | books, engineering, northwind, sec-10k | built | 205 | 5,971 | 760 | 261 | 41,583 | 0 | 0 | 0 | 0 | $0.0000 |
| semantic-p95-b1-header | semantic p95 buffer 1 64-320 | header | bge-small-en-v1.5 | books, engineering, northwind, sec-10k | built | 205 | 5,991 | 1148 | 260 | 41,583 | 0 | 0 | 0 | 0 | $0.0000 |
| window-320-header+llm | window 320/60 | header+llm | bge-small-en-v1.5 | northwind, engineering | partial | 31 | 132 | 724 | 3 | 0 | 132 | 0 | 67,767 | 35,847 | $0.0296 |
| semantic-best-header+llm | semantic p95 buffer 1 64-320 | header+llm | bge-small-en-v1.5 | northwind, engineering | partial | 31 | 133 | 12 | 2 | 478 | 2 | 131 | 951 | 478 | $0.0004 |
| window-400-header-qwen3-0.6b | window 400/60 | header | Qwen3-Embedding-0.6B | books, engineering, northwind, sec-10k | built | 205 | 4,813 | 1142 | 1119 | 0 | 0 | 0 | 0 | 0 | $0.0000 |

Stopped:

- **window-320-header+llm** (partial: northwind built): The build failed: engineering/architecture-cgroups: LLMError in openai_compatible.py, _finish
- **semantic-best-header+llm** (partial: northwind built): Stopped by a rate limit, retry after 21s: engineering/architecture-cgroups: RateLimitError in openai_compatible.py, _raise

- **semantic-best-header+llm** took its chunking from the best of semantic-p90-b0-header, semantic-p90-b1-header, semantic-p95-b0-header, semantic-p95-b1-header: semantic p95 buffer 1 64-320.

## Retrieval by collection

### books

| Configuration | Chunks | Mode | S@1 | S@3 | S@6 | S@10 | Recall@6 | Recall@20 | MRR |
|---|---|---|---|---|---|---|---|---|---|
| window-400-header | 1,184 | dense | 0.15 | 0.31 | 0.54 | 0.54 | 0.50 | 0.73 | 0.288 |
| window-400-header | 1,184 | hybrid | 0.46 | 0.54 | 0.62 | 0.69 | 0.54 | 0.69 | 0.523 |
| window-400-header | 1,184 | reranked | 0.38 | 0.54 | 0.54 | 0.69 | 0.46 | 0.69 | 0.484 |
| window-200-header | 2,793 | dense | 0.15 | 0.31 | 0.38 | 0.62 | 0.27 | 0.62 | 0.282 |
| window-200-header | 2,793 | hybrid | 0.08 | 0.31 | 0.38 | 0.69 | 0.27 | 0.73 | 0.234 |
| window-200-header | 2,793 | reranked | 0.31 | 0.62 | 0.62 | 0.77 | 0.50 | 0.73 | 0.458 |
| window-320-header | 1,526 | dense | 0.15 | 0.23 | 0.54 | 0.54 | 0.42 | 0.85 | 0.250 |
| window-320-header | 1,526 | hybrid | 0.31 | 0.46 | 0.46 | 0.69 | 0.42 | 0.77 | 0.412 |
| window-320-header | 1,526 | reranked | 0.31 | 0.54 | 0.69 | 0.77 | 0.62 | 0.77 | 0.461 |
| semantic-p90-b0-header | 1,827 | dense | 0.00 | 0.23 | 0.38 | 0.46 | 0.35 | 0.73 | 0.143 |
| semantic-p90-b0-header | 1,827 | hybrid | 0.23 | 0.38 | 0.46 | 0.62 | 0.35 | 0.65 | 0.319 |
| semantic-p90-b0-header | 1,827 | reranked | 0.15 | 0.54 | 0.62 | 0.69 | 0.54 | 0.65 | 0.347 |
| semantic-p90-b1-header | 1,823 | dense | 0.23 | 0.31 | 0.46 | 0.54 | 0.38 | 0.73 | 0.315 |
| semantic-p90-b1-header | 1,823 | hybrid | 0.31 | 0.46 | 0.54 | 0.54 | 0.46 | 0.54 | 0.400 |
| semantic-p90-b1-header | 1,823 | reranked | 0.23 | 0.46 | 0.54 | 0.54 | 0.50 | 0.54 | 0.346 |
| semantic-p95-b0-header | 1,612 | dense | 0.08 | 0.31 | 0.38 | 0.46 | 0.35 | 0.77 | 0.207 |
| semantic-p95-b0-header | 1,612 | hybrid | 0.31 | 0.38 | 0.46 | 0.62 | 0.35 | 0.73 | 0.370 |
| semantic-p95-b0-header | 1,612 | reranked | 0.31 | 0.46 | 0.69 | 0.77 | 0.58 | 0.73 | 0.412 |
| semantic-p95-b1-header | 1,607 | dense | 0.15 | 0.31 | 0.54 | 0.54 | 0.46 | 0.81 | 0.265 |
| semantic-p95-b1-header | 1,607 | hybrid | 0.31 | 0.46 | 0.46 | 0.62 | 0.38 | 0.62 | 0.390 |
| semantic-p95-b1-header | 1,607 | reranked | 0.31 | 0.46 | 0.62 | 0.62 | 0.54 | 0.62 | 0.406 |
| window-400-header-qwen3-0.6b | 1,236 | dense | 0.31 | 0.38 | 0.54 | 0.62 | 0.50 | 0.73 | 0.367 |
| window-400-header-qwen3-0.6b | 1,236 | hybrid | 0.38 | 0.38 | 0.54 | 0.69 | 0.42 | 0.77 | 0.440 |
| window-400-header-qwen3-0.6b | 1,236 | reranked | 0.31 | 0.46 | 0.62 | 0.69 | 0.54 | 0.77 | 0.428 |

### engineering

| Configuration | Chunks | Mode | S@1 | S@3 | S@6 | S@10 | Recall@6 | Recall@20 | MRR |
|---|---|---|---|---|---|---|---|---|---|
| window-400-header | 2,435 | dense | 0.59 | 0.93 | 1.00 | 1.00 | 0.96 | 1.00 | 0.767 |
| window-400-header | 2,435 | hybrid | 0.63 | 0.89 | 0.96 | 0.96 | 0.93 | 1.00 | 0.775 |
| window-400-header | 2,435 | reranked | 0.70 | 0.89 | 0.96 | 1.00 | 0.91 | 1.00 | 0.820 |
| window-200-header | 4,070 | dense | 0.56 | 0.81 | 0.96 | 1.00 | 0.94 | 0.98 | 0.721 |
| window-200-header | 4,070 | hybrid | 0.67 | 0.85 | 0.96 | 0.96 | 0.93 | 0.98 | 0.772 |
| window-200-header | 4,070 | reranked | 0.59 | 0.85 | 1.00 | 1.00 | 0.96 | 0.98 | 0.749 |
| window-320-header | 2,744 | dense | 0.63 | 0.89 | 1.00 | 1.00 | 0.96 | 1.00 | 0.770 |
| window-320-header | 2,744 | hybrid | 0.63 | 0.89 | 0.96 | 0.96 | 0.93 | 1.00 | 0.776 |
| window-320-header | 2,744 | reranked | 0.70 | 0.89 | 0.96 | 1.00 | 0.91 | 1.00 | 0.819 |
| semantic-p90-b0-header | 3,002 | dense | 0.52 | 0.85 | 0.93 | 0.96 | 0.89 | 0.96 | 0.700 |
| semantic-p90-b0-header | 3,002 | hybrid | 0.59 | 0.81 | 0.93 | 0.96 | 0.89 | 1.00 | 0.725 |
| semantic-p90-b0-header | 3,002 | reranked | 0.63 | 0.85 | 0.96 | 1.00 | 0.91 | 1.00 | 0.773 |
| semantic-p90-b1-header | 3,060 | dense | 0.56 | 0.81 | 0.96 | 1.00 | 0.93 | 1.00 | 0.710 |
| semantic-p90-b1-header | 3,060 | hybrid | 0.56 | 0.89 | 0.93 | 1.00 | 0.91 | 1.00 | 0.726 |
| semantic-p90-b1-header | 3,060 | reranked | 0.70 | 0.89 | 1.00 | 1.00 | 0.94 | 1.00 | 0.822 |
| semantic-p95-b0-header | 2,879 | dense | 0.52 | 0.85 | 0.93 | 0.96 | 0.89 | 0.96 | 0.702 |
| semantic-p95-b0-header | 2,879 | hybrid | 0.56 | 0.81 | 0.93 | 0.96 | 0.89 | 1.00 | 0.710 |
| semantic-p95-b0-header | 2,879 | reranked | 0.63 | 0.85 | 0.96 | 1.00 | 0.91 | 1.00 | 0.773 |
| semantic-p95-b1-header | 2,884 | dense | 0.56 | 0.89 | 0.96 | 0.96 | 0.93 | 1.00 | 0.713 |
| semantic-p95-b1-header | 2,884 | hybrid | 0.59 | 0.81 | 0.93 | 0.96 | 0.89 | 1.00 | 0.734 |
| semantic-p95-b1-header | 2,884 | reranked | 0.70 | 0.89 | 1.00 | 1.00 | 0.94 | 1.00 | 0.822 |
| window-400-header-qwen3-0.6b | 2,313 | dense | 0.74 | 0.93 | 0.96 | 1.00 | 0.94 | 1.00 | 0.833 |
| window-400-header-qwen3-0.6b | 2,313 | hybrid | 0.74 | 0.85 | 0.96 | 0.96 | 0.93 | 1.00 | 0.812 |
| window-400-header-qwen3-0.6b | 2,313 | reranked | 0.70 | 0.93 | 0.96 | 1.00 | 0.91 | 1.00 | 0.823 |

### northwind

| Configuration | Chunks | Mode | S@1 | S@3 | S@6 | S@10 | Recall@6 | Recall@20 | MRR |
|---|---|---|---|---|---|---|---|---|---|
| window-400-header | 132 | dense | 0.74 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.855 |
| window-400-header | 132 | hybrid | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.877 |
| window-400-header | 132 | reranked | 0.96 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.978 |
| window-200-header | 133 | dense | 0.74 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.855 |
| window-200-header | 133 | hybrid | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.877 |
| window-200-header | 133 | reranked | 0.96 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.978 |
| window-320-header | 132 | dense | 0.74 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.855 |
| window-320-header | 132 | hybrid | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.877 |
| window-320-header | 132 | reranked | 0.96 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.978 |
| semantic-p90-b0-header | 134 | dense | 0.74 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.855 |
| semantic-p90-b0-header | 134 | hybrid | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.877 |
| semantic-p90-b0-header | 134 | reranked | 0.96 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.978 |
| semantic-p90-b1-header | 134 | dense | 0.74 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.855 |
| semantic-p90-b1-header | 134 | hybrid | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.877 |
| semantic-p90-b1-header | 134 | reranked | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.000 |
| semantic-p95-b0-header | 133 | dense | 0.74 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.855 |
| semantic-p95-b0-header | 133 | hybrid | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.877 |
| semantic-p95-b0-header | 133 | reranked | 0.96 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.978 |
| semantic-p95-b1-header | 133 | dense | 0.74 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.855 |
| semantic-p95-b1-header | 133 | hybrid | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.877 |
| semantic-p95-b1-header | 133 | reranked | 0.96 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.978 |
| window-320-header+llm (partial) | 132 | dense | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.949 |
| window-320-header+llm (partial) | 132 | hybrid | 0.87 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.935 |
| window-320-header+llm (partial) | 132 | reranked | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.000 |
| semantic-best-header+llm (partial) | 133 | dense | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.949 |
| semantic-best-header+llm (partial) | 133 | hybrid | 0.87 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.935 |
| semantic-best-header+llm (partial) | 133 | reranked | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.000 |
| window-400-header-qwen3-0.6b | 132 | dense | 0.96 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.978 |
| window-400-header-qwen3-0.6b | 132 | hybrid | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.949 |
| window-400-header-qwen3-0.6b | 132 | reranked | 0.96 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.978 |

### sec-10k

| Configuration | Chunks | Mode | S@1 | S@3 | S@6 | S@10 | Recall@6 | Recall@20 | MRR |
|---|---|---|---|---|---|---|---|---|---|
| window-400-header | 1,049 | dense | 0.42 | 0.64 | 0.73 | 0.82 | 0.73 | 0.87 | 0.561 |
| window-400-header | 1,049 | hybrid | 0.47 | 0.69 | 0.80 | 0.87 | 0.80 | 0.91 | 0.596 |
| window-400-header | 1,049 | reranked | 0.62 | 0.80 | 0.87 | 0.91 | 0.87 | 0.91 | 0.724 |
| window-200-header | 2,383 | dense | 0.38 | 0.67 | 0.89 | 0.91 | 0.89 | 0.96 | 0.555 |
| window-200-header | 2,383 | hybrid | 0.44 | 0.71 | 0.84 | 0.93 | 0.84 | 0.96 | 0.607 |
| window-200-header | 2,383 | reranked | 0.56 | 0.76 | 0.84 | 0.91 | 0.84 | 0.96 | 0.674 |
| window-320-header | 1,363 | dense | 0.38 | 0.64 | 0.71 | 0.78 | 0.71 | 0.84 | 0.534 |
| window-320-header | 1,363 | hybrid | 0.44 | 0.69 | 0.76 | 0.84 | 0.76 | 0.93 | 0.581 |
| window-320-header | 1,363 | reranked | 0.56 | 0.76 | 0.84 | 0.89 | 0.84 | 0.93 | 0.683 |
| semantic-p90-b0-header | 1,473 | dense | 0.33 | 0.56 | 0.71 | 0.76 | 0.71 | 0.91 | 0.469 |
| semantic-p90-b0-header | 1,473 | hybrid | 0.40 | 0.64 | 0.76 | 0.80 | 0.76 | 0.87 | 0.544 |
| semantic-p90-b0-header | 1,473 | reranked | 0.53 | 0.71 | 0.80 | 0.84 | 0.80 | 0.87 | 0.642 |
| semantic-p90-b1-header | 1,493 | dense | 0.49 | 0.73 | 0.84 | 0.87 | 0.84 | 0.96 | 0.612 |
| semantic-p90-b1-header | 1,493 | hybrid | 0.53 | 0.71 | 0.89 | 0.93 | 0.89 | 0.96 | 0.652 |
| semantic-p90-b1-header | 1,493 | reranked | 0.56 | 0.82 | 0.89 | 0.91 | 0.89 | 0.96 | 0.689 |
| semantic-p95-b0-header | 1,347 | dense | 0.38 | 0.58 | 0.67 | 0.73 | 0.67 | 0.87 | 0.493 |
| semantic-p95-b0-header | 1,347 | hybrid | 0.38 | 0.64 | 0.73 | 0.80 | 0.73 | 0.89 | 0.517 |
| semantic-p95-b0-header | 1,347 | reranked | 0.60 | 0.76 | 0.82 | 0.87 | 0.82 | 0.89 | 0.689 |
| semantic-p95-b1-header | 1,367 | dense | 0.53 | 0.71 | 0.76 | 0.82 | 0.76 | 0.91 | 0.628 |
| semantic-p95-b1-header | 1,367 | hybrid | 0.49 | 0.69 | 0.84 | 0.91 | 0.84 | 0.96 | 0.619 |
| semantic-p95-b1-header | 1,367 | reranked | 0.58 | 0.78 | 0.84 | 0.89 | 0.84 | 0.96 | 0.694 |
| window-400-header-qwen3-0.6b | 1,132 | dense | 0.47 | 0.64 | 0.69 | 0.73 | 0.69 | 0.87 | 0.556 |
| window-400-header-qwen3-0.6b | 1,132 | hybrid | 0.47 | 0.60 | 0.80 | 0.87 | 0.80 | 0.96 | 0.576 |
| window-400-header-qwen3-0.6b | 1,132 | reranked | 0.53 | 0.76 | 0.87 | 0.91 | 0.87 | 0.96 | 0.660 |

## Sweeps

RRF k with and without the re-ranker, and how many fused passages the re-ranker reads, on the baseline and the best configuration measured on every collection. Scores are pooled over all questions; the app runs RRF k 60 with 20 candidates.

| Configuration | RRF k | Re-rank candidates | Mode | Questions | S@1 | S@6 | MRR | books MRR | engineering MRR | northwind MRR | sec-10k MRR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| window-400-header | 10 | 20 | hybrid | 108 | 0.57 | 0.87 | 0.690 | 0.521 | 0.775 | 0.877 | 0.592 |
| window-400-header | 10 | 20 | reranked | 108 | 0.69 | 0.88 | 0.773 | 0.484 | 0.820 | 0.978 | 0.724 |
| window-400-header | 30 | 20 | hybrid | 108 | 0.57 | 0.86 | 0.691 | 0.523 | 0.775 | 0.877 | 0.594 |
| window-400-header | 30 | 20 | reranked | 108 | 0.69 | 0.88 | 0.773 | 0.484 | 0.820 | 0.978 | 0.724 |
| window-400-header | 60 | 20 | hybrid | 108 | 0.57 | 0.86 | 0.692 | 0.523 | 0.775 | 0.877 | 0.596 |
| window-400-header | 60 | 20 | reranked | 108 | 0.69 | 0.88 | 0.773 | 0.484 | 0.820 | 0.978 | 0.724 |
| window-400-header | 100 | 20 | hybrid | 108 | 0.56 | 0.86 | 0.687 | 0.523 | 0.775 | 0.877 | 0.585 |
| window-400-header | 100 | 20 | reranked | 108 | 0.69 | 0.88 | 0.773 | 0.484 | 0.820 | 0.978 | 0.724 |
| window-400-header | 60 | 10 | reranked | 108 | 0.70 | 0.89 | 0.779 | 0.488 | 0.813 | 0.978 | 0.740 |
| window-400-header | 60 | 40 | reranked | 108 | 0.69 | 0.89 | 0.774 | 0.503 | 0.819 | 0.978 | 0.720 |
| window-320-header | 10 | 20 | hybrid | 108 | 0.55 | 0.82 | 0.672 | 0.413 | 0.776 | 0.877 | 0.580 |
| window-320-header | 10 | 20 | reranked | 108 | 0.65 | 0.89 | 0.753 | 0.461 | 0.819 | 0.978 | 0.683 |
| window-320-header | 30 | 20 | hybrid | 108 | 0.55 | 0.82 | 0.672 | 0.410 | 0.776 | 0.877 | 0.581 |
| window-320-header | 30 | 20 | reranked | 108 | 0.65 | 0.89 | 0.753 | 0.461 | 0.819 | 0.978 | 0.683 |
| window-320-header | 60 | 20 | hybrid | 108 | 0.55 | 0.82 | 0.672 | 0.412 | 0.776 | 0.877 | 0.581 |
| window-320-header | 60 | 20 | reranked | 108 | 0.65 | 0.89 | 0.753 | 0.461 | 0.819 | 0.978 | 0.683 |
| window-320-header | 100 | 20 | hybrid | 108 | 0.55 | 0.82 | 0.671 | 0.412 | 0.776 | 0.877 | 0.577 |
| window-320-header | 100 | 20 | reranked | 108 | 0.65 | 0.89 | 0.753 | 0.461 | 0.819 | 0.978 | 0.683 |
| window-320-header | 60 | 10 | reranked | 108 | 0.65 | 0.89 | 0.745 | 0.438 | 0.812 | 0.978 | 0.674 |
| window-320-header | 60 | 40 | reranked | 108 | 0.64 | 0.89 | 0.749 | 0.514 | 0.815 | 0.978 | 0.659 |

## Embedder comparison

The same chunking embedded by each model, each its own index. Latency is the median wall time of one search on this machine (CPU), embedding the question included. The suggested MIN_RELEVANCE is halfway between the highest off-topic and the lowest answerable best similarity, the way 0.58 was chosen; here each question is searched in its own collection.

| Index | Embedder | Dimension | Chunks | Build s | Embedding s | Median query ms (dense) | Median ms (re-ranked) | Install footprint | Suggested MIN_RELEVANCE |
|---|---|---|---|---|---|---|---|---|---|
| window-400-header | `BAAI/bge-small-en-v1.5` | 384 | 4,800 | 317 | 301 | 10.9 | 555.3 | model 67 MB | 0.56 |
| window-400-header-qwen3-0.6b | `Qwen/Qwen3-Embedding-0.6B` | 1024 | 4,813 | 1142 | 1119 | 148.8 | 621.1 | model 1,207 MB + 770 MB of packages | 0.37 |

Install footprint: model files on disk, plus, for the sentence-transformers models, the 22 packages the extra adds (torch, scipy, transformers the largest), measured on this machine (Darwin arm64, Python 3.12.15). The image installs Linux wheels, whose torch differs in size; this is an estimate, no image was built. bge-small's model is baked into the image today (Dockerfile).

Re-ranked scores per collection:

| Index | books S@6 / MRR | engineering S@6 / MRR | northwind S@6 / MRR | sec-10k S@6 / MRR |
|---|---|---|---|---|
| window-400-header | 0.54 / 0.484 | 0.96 / 0.820 | 1.00 / 0.978 | 0.87 / 0.724 |
| window-400-header-qwen3-0.6b | 0.62 / 0.428 | 0.96 / 0.823 | 1.00 / 0.978 | 0.87 / 0.660 |

### window-400-header

Best dense similarity: answerable min 0.589, median 0.773; off-topic max 0.541; in-domain unanswerable max 0.716.

| Threshold | Answerable kept | Off-topic blocked | In-domain unanswerable blocked |
|---|---|---|---|
| 0.40 | 108/108 | 1/6 | 0/9 |
| 0.45 | 108/108 | 3/6 | 0/9 |
| 0.50 | 108/108 | 4/6 | 0/9 |
| 0.55 | 108/108 | 6/6 | 0/9 |
| 0.60 | 106/108 | 6/6 | 0/9 |
| 0.65 | 101/108 | 6/6 | 0/9 |
| 0.70 | 93/108 | 6/6 | 6/9 |

### window-400-header-qwen3-0.6b

Best dense similarity: answerable min 0.470, median 0.718; off-topic max 0.266; in-domain unanswerable max 0.638.

| Threshold | Answerable kept | Off-topic blocked | In-domain unanswerable blocked |
|---|---|---|---|
| 0.15 | 108/108 | 0/6 | 0/9 |
| 0.20 | 108/108 | 3/6 | 0/9 |
| 0.25 | 108/108 | 5/6 | 0/9 |
| 0.30 | 108/108 | 6/6 | 0/9 |
| 0.35 | 108/108 | 6/6 | 0/9 |
| 0.40 | 108/108 | 6/6 | 1/9 |
| 0.45 | 108/108 | 6/6 | 1/9 |
| 0.50 | 107/108 | 6/6 | 3/9 |
| 0.55 | 107/108 | 6/6 | 5/9 |
| 0.60 | 100/108 | 6/6 | 7/9 |

## Held-out set (run once)

eval/heldout.jsonl, scored once per milestone on the chosen configuration's index, the same way as above (`--heldout`). Restricted questions are left out.

### books (held out)

| Configuration | Chunks | Mode | S@1 | S@3 | S@6 | S@10 | Recall@6 | Recall@20 | MRR |
|---|---|---|---|---|---|---|---|---|---|
| window-400-header | 1,184 | dense | 0.20 | 0.20 | 0.60 | 0.60 | 0.60 | 0.60 | 0.273 |
| window-400-header | 1,184 | hybrid | 0.20 | 0.20 | 0.20 | 0.60 | 0.20 | 1.00 | 0.249 |
| window-400-header | 1,184 | reranked | 0.20 | 0.40 | 0.40 | 0.40 | 0.40 | 1.00 | 0.300 |

### engineering (held out)

| Configuration | Chunks | Mode | S@1 | S@3 | S@6 | S@10 | Recall@6 | Recall@20 | MRR |
|---|---|---|---|---|---|---|---|---|---|
| window-400-header | 2,435 | dense | 0.67 | 0.83 | 0.83 | 0.83 | 0.83 | 1.00 | 0.722 |
| window-400-header | 2,435 | hybrid | 0.67 | 0.67 | 0.83 | 0.83 | 0.83 | 1.00 | 0.694 |
| window-400-header | 2,435 | reranked | 0.50 | 0.83 | 1.00 | 1.00 | 1.00 | 1.00 | 0.667 |

### northwind (held out)

| Configuration | Chunks | Mode | S@1 | S@3 | S@6 | S@10 | Recall@6 | Recall@20 | MRR |
|---|---|---|---|---|---|---|---|---|---|
| window-400-header | 132 | dense | 0.86 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.905 |
| window-400-header | 132 | hybrid | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.000 |
| window-400-header | 132 | reranked | 0.86 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.929 |
