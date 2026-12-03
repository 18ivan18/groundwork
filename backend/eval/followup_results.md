# Follow-up rewriting

Corpora version: `corpora-v1`. Rewrites by `openai/gpt-oss-20b` with prompt `rewrite-1`, run `2026-12-03-groq-small` (`eval/followup_runs/2026-12-03-groq-small.jsonl`). Embedder `BAAI/bge-small-en-v1.5`, re-ranker `jinaai/jina-reranker-v1-tiny-en`, index of 4800 chunks.

Each follow-up is searched as asked and as rewritten, on the app's active index, as its user and within its collection. **Document@k**: a passage from one of the item's documents is in the top k. **Evidence@k**: such a passage also holds the item's evidence. **Keywords**: how many of the item's expected keywords the rewrite contains.

## Recall

| Searched with | Document@1 | Document@3 | Document@6 | Evidence@1 | Evidence@3 | Evidence@6 |
|---|---|---|---|---|---|---|
| Raw follow-up | 6/10 | 10/10 | 10/10 | 4/10 | 7/10 | 8/10 |
| Rewritten | 8/10 | 10/10 | 10/10 | 5/10 | 7/10 | 10/10 |

## Per item

| Item | Follow-up | Rewrite | Keywords | Raw: document / evidence rank | Rewritten: document / evidence rank |
|---|---|---|---|---|---|
| fu-01 | And how many did Microsoft have? | How many full-time equivalent employees did Microsoft have at the end of fiscal 2026? | 3/3 | 3 / — | 1 / 6 |
| fu-02 | How much of that came from the iPhone? | How much of Apple's total net sales in fiscal 2026 came from the iPhone? | 3/3 | 1 / 1 | 1 / 1 |
| fu-03 | And what about the year before? | What was Microsoft's effective tax rate for fiscal 2025? | 3/3 | 3 / 5 | 1 / 2 |
| fu-04 | How much of it came from Data Center? | How much of NVIDIA's revenue for fiscal year 2026 came from Data Center? | 3/3 | 1 / — | 1 / 4 |
| fu-05 | And how do I get finished ones cleaned up automatically? | How do I get finished Kubernetes Jobs cleaned up automatically? | 3/3 | 2 / 2 | 2 / 2 |
| fu-06 | Is it the same for a ConfigMap? | Is the size limit of a ConfigMap the same as that of an individual Secret? | 2/2 | 1 / 3 | 3 / 4 |
| fu-07 | And its default maxUnavailable? | What is the default maxUnavailable of a Deployment? | 2/2 | 2 / 2 | 1 / 1 |
| fu-08 | How often must the status page be updated during one? | How often must the status page be updated during a SEV1 incident? | 2/2 | 1 / 1 | 1 / 1 |
| fu-09 | Who approves it? | Who approves the ledgerdb failover? | 2/2 | 1 / 1 | 1 / 1 |
| fu-10 | And how much can I claim for meals per day? | (unchanged) | 2/2 | 1 / 1 | 1 / 1 |
