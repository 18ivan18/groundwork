# groundwork

> Formerly **NovaBridge Analyst Q&A**, the EPAM take-home (tag `v1-submission`). It is becoming groundwork, a
> generic knowledge assistant: see `docs/HANDOFF.md`. Until M12 rewrites it, this README describes the
> NovaBridge system.

An internal prototype for a fictional advisory firm. Analysts ask questions about financial filings
and get a short answer with numbered citations they can open and check. When the documents do not
support an answer, it says so and writes none.

![An answer with citations and its sources](docs/screenshot.png)

## Quick start

You need Docker and a key for an LLM provider. Groq has a free tier.

```bash
cp .env.example .env
# In .env, set LLM_API_KEY to a Groq key. backend/conf/models.yaml names the models.
docker compose up --build
```

Open <http://localhost:8080>. The API docs are at <http://localhost:8080/api/docs>. `POST /api/ask`
answers one question; the chat uses conversations (`POST /api/conversations`, `GET /api/conversations`,
`GET /api/conversations/{id}/messages`) and streams each answer as server-sent events from
`POST /api/conversations/{id}/ask/stream`: `rewrite` (follow-ups), `retrieval`, `token`s, then the
checked `answer` (or `error`) and `done`.

The first start builds the images, downloads the corpora (see [Corpora](#corpora)) and indexes them.
Later starts take about 10 seconds. `docker compose down` keeps the volumes and `docker compose down -v`
removes them, uploads included:

| Volume | Holds | If it is deleted |
|---|---|---|
| `pgdata` | The Postgres database: every document, uploads included, with its chunks and vectors | The next start indexes the corpora again. Uploads are gone from the library and must be uploaded again |
| `data` | The corpora (`raw/`), the original files of uploads (`uploads/`) and the saved BM25 indexes (`bm25/`) | The corpora are downloaded and BM25 is built again. Uploads stay searchable, but their original files are gone |
| `ollama` | Models for the optional local LLM | They must be pulled again |

After restoring a database from a backup, restart the API (`docker compose restart api`). It may hold a
BM25 index in memory that includes writes the backup doesn't have, and starting publishes any writes the
backup holds unpublished.

### Local development

Settings come from the same `.env` in the repository root. Requires Docker for Postgres,
[uv](https://docs.astral.sh/uv/) and Node 22.

```bash
docker compose up -d --wait db      # Postgres on port 5434, as in DATABASE_URL
cd backend
uv sync
uv run alembic upgrade head         # applies the migrations
uv run python scripts/ingest.py     # downloads the locked corpora version on the first run
uv run python -m groundwork.ingestion.worker  # in its own terminal: indexes uploads
uv run uvicorn groundwork.main:create_app --factory

cd frontend          # in a second terminal
npm install
npm run dev          # http://localhost:5173, with /api proxied to port 8000
```

### Corpora

The corpora are not in git (D27 in `docs/DECISIONS.md`). All collections are published together as
a **corpora version**: the tarball `corpora-vN.tar.gz`, with each collection's manifest inside, on
the GitHub Release `corpora-vN`. `backend/conf/corpora.lock.json` names the version the code expects,
with its URL and sha256; the scripts read it from `conf/` under the working directory (`backend/`, or
`/app` in the image) and stop if it is missing. `scripts/ingest.py` and the eval scripts download the
locked version into `backend/data/raw/` (ignored by git), check the sha256 and unpack it, then record
the version and every file's sha256 in `data/raw/.corpora-version.json`. They make no request when
the local copy already matches.

They never replace or delete local changes. If a file in `data/raw/` differs from the record, is
missing, or a file was added, they stop and list them: move the edits out, or pack and publish them as
a new corpora version. A `data/raw/` from before the record is kept and recorded if it matches the
locked version byte for byte, and refused otherwise. To iterate on Northwind meanwhile, run with
`GROUNDWORK_CORPORA=local`: nothing is checked, the scripts say so loudly, and the results must not be
labelled with a corpora version.

To make a new corpora version (maintainer only), from `backend/`:

```bash
uv run python scripts/build_corpora.py N     # fetches upstream; needs SEC_USER_AGENT; Northwind from data/raw/
gh release create corpora-vN <tarball> ...   # the command the script prints; publishing is manual
```

Then write the version, the asset's URL
(`https://github.com/18ivan18/groundwork/releases/download/corpora-vN/corpora-vN.tar.gz`) and the
printed sha256 into `conf/corpora.lock.json`. A new corpora version needs an
eval rerun unless the script reports it byte-identical to the local corpora. The CI gate fails until
`eval/baseline.json` names the new version: `uv run python eval/run_eval.py --ci --update-baseline`
rewrites it, and the change is reviewed with the lock.

The retrieval eval and the gate empty and rebuild their own database, the app's name plus `_eval`, so
run one at a time: a second run would empty it under the first. Test and `_eval` databases made before
corpus sync have an older form of migration 0001, which Alembic counts as applied, and must be dropped once
(`dropdb`). The app's database must be recreated too: see "Updating an existing Docker install" below.

## Configuration

Settings for the environment and the API keys are in [.env.example](.env.example), with comments.
Which model does which task is in [backend/conf/models.yaml](backend/conf/models.yaml): its
providers, its models and their prices, and for each task (`answer`, `rewrite`, `route`,
`contextualize`, `judge`, `agent`) a chain of models tried in order. To change a task's model, edit
its chain and restart. The next model in a chain takes over only when one keeps failing with a rate
limit, a server error or a timeout; a model whose provider has no key in `.env` is skipped, with a
warning at startup. `uv run python scripts/llm_smoke.py` (from `backend/`) sends one tiny request
to each model that has a key.

| Provider | In `models.yaml` | Key in `.env` | Status |
|---|---|---|---|
| Groq (default) | `groq-large`, `groq-small` | `LLM_API_KEY` | Tested end to end: answers, streams, tools, structured output |
| Anthropic | `anthropic-large`, `anthropic-small` | `ANTHROPIC_API_KEY` | Unit tests only. Not yet run against the real API |
| Ollama | Add a model on the `ollama` provider, then `docker compose --profile local-llm up --build` and `docker compose exec ollama ollama pull <model>` | none | Compose config validated only. Never run with a model |
| OpenAI | Add a provider with `base_url: https://api.openai.com/v1` | its own setting | Not run. Same adapter as Groq |

Prompts are versioned files, `backend/prompts/<name>/v<N>.md`; the app uses the newest version.
A version never changes once `backend/prompts/versions.lock` holds its hash (a test fails if it
does): a change is a new file. See [docs/PROMPTS.md](docs/PROMPTS.md) for how each version measured.

Each request gets an `X-Request-ID`, and its stages are traced with OpenTelemetry: by default as
JSON lines in `DATA_DIR/traces/spans.jsonl`, one per span, with timings, tokens, cost, model and
prompt version, and never the question or answer text.

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion (uploads: worker service, jobs from Postgres; corpora: corpus sync)"]
        U[Upload] --> J[(Job queue)] --> F[File]
        R[Corpora] --> F --> L[Loader] --> S[Section detection] --> C[Chunker] --> E[Embedder]
        E --> V[(Postgres + pgvector: documents, chunks, vectors)]
        V --> B[(BM25 per index, rebuilt when its generation moves)]
    end
    subgraph Question["Answering a question"]
        Q[Question] --> D[Dense search, top 20]
        Q --> K[BM25 search, top 20]
        D --> R[Reciprocal Rank Fusion, top 20]
        K --> R
        R --> RR[Cross-encoder re-ranker, top 8]
        RR --> G{Relevance gate}
        D -. best dense similarity among the candidates .-> G
        G -- too low --> N[No answer written]
        G -- passes --> P[Prompt with numbered passages] --> M[LLM]
        M --> X{Citation check}
        X -- no valid citation --> N
        X -- valid --> A[Answer and cited sources]
    end
```

- `backend/src/groundwork/`: `ingestion/`, `retrieval/`, `llm/`, `qa/`, `api/`, with `domain/` for
  shared types. `container.py` does the wiring.
- `frontend/src/`: React, with TanStack Query for server state.
- Compose runs `db` (Postgres 16 with pgvector), `migrate` (Alembic) and `ingest` (queues the
  corpora) once, then `worker` (indexes queued files), `api` (uvicorn) and `web` (nginx serving the
  build and proxying `/api`).

## Design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| **Plain Python, no LlamaIndex or LangChain** | Chunking, fusion, the prompt and the citation check are the core of this task, so they should be visible and testable. LlamaIndex would duplicate the LLM adapters and hide the citation logic in its templates. | More code to own |
| **LLM behind an adapter**, chosen in `.env` | Runs free on Groq or Ollama, and tests use a fake | A small interface to maintain |
| **Embedder separate from the LLM** | Anthropic has no embeddings API, so the two cannot share a provider | Two settings instead of one |
| **`bge-small-en-v1.5` through fastembed** | Small ONNX model that is fast on CPU, local and free | 512-token limit, so chunks stay at 400 |
| **Hybrid search with hand-written RRF** | Filings mix exact terms, where BM25 wins, with paraphrased questions, where dense wins. RRF needs no score calibration. | Two indexes to keep in step |
| **Cross-encoder re-ranker** (`jina-reranker-v1-tiny-en`) on the top 20 after RRF | RRF ranks a passage found by both retrievers above any passage found by one, which dropped 6 of the 9 misses. Reading the question and passage together raised R@6 at 400 tokens from 0.83 to 0.92 (HTML) and 0.76 to 0.81 (TXT). Chosen from six fastembed models on recall, speed and license. | About 0.5 s more per question on CPU, and 129 MB more model in the image. `RERANKER_MODEL=` turns it off |
| **Postgres with pgvector as the source of truth** (D16–D19) | Documents, chunks and vectors in one database, with transactions, filters in the vector query and room for the ACL, jobs and conversations. Each chunk index has its own partial HNSW index; BM25 is derived from it and rebuilt when the index's generation moves. | A database to run; Docker Compose starts it |
| **Citations checked on the server** | The model's citations are parsed, invalid numbers dropped, the rest renumbered. No valid citation counts as no answer. | A correct answer with no parsable citation is discarded |
| **Two no-evidence layers** | A similarity gate stops off-topic questions without calling the LLM, and the model can refuse the rest | The gate cannot catch in-domain questions (see below) |
| **Title and section added to indexed text** | Filings say "the Company", so chunks had no link to the company a question names. Stored and cited text stays verbatim. | Slightly more text to embed |
| **SEC EDGAR filings as the corpus** | Real, relevant and public domain | See the limitations on their age. Kept out of git, in a versioned Release (D27) |
| **Uploads as jobs in Postgres** (D21) | Embedding is slow, so the request returns at once and the UI polls. A separate worker claims jobs with `SKIP LOCKED`; a heartbeat lets a job whose worker died be taken back, retried with backoff, then marked `dead`. The corpora are synced by `ingest` before the API starts, not queued | One more service. No broker: Postgres is already there, and the job rate is a few per minute, far below where a table queue strains |
| **Vite, React, shadcn/ui, TanStack Query** | Components live in the repository and can be styled to the design. TanStack Query replaces hand-written loading and polling code. | Tailwind and Radix become dependencies |
| **Models baked into the image** | No download on first start | The embedder is 65 MB and the re-ranker 129 MB. The `api` image is 1.27 GB |
| **`sentence-transformers` and `torch` as an optional extra** | Only needed for the planned embedder comparison, and `torch` alone is about 700 MB | That provider does not work in Docker, and needs `uv sync --extra sentence-transformers` locally |

## Retrieval evaluation

`backend/eval/run_eval.py` runs 45 answerable and 8 unanswerable questions written for these
filings: 21 on the fiscal 2000–2001 TXT filings and 24 on the 2026 HTML ones. Recall@k is the
share of answerable questions whose evidence, from the filing the question names, is in the top k
passages. All six filings are indexed. At the chosen 400 tokens:

| Mode | Questions | R@1 | R@3 | R@6 | R@10 | MRR |
|---|---|---|---|---|---|---|
| **Re-ranked** | TXT filings | 0.62 | 0.67 | 0.81 | 0.81 | 0.676 |
| **Re-ranked** | HTML filings | 0.58 | 0.83 | 0.92 | 0.92 | 0.715 |
| Hybrid | TXT filings | 0.33 | 0.62 | 0.76 | 0.81 | 0.496 |
| Hybrid | HTML filings | 0.58 | 0.79 | 0.83 | 0.83 | 0.684 |
| Dense | TXT filings | 0.33 | 0.57 | 0.71 | 0.76 | 0.484 |
| Dense | HTML filings | 0.54 | 0.71 | 0.75 | 0.88 | 0.642 |
| BM25 | TXT filings | 0.24 | 0.38 | 0.52 | 0.71 | 0.361 |
| BM25 | HTML filings | 0.29 | 0.71 | 0.75 | 0.79 | 0.487 |

With only the TXT filings indexed, hybrid R@6 on the same 21 questions was 0.86 (MRR 0.647). The
2026 filings answer some of the same questions for another year, which pushes the old evidence down.
The 2026 questions were approved by hand, and nothing has been tuned on them.

**Most misses are ranking, not retrieval.** Each retriever passes its top 20 passages to fusion,
and at 400 tokens one of them finds the evidence for 0.96 of the HTML questions and 0.90 of the TXT
ones. Of the 9 questions hybrid misses in the top 6, 6 were among those candidates. RRF puts a
passage found by both retrievers above any passage found by only one, which drops them. Details are
under "Candidates before fusion" in [decisions.md](backend/eval/decisions.md).

**The re-ranker recovers half of them.** A cross-encoder re-orders the top 20 passages after RRF.
At 400 tokens it finds 3 more questions in the top 6 (`a25`, `n24`, `n02`) and loses none, at
about 0.5 s more per search. It reaches the most that 20 candidates allow: the other misses are
not in the fused top 20, or not found at all. The model comparison is in
[decisions.md](backend/eval/decisions.md) under "Re-ranker".

**Tuned:** `CHUNK_TOKENS` stayed at 400, `TOP_K` at 6 (8 since M7, see
[docs/EVALUATION.md](docs/EVALUATION.md)) and `MIN_RELEVANCE` became 0.58. Adding the
indexing header raised hybrid R@6 from 0.76 to 0.86, measured when only the TXT filings were
indexed, so it is not comparable with the table above.

**Read these with care.** One question moves recall by 0.048, most gaps are one or two questions, and
the same questions guided the tuning, so the scores are optimistic. Hybrid is a judgment call rather
than a clear win: at 200 tokens dense scored higher. Details are in
[results.md](backend/eval/results.md) and [decisions.md](backend/eval/decisions.md).

### Answer evaluation

`backend/eval/run_answer_eval.py` asks every question through the real pipeline and checks each
answer against facts written for it ([answer_results.md](backend/eval/answer_results.md), raw
answers in `backend/eval/answer_runs/`). Two runs with `openai/gpt-oss-120b` on Groq, all six
filings indexed, before and with the re-ranker:

| Questions | Answered | Correct | Evidence cited | Answered from the other filing |
|---|---|---|---|---|
| HTML filings (24), with re-ranker | 23 | 23 | 22 | 0 |
| TXT filings (21), with re-ranker | 19 | 17 | 16 | 1 |
| HTML filings (24), before | 23 | 21 | 20 | 1 |
| TXT filings (21), before | 17 | 15 | 15 | 2 |

All 8 unanswerable questions were refused in both runs: the 3 off-topic ones by the relevance gate,
the 5 in-domain ones by the model. No answerable question was refused without a retrieval miss
behind it. With the re-ranker a median answer took 1.5 seconds (0.8 before): retrieval went from
26 ms to 585 ms, and generation stayed at about 0.8 s. Each answer used about 3,000 tokens.

Every answer scored wrong was read. The re-ranker made 4 answers correct (`a25`, `n24`, `m02`,
`n02`) and none wrong. The rest are retrieval misses that the model refused, and old questions with
no year answered from the 2026 filings. The first run had one real error: `a25` reported Apple's
remaining buyback authorization ($114 billion) as the cost of its buybacks, because the HTML loader
drops empty table cells and shifted the figure into the wrong column. With the re-ranker it answered
from a text passage instead, but the loader bug is still open. Each is a single run at temperature
0.1, and "correct" is a pattern match on the expected facts, not a judgment of the whole answer.

With answer prompt v4 and the M4 LLM layer (run `2026-12-03-answer-4`, same model), compared with
the last run on v2 (`2026-11-18-answer-2`) on the same 53 SEC questions:

| SEC questions | Answered | Correct | Evidence cited | Unanswerable refused | Tokens per call | Cost per answer |
|---|---|---|---|---|---|---|
| answer-2 | 42/45 | 39/45 | 39/45 | 8/8 | 3,032 | not recorded |
| answer-4 | 41/45 | 39/45 | 37/45 | 8/8 | 2,836 | $0.0011 |

v4 refused `m25` where v2 had answered with its own (wrong) tax arithmetic; `a07` and `n06` are
still correct but cite a passage without the evidence sentence. Retrieval also changed between the
two runs (M2 and M3), so the difference is not the prompt's alone. Groq's free tier allows 200,000
tokens a day, which the prompt suite and this run used up: the other collections' questions are
not yet measured on v4. Prompt caching is not measured, because no Anthropic run was made (D31).

### Streamed chat (M5)

`backend/eval/run_stream_eval.py` asks 30 answerable first questions (all four collections, the
two contradiction questions included) through `ask/stream` over HTTP as `admin`, then asks them
again in new conversations ([stream_results.md](backend/eval/stream_results.md), run at `f05ce35`
with answer prompt v5 on Groq). Uncached, the first token arrived after a median 1.8 s (p90 2.6 s)
and the answer was done at 1.9 s (p90 2.8 s): `gpt-oss` reasons before it writes, so streaming
saves little, and 0.7 s of it is retrieval. The second pass was served from the answer cache for
29 of 30 questions in a median 11 ms (p90 13 ms); the miss was a reply discarded for citing
nothing, which is not cached by design. 9 of the 30 first-pass answers came from the fallback model
after Groq rate-limited the primary. Highlights were checked by hand on the 40 sources cited
([highlight_check.md](backend/eval/highlight_check.md)): 17 correct, 5 partial, 3 wrong, and 15
with support but nothing highlighted. The deterministic matcher does well on filings and policies
(numbers to match) and misses paraphrased prose: 10 of the 15 misses are in the books.

### The agent (M8, M9)

A question that needs several searches, a calculation or a ticket goes to an agent. A small model routes each question while
plain RAG is already searching, and "Agent mode" in the chat skips that choice.

| Tool | What it does |
|---|---|
| `search_docs` | The same hybrid search as plain RAG, within the filters the user chose |
| `get_passage`, `get_document_outline`, `list_documents` | Read around a passage, or see what there is |
| `calculate` | Arithmetic only, evaluated from the syntax tree |
| `create_ticket`, `remember` | Pause the run and ask. Nothing is created unless the user approves |

Every tool runs as the user who asked, and a restricted document answers exactly as a missing one.
The answer may cite only passages a tool returned. A run stops without an answer at 8 steps, 40,000
tokens or 180 s (`AGENT_*` in `.env`). The router's accuracy and speed are in
[agent_results.md](backend/eval/agent_results.md); the agent has **not yet been compared with plain
RAG** on the multi-hop questions, nor its engines with each other.

`AGENT_ENGINE` picks who runs it: a LangGraph graph (default), the same with a supervisor over a
researcher and a writer, or our own loop, which cannot pause. A paused run is saved in Postgres and
survives a restart. [AGENTS.md](docs/AGENTS.md) compares the three and explains the approval flow.

### MCP

Claude Code, Claude Desktop and other MCP clients can search the library as one user, with that
user's access: see [MCP.md](docs/MCP.md).

## How hallucination is limited

1. **Prompt:** the model may use only the numbered passages, must cite every claim, and must reply
   with a fixed marker if they do not answer the question. Passage text is marked as data, in
   delimiters that uploaded text cannot close.
2. **Relevance gate:** if the best dense similarity among the retrieved candidates is under
   `MIN_RELEVANCE`, the LLM is never called. Re-ranking happens after it and cannot open it.
3. **Citation check:** only passages the answer really cites come back as sources.

**What this cannot guarantee:**

- A citation proves that the passage was retrieved, not that it supports the sentence. The analyst
  still has to check, which is why the sources sit beside the answer.
- The gate only stops off-topic questions (highest score 0.528 against the 0.58 threshold).
  In-domain unanswerable questions score up to 0.716, above the lowest answerable one (0.665), so
  no threshold separates them and they depend on the model refusing.
- A document's false claims can reach an answer. In a test, instructions planted in a passage were
  ignored, but a planted figure was still reported as a conflict with the true one, cited to its real
  passage. It stays traceable, but no prompt can tell a false document from a true one
  ([details](backend/eval/decisions.md#what-prompt-injection-can-still-do)).

## Limitations and next steps

- **Two generations of filings:** the index holds each company's fiscal 2000–2001 10-K (plain text)
  and its 2026 10-K (HTML). A question without a year can get both, with the period of each figure
  stated. There is no period filter yet.
- **Formats:** TXT, Markdown, HTML (inline XBRL included) and PDF with a text layer. Scanned PDFs need OCR, which is not supported.
- **Updating an existing Docker install:** a `data` volume from before the corpora left git has no
  record of its version, so ingest stops if its files differ from the locked version. Remove only its
  corpora, which the next start downloads again; uploads stay:

  ```bash
  docker compose build
  docker compose run --rm --no-deps ingest rm -rf data/raw
  docker compose up
  ```

  A `pgdata` volume from before corpus sync has an older form of migration 0001, which Alembic counts as
  applied, so it must be recreated: `docker compose down`, then `docker volume rm groundwork_pgdata`. Uploads
  are then gone from the library and must be uploaded again; their original files stay in the `data`
  volume.
- **Embedders:** a comparison of `bge-small` with Qwen3-0.6B and harrier-0.6b is planned.
- **Tables:** in HTML a table is kept in one chunk when it fits (88% of them). A longer table, and
  most tables in the TXT filings, can lose the header row in later chunks.
- **Uploads:** they have no ticker, so they appear under "My uploads", not under a company.
- **Rate limits:** Groq's free tier allows roughly 2–3 questions a minute at about 3,000 tokens each,
  and has a daily token cap too. Once it is used up, questions fail with a friendly message until it
  resets, even though small requests still get through.

- **Re-ranking cost:** the cross-encoder adds about 0.5 s to each search on CPU, and its cost grows
  with the number of candidates and their length. A GPU or a hosted re-ranker would cut it.

For production: authentication, a job queue with persisted jobs, a server-based vector store,
faithfulness checks on answers, and monitoring.

## Testing

```bash
cd backend && uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest
cd frontend && npm run lint && npm run typecheck && npm test
```

- **Backend (707 tests):** loaders (TXT, HTML and PDF), chunking, sections, RRF, re-ranking, citations, prompts, settings, the chunk store, corpus sync, the QA service with
  fakes, and the API through `TestClient`. No network or API keys needed. The `db` tests need Postgres
  (`docker compose up -d --wait db`) and are skipped without it, unless `REQUIRE_DB=1`.
- **Frontend (46 tests):** citation rendering, retrieval details, API client errors, response schema checks and upload queue state. These are
  deliberately few. The full flow was checked by hand-written scripts in a real browser rather than
  automated tests in the repository.
- **Retrieval quality:** `eval/run_eval.py`, run by hand, with results committed.
- **Answer quality:** `eval/run_answer_eval.py ask` runs every question through the real LLM, paced
  under the rate limit and resumable, and saves raw answers in `eval/answer_runs/`.
  `eval/run_answer_eval.py score` checks them offline and writes `eval/answer_results.md`.
- CI runs the backend and frontend checks, the retrieval gate (`eval/run_eval.py --ci`) and builds both
  Docker images on every push.

## AI assistance

Everything was built with AI assistance. The full logs of the NovaBridge build are in `ai-logs/` at tag
`v1-submission`; they were removed from the working tree in M0.

- **Claude app:** planning, which produced [the handoff](docs/archive/HANDOFF-novabridge.md) and the designs (at tag `v1-submission`).
- **Claude Code:** the implementation, milestone by milestone, with a review before each next one.

Direction that changed the plan: starting with TXT files and adding other formats gradually, using
fastembed first and deferring the embedder comparison, documenting the prompt-injection limitation
rather than adding a prompt rule that only stops its clumsiest form, and keeping frontend tests few.

Places where generated code was wrong, and how it was caught:

| Problem | Caught by |
|---|---|
| The first real model run answered only 5 of 21 questions. `gpt-oss` writes citations as `【1】`, which the parser missed, so correct answers were discarded. | Running against the real model. Tests with a fake LLM had passed |
| The sentence splitter cut chunks after "Mr." and "Ltd.", separating names from what was said about them. | Reading chunks by hand. Tests had passed |
| An unanswerable eval question was not unanswerable: "data center" does appear in the corpus. | Checking the eval set against the filings |
| Embedding with `sentence-transformers` was about 10 times slower in bfloat16. | Timing it, then forcing float32 |
| The upload dialog lost keyboard focus on closing, and shadcn's dark styles broke the light design on dark-mode systems. | A real browser run and its screenshots. Tests had passed |
| A CI action was pinned to a tag that does not exist, so the first two runs failed. | CI |
