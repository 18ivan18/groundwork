# Chunking

How groundwork splits documents into chunks, what it prepends to them for indexing, which embedder
reads them, and why the active index is what it is. The numbers are from `backend/eval/chunking_results.md`
(M6, corpora `corpora-v1`), written by one command:

    cd backend && uv run --extra sentence-transformers python eval/run_chunking_lab.py

Every configuration in `backend/eval/chunking_matrix.yaml` becomes its own index in the **eval**
database (the app's database name with `_eval`), so the active index is never touched. Indexes are
reused between runs when their spec and the corpora version match, and LLM contexts are cached in
`chunk_contexts`, so a re-run costs only what changed.

## An index

An index is one row in `indexes` (D20): a chunker with its parameters, a contextualizer with its
parameters, and an embedder. Its chunks live in the shared `chunks` table under their own partial
HNSW index (D19). One index is active; every API worker reads which one at each request and moves
to it, BM25 included, and the ingest worker does the same before each job. Admins build, compare,
inspect and activate indexes under **Lab** in the app (`/lab/indexes`, `/lab/compare`,
`/lab/chunks`); building one is a `build_index` job that re-chunks every stored document.

Cited text is always `chunks.text`, verbatim. What a contextualizer adds goes in `chunks.context`:
it is embedded and indexed for BM25 with the chunk, and never shown as part of a quotation.

## Chunkers

Both work section by section and never let a chunk cross a section boundary.

- **window** (`chunk_tokens`, `chunk_overlap`): packs sentences and paragraphs greedily up to the size,
  starting each window `chunk_overlap` tokens before the previous one ended. A unit too large on its
  own is split on lines, then words. This is the packer the app has used since M1.
- **semantic** (`breakpoint` percentile or std, `threshold`, `buffer`, `min_tokens`, `max_tokens`):
  splits each section into sentences (the same boundary rule and abbreviation guard), embeds each
  sentence with `buffer` neighbours either side, and cuts where the cosine distance between
  consecutive sentences is above the document's 90th/95th percentile, or above mean + 1.0/1.5 std.
  Chunks under `min_tokens` merge into a neighbour across the weaker cut; chunks over `max_tokens`
  are re-split by the window packer with no overlap. Each chunk records the distance it was cut at,
  which the chunk viewer shows. Its cost is one extra embedding per sentence at ingest: 41,583
  sentences for the four collections.

## Contextualizers

- **none**: the chunk alone.
- **header**: the document's title and the chunk's heading path. The handoff records it as the
  0.76 → 0.86 gain: filings say "the Company", so without it a chunk has no link to the company a
  question names.
- **llm** (Anthropic's Contextual Retrieval): the `contextualize` task's small model reads the
  document and the chunk and writes one or two sentences situating the chunk. The document goes in
  the system prompt, the cached prefix, so each further chunk of it costs only its own tokens; a
  document above `max_document_tokens` (8,000) is cut to its title, its outline and the enclosing
  section. The context is capped at `max_context_tokens` (80). Prompt: `prompts/contextualize/v1.md`.
  Results are cached in `chunk_contexts` by document text, chunk, prompt version and model.
- **header+llm**: the header, a newline, the LLM context.

**Token budget.** bge-small reads 510 tokens after its special tokens. Every chunk is checked at build
time: header + context + chunk must fit, or the build fails rather than silently truncating. At
400/60 with headers the largest chunk is 433 tokens; contextual indexes use 320-token chunks so an
80-token context still fits.

## Results

Re-ranked (the full pipeline), each question searched in its own collection, restricted questions
left out, as the CI gate does. Only configurations built in full can be the best; a build that
stopped part way is marked partial in the report.

| Collection | 400/header S@1 / S@6 / MRR | Best configuration | S@1 / S@6 / MRR |
|---|---|---|---|
| books (13) | 0.38 / 0.54 / 0.484 | 400/header | same |
| engineering (27) | 0.70 / 0.96 / 0.820 | semantic p95, buffer 1, header | 0.70 / 1.00 / 0.822 |
| northwind (23) | 0.96 / 1.00 / 0.978 | semantic p90, buffer 1, header | 1.00 / 1.00 / 1.000 |
| sec-10k (45) | 0.62 / 0.87 / 0.724 | 400/header | same |

What the numbers say:

- **Chunk size.** 200 tokens is worse wherever there is room to be worse (engineering MRR 0.749 vs
  0.820); 320 is level with 400 on engineering and northwind and worse on books and sec-10k (sec-10k
  MRR 0.683).
- **Semantic vs window at the same size (320).** Semantic is no better on books and sec-10k, a hair
  better on engineering (0.822 vs 0.819), and costs 2.5–4× the build time. The buffer matters more
  than the breakpoint: buffer 1 beats buffer 0 on engineering (0.822 vs 0.773) at either percentile.
- **LLM context.** Measured on northwind only (Ivan's decision: Groq's free tier can't carry the larger
  collections, D25). Northwind is at the ceiling already: header+llm moves one question from rank 2 to
  rank 1. Window 320 header+llm scores 1.00 / 1.00 / 1.000 there, but it was a partial build (the 31
  northwind documents; it stopped on engineering) and it only tied semantic-p90-b1-header, which
  needs no LLM, so it is not named best. It cost 132 calls, 67.8K input and 35.8K output tokens, $0.03 and 12 minutes for 31
  documents; a second index over the same chunks reused 131 cached contexts for $0.0004. Engineering
  (about 1,800 calls, over a million prompt tokens) did not fit Groq's limits and was stopped on its
  first document. **Whether LLM context helps is not settled by this run**; it needs engineering and
  sec-10k, which needs a paid model (#64).
- **Sweeps.** RRF k (10/30/60/100) does not change the re-ranked results at all and moves hybrid by at
  most 0.005 MRR. Re-ranker candidates 10/20/40 give MRR 0.779/0.773/0.774 on the baseline: noise.
  RRF k 60 and 20 candidates stay.

## Embedders

Same 400/60/header chunking, CPU, this machine:

| | bge-small-en-v1.5 | Qwen3-Embedding-0.6B |
|---|---|---|
| Dimension | 384 | 1024 |
| Index build | 317 s | 1,142 s |
| Median dense query | 11 ms | 149 ms |
| Install footprint | 67 MB model | 1,207 MB model + ~770 MB packages (torch) |
| Re-ranked MRR books / eng / northwind / sec-10k | 0.484 / 0.820 / 0.978 / 0.724 | 0.428 / 0.823 / 0.978 / 0.660 |
| Suggested MIN_RELEVANCE | 0.56 | 0.37 |

Qwen3 is 3.6× slower to build, 14× slower per query, about 30× larger to ship, and worse on books and
sec-10k after re-ranking. bge-small stays. The footprint is an estimate from installed packages on
macOS; no image was built (the earlier measurement in `docs/archive/IMPROVEMENTS.md`: torch took the
image from 1.06 GB to 2.57 GB). Late chunking (a stretch goal) needs a long-context embedder with
token-level outputs; neither candidate earned a follow-up, so it was not attempted.

**MIN_RELEVANCE** stays 0.58 for bge-small: the lab's per-collection search suggests 0.56, and both
keep all 108 answerable questions and block all 6 off-topic ones. Neither blocks in-domain
unanswerable questions (best similarity up to 0.716): a similarity threshold can't tell a question
about the right topic that the corpus doesn't answer from one it does.

## The choice

**The active index stays `window-400-header-bge-small`** (window 400/60, header, bge-small). Nothing
in the matrix beats it by more than one question on any collection, and the configurations that tie
or edge it cost more to build (semantic) or to run (LLM context). The held-out set, run once on it,
is below.

**Held-out set** (`eval/heldout.jsonl`, 20 questions set aside in M1 and never tuned on; 18 scored,
the restricted one left out, none on sec-10k), run once on `window-400-header`:

| Collection | Dense S@1 / S@6 / MRR | Hybrid S@1 / S@6 / MRR | Re-ranked S@1 / S@6 / MRR |
|---|---|---|---|
| books (5) | 0.20 / 0.60 / 0.273 | 0.20 / 0.20 / 0.249 | 0.20 / 0.40 / 0.300 |
| engineering (6) | 0.67 / 0.83 / 0.722 | 0.67 / 0.83 / 0.694 | 0.50 / 1.00 / 0.667 |
| northwind (7) | 0.86 / 1.00 / 0.905 | 1.00 / 1.00 / 1.000 | 0.86 / 1.00 / 0.929 |

It agrees with the main set: northwind and engineering are found, and books is the weak
collection whatever the chunking. The sets are small; one question is
0.14–0.20 here.

## Re-running

- One configuration: `--only window-320-header`; some collections: `--collections northwind`.
- `--report-only` rewrites the report from `eval/chunking_runs/lab.jsonl` without building anything.
- `--drop` deletes the lab's indexes from the eval database afterwards.
- `--answer-eval` runs the answer eval on the three best configurations (calls the answer model; mind
  Groq's daily cap).
- Groq's free tier allows 8K tokens per minute: an LLM context for a long document (up to 8,000
  document tokens plus up to 4,096 reply tokens, which gpt-oss spends partly on reasoning) does not
  fit one request there. Large collections need a paid `contextualize` model.
- `--heldout --only <name>` scores `eval/heldout.jsonl`: once per milestone, on the chosen index only.
