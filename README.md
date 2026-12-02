# plan-benefits-copilot

A RAG copilot that answers questions about public US health-plan documents with a citation on every
sentence, looks up billing codes by exact match, and asks which plan you mean when it can't tell.

## Problem

Members and call-center agents ask things like "what's my ER copay?", "what does CO-45 on my EOB mean?"
or "when can I sign up for Part B?". The answers are in long PDFs (Summary of Benefits and Coverage
documents, the 128-page *Medicare & You* handbook) and in code lists. A general chatbot gets the
risky parts wrong: it mixes up plans, invents dollar amounts, and fuzzy-matches codes. This project makes
those failure modes explicit and measures them.

## Approach

```
question ──► router (llm.complete → Route{intent, plan, codes})
              │
              ├─ code_lookup ──────► exact dict lookup in HCPCS II / CARC / RARC (never fuzzy)
              ├─ ambiguous ────────► "Which plan is this about?"
              ├─ out_of_scope ─────► polite refusal
              └─ benefit_question ─► semantic cache, scoped by (intent, plan)
                                       │ miss
                                       ▼
                                     BM25 + dense (within that plan only)
                                     → reciprocal rank fusion → llm.rerank → top k
                                       ▼
                                     generate: each sentence cites one [chunk_id]
                                       ▼
                                     verify each sentence against its cited chunk
                                     (cheap 2nd llm.complete); unsupported sentences are dropped
```

- **Router guardrails.** Codes the router returns are kept only if they literally appear in the question.
  A `benefit_question` with no plan becomes `ambiguous`. A `code_lookup` with no code becomes `ambiguous`.
- **Section-aware chunking** (`ingest.py`). SBCs use a federally mandated template, so the chunker splits
  on its fixed headings ("What is the overall deductible?", "If you need immediate medical attention",
  ...). The Medicare handbook is split on the PDF's own bookmark outline. Sections longer than 180 words
  are split into equal windows. Chunk ids look like `nyship_hmo210:emergency:0`.
- **Plan-scoped semantic cache.** The cache key is `(intent, plan)`, and cosine similarity is checked only
  inside that scope. A cached answer for one plan cannot be served for another plan. The similarity
  threshold is a parameter (`SemanticCache(threshold)`), tuned on the dev split along with RRF k and top-k.
- **One model file.** Every model call goes through `llm.py` (`complete`, `embed`, `rerank`). No weights
  are changed anywhere: no fine-tuning, no LoRA.

## Data

These are public files, listed with URLs and hashes in [`data/SOURCES.md`](data/SOURCES.md):
- *Medicare & You 2027* (CMS)
- 3 SBCs: the CMS sample PPO, NYSHIP Highmark HMO 210 (2026) and NJ SHBP Aetna Select HMO 10 (2026)
- the CMS October 2026 HCPCS Level II file (8,770 codes)
- the X12 CARC (408) and RARC (1,225) lists

Ingest produces 580 chunks: 501 Medicare, 24 to 28 per SBC.

## Evaluation (`python run.py`)

Everything in the results table comes from `results/metrics.json`. `run.py` also writes the table itself
to `results/summary.md`, so numbers are pasted, never retyped.

**Protocol**
- **Dev/test split.** Each gold item and cache pair has a `split` field, assigned by stratifying on
  intent × slice × plan (about 35% dev). Three knobs are tuned on dev only:
  - RRF k: maximize dev hybrid nDCG@10 over {10, 30, 60, 100}.
  - Generation top-k: the smallest of {3, 5, 8} whose dev context recall is within 0.02 of k = 8.
  - Cache threshold: maximize dev (hit rate − same-plan false-hit rate); ties go to the stricter value.

  Every reported number is on the held-out test split. The chosen values and the full dev grid are in
  `metrics.json → config`. The 20 judge labels are never used for tuning.
- **Uncertainty.** Every rate and mean has a percentile bootstrap 95% CI from 1,000 resamples (seed 0).
  Deltas are paired: both systems are resampled on the same questions. Groundedness is resampled by
  question, not by sentence.
- **Baselines, reported as deltas.**
  - *BM25 only* vs hybrid + rerank, on per-question recall@10 and nDCG@10.
  - *No router* vs the router: the baseline sends every question to RAG over all four documents. For
    ambiguous and out-of-scope questions it gets credit for any decline, which is generous to it.
  - *Unscoped cache* (key ignores the plan) vs the plan-scoped cache: counts how many cross-plan
    false hits the unscoped cache actually serves on the test pairs.
- **Easy vs hard slices.** The 13 hard items (`slice: "hard"`, with a `hard_type`) cover:
  - table-only facts the PDF flattening mangled: mail-order copays split across a page break, and
    coverage-example totals detached from the person's name
  - questions that need two chunks
  - near-duplicate benefits in the same table row: in- vs out-of-network, PCP vs specialist, ER with vs
    without a referral
  - a plan reference that matches two plans ("my state employee HMO")
  - partial or misspelled codes (`A002`, `N-130`, lowercase `j1941`)

  SBC-only retrieval is close to ceiling because each SBC has only ~25 chunks. It is reported, but
  labeled as the easy case.

| File | Contents |
|---|---|
| `eval/gold.jsonl` | 58 questions (21 dev / 37 test). Easy: 28 `benefit_question` (10 Medicare, 6 per SBC), 7 `code_lookup` (one code doesn't exist), 5 `ambiguous`, 5 `out_of_scope`. Hard: 9 benefit, 3 code, 1 ambiguous. Benefit items list the relevant chunk ids and the strings the answer must contain. Every expected string was checked to appear in its cited chunks. |
| `eval/cache_pairs.jsonl` | 32 pairs (12 dev / 20 test): 12 paraphrases (should hit), 8 same-plan near-misses (should miss), 12 cross-plan pairs (6 identical questions, 6 that name different plans; must miss) |
| `eval/judge_labels.jsonl` | 20 (sentence, chunk) pairs labeled supported / unsupported (11 / 9), all held out |

### Results

One full run, held-out test split. The n column is the test-split count; these samples are small, so read
the intervals before the point estimates. Proportions use Wilson 95% intervals (honest at 0/n and n/n);
deltas and nDCG use a paired percentile bootstrap (1,000 resamples).

| Metric (held-out test split) | n | Value [95% CI] |
|---|---|---|
| **Δ nDCG@10, hybrid+rerank − BM25** (paired) | 24 | 0.02 [-0.01, 0.06] |
| **Δ recall@10, hybrid+rerank − BM25** (paired) | 24 | 0.00 [0.00, 0.00] |
| **Δ handled correctly, router − no router** (paired) | 37 | 0.43 [0.27, 0.59] |
| **Cross-plan false-hit rate, unscoped cache (baseline)** | 8 | 0.50 [0.22, 0.78] |
| nDCG@10, BM25 / hybrid+rerank, all | 24 / 24 | 0.83 [0.74, 0.92] / 0.85 [0.76, 0.93] |
| nDCG@10, BM25 / hybrid+rerank, hard slice | 6 / 6 | 0.74 [0.51, 0.94] / 0.78 [0.62, 0.95] |
| nDCG@10, BM25 / hybrid+rerank, Medicare (501 chunks) | 7 / 7 | 0.90 [0.79, 1.00] / 0.89 [0.76, 1.00] |
| nDCG@10, BM25 / hybrid+rerank, SBC (easy: ~25 chunks per plan) | 17 / 17 | 0.81 [0.69, 0.92] / 0.83 [0.71, 0.94] |
| Benefit answer accuracy, easy / hard | 18 / 6 | 1.00 [0.82, 1.00] / 1.00 [0.61, 1.00] |
| Routing accuracy | 37 | 1.00 [0.91, 1.00] |
| Groundedness (supported sentences) | 26 | 1.00 [0.87, 1.00] |
| Cache hit rate / same-plan false-hit rate | 7 / 5 | 0.00 [0.00, 0.35] / 0.00 [0.00, 0.43] |
| Judge agreement / Cohen's κ | 20 / 20 | 1.00 [0.84, 1.00] / 1.00 [1.00, 1.00] |
| Cross-plan false hits served, unscoped vs scoped | 8 | 4 vs 0 (scoped = 0 by construction) |
| Latency | – | not measured: answers were replayed from stored agent outputs (see bridge.py) |

Tuned on dev only: RRF k = 60, top-k = 8, cache threshold = 0.99.

**How this run was produced.** No API key was used. Every `llm.complete` call was answered by Claude
running as Claude Code agents, through the record-and-replay bridge in `bridge.py`: Claude Haiku for
routing and citation checks (143 calls), Claude Sonnet for answer generation (74 calls), 217 calls in
total, each stored with its model in `.bridge/answers/`. The agents saw only the request text (system
prompt, user prompt, output schema), never the gold set. Embeddings are `BAAI/bge-small-en-v1.5` and the
reranker is `cross-encoder/ms-marco-MiniLM-L-6-v2`, both off the shelf and run locally. `python run.py`
replays the stored answers and reproduces these numbers exactly.

**What the numbers say.**
- **The router is the win.** Sending every question through RAG over all documents handles 57% of the
  test questions; routing first handles all 37 (Δ +0.43, interval 0.27 to 0.59). The gap comes from
  ambiguous and out-of-scope questions, and from code lookups that RAG can only paraphrase.
- **Hybrid retrieval plus reranking barely beats BM25 here** (Δ nDCG@10 +0.02, interval crosses 0). These
  documents are full of exact terms (copay, deductible, dollar amounts) that BM25 already matches. Plain
  hybrid without the reranker scored 0.88 on the same questions.
- **An embedding-only cache is unsafe with a small embedding model.** On dev, no threshold separated
  paraphrases from same-plan near-misses ("ER copay" vs "urgent care copay"): every threshold that served
  a paraphrase also served a wrong answer, so tuning switched the cache off (threshold 0.99, 0 hits). The
  unscoped baseline also served 4 of 8 cross-plan pairs the wrong plan's answer; scoping by plan removes
  that by construction.
- **Perfect scores on a small set are not perfect systems.** Routing, answer accuracy, groundedness and
  judge agreement are all 100% here, but with these n the intervals only say routing accuracy is likely
  above 91% and hard-slice accuracy above 61%. Dev accuracy was 95% (20 of 21).

Other breakdowns are in `metrics.json`: dense and plain hybrid modes, per-intent accuracy, the no-router
accuracy, estimated tokens and LLM calls per query, and dev accuracy for reference. Figures:
`results/retrieval.png`, `results/routing_confusion.png`, `results/cache_sweep.png`.

**True by construction, not measured wins.** These hold because of how the code is written. They are
covered by `test_smoke.py`, not counted as results:
- Code lookup is an exact dictionary match, so it can't return a near-miss code. What *is* measured is
  whether the router extracts the right code string; see the code rows of per-intent accuracy.
- The scoped cache serves 0 cross-plan answers, because the plan is part of the key. The measured
  number is the unscoped baseline's false-hit rate.
- A benefit question with no plan always gets the clarifying question (router guardrail).
- Every sentence in a final answer cites a retrieved chunk. Sentences that fail verification are dropped.

### Where it breaks

These are the failure modes the hard slice is built to probe. After a real run,
[`results/failures.md`](results/failures.md) holds the 5–8 most instructive test-split misses, with
what the system did and a mechanical *why*.
- **Flattened tables.** pypdf reads SBC tables row by row, so a cell that wraps onto the next page lands
  after the page footer. Examples: NYSHIP's mail-order copay `$60/$120/$120`, and coverage-example totals
  ("The total Peg would pay is $110") separated from the scenario names. The fact is in the chunk, but
  it's detached from its label.
- **Near-duplicates live in one chunk.** In- and out-of-network costs, and PCP vs specialist, sit in the
  same table row. Retrieval can't separate them, so generation has to pick the right cell.
- **Exact match costs recall.** `N-130` gets "no exact match" even though the user almost certainly means
  RARC `N130`. Building the hard slice also exposed a real bug: lookup used to strip any `X-` prefix, so
  `N-130` returned CARC 130 from the wrong code list. It now strips only the X12 group codes (CO, PR,
  OA, PI, CR).
- **Grading is string matching**, so a correct paraphrase ("thirty-five dollars") counts as a miss.

## Run it

Use Python 3.11+.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
data/fetch.sh            # downloads the X12 code pages (not committed); other files are in data/raw
pytest test_smoke.py     # works now: deterministic fakes stand in for llm.py
python run.py            # replays the stored answers in .bridge/answers/ (or queues new requests)
pytest                   # after a run, also replays results/regressions.jsonl
```

### How `llm.py` is wired

`complete` is a record-and-replay bridge, so the project runs without an API key:

```bash
python run.py                                    # replays stored answers; unanswered requests go to .bridge/pending/
python bridge.py status                          # what is pending, grouped by prompt
python bridge.py batch --model haiku --size 20   # pending requests -> .bridge/batches/*.json
# an LLM answers each batch file into <batch>.out.json (here: Claude Code agents, one per batch)
python bridge.py ingest                          # validates every answer against its schema, files it with its model
python run.py                                    # repeat until nothing is pending
```

A run usually takes three rounds (route, then generate, then verify each sentence). `embed` and `rerank`
run locally with sentence-transformers. To use a paid API instead, replace the body of `complete` with a
real chat call that returns a validated Pydantic object when `schema` is given; nothing else changes.
Corpus embeddings are cached in `data/processed/embeddings.npz`; delete it if you switch embedding models.
`count_tokens` is a chars/4 estimate.

## Caveats

- **The model answers came from Claude agents, not an API.** They followed the same system prompts and
  schemas an API call would get, but there is no sampling temperature, no API latency and no billed token
  count, so latency is not reported and cost is a chars/4 estimate. Claude also helped draft the gold
  labels, so same-family agreement may flatter the judge and the answers.
- **Small eval.** The test split has 37 questions (24 benefit), 20 cache pairs and 20 judge labels. The CIs
  will be wide; a delta whose CI crosses 0 is not evidence either way.
- **Gold labels were drafted by one person, with AI help**, from the source text. They have not been
  independently double-annotated.
- **PDF text extraction is lossy.** SBC tables are flattened, and the NYSHIP exclusions list is missing from
  the text layer.
- **Answer accuracy doesn't penalize extra wrong content.** The groundedness check covers part of that.
- **Not real member data.** These are public plan summaries, not anyone's actual coverage. An SBC is a
  summary, and the plan document controls.
- **Code descriptions are stored as published.** Terminated (HCPCS) and deactivated (CARC/RARC) codes are
  flagged, not removed.

## Layout

```
llm.py             the only model-facing file: replayed complete, local embed and rerank
bridge.py          record-and-replay bridge: status, batch, ingest
.bridge/answers/   every stored model answer, with the model that wrote it
ingest.py          PDFs/code lists → chunks.jsonl + codes.json
retrieve.py        BM25, dense, RRF, rerank; always scoped to one plan
copilot.py         router, code lookup, cache, generation, groundedness check
run.py             dev tuning + test eval → metrics.json, summary.md, failures.md, figures
test_smoke.py      full pipeline on deterministic fakes
test_regressions.py replays exported failures against the real model
eval/              gold set, cache pairs, judge labels
data/              raw sources, SOURCES.md, fetch.sh, processed chunks
```
