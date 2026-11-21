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
                                     → reciprocal rank fusion → llm.rerank → top 5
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
  threshold is a parameter (`--threshold`).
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

Everything in the results table comes from `results/metrics.json`. The eval files are in `eval/`:

| File | Contents |
|---|---|
| `gold.jsonl` | 45 questions: 28 `benefit_question` (10 Medicare, 6 per SBC), 7 `code_lookup` (one is a code that doesn't exist), 5 `ambiguous`, 5 `out_of_scope`. Benefit items list the relevant chunk ids and the strings the answer must contain. Every expected string was checked to appear in its cited chunk text. |
| `cache_pairs.jsonl` | 26 query pairs: 12 paraphrases (should hit), 8 same-plan near-misses such as "specialist copay" vs "primary care copay" (should miss), 6 identical questions about different plans (must miss) |
| `judge_labels.jsonl` | 20 (sentence, chunk) pairs with a supported / unsupported label (11 / 9), used to check the groundedness judge against human labels |

Metrics:
- **Retrieval**: recall@10 and nDCG@10 for BM25, dense, hybrid (RRF) and hybrid + rerank. Results are
  reported overall and split into Medicare and SBC.
- **Routing**: 4×4 confusion matrix and accuracy (a benefit question also needs the right plan to count).
- **Answers**: groundedness (% of generated sentences that the verifier supports) and answer accuracy
  (expected strings present) by intent.
- **Cache**: hit rate vs false-hit rate across thresholds 0.80 to 0.99.
- **Cost and latency**: estimated tokens per query (LLM in/out, embedding, rerank), LLM calls per query,
  and latency p50/p95.
- **Judge agreement**: accuracy and Cohen's κ of the verifier against the 20 human labels.
- **Regressions**: every failing gold case is written to `results/regressions.jsonl`, and
  `test_regressions.py` replays it against the wired model.

### Results

_Placeholders until `python run.py` is run with a real provider. Sample sizes are small; read every number
with its n._

| Metric | n | Value |
|---|---|---|
| Recall@10, BM25 / dense / hybrid / hybrid+rerank, all | 28 | – / – / – / – |
| nDCG@10, BM25 / dense / hybrid / hybrid+rerank, all | 28 | – / – / – / – |
| nDCG@10, hybrid+rerank, Medicare only | 10 | – |
| Routing accuracy | 45 | – |
| Groundedness (supported sentences) | – sentences | – |
| Benefit answer accuracy | 28 | – |
| Code lookup accuracy | 7 | – |
| Cache hit rate / same-plan false-hit rate @ chosen threshold | 12 / 8 | – / – |
| Cross-plan false-hit rate (all thresholds) | 6 | – |
| Judge agreement / Cohen's κ | 20 | – / – |
| Tokens per benefit question (est.), LLM in / out | 28 | – / – |
| Latency p50 / p95 | 45 | – / – |

Figures: `results/retrieval.png`, `results/routing_confusion.png`, `results/cache_sweep.png`.

## Run it

Use Python 3.11+.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
data/fetch.sh            # downloads the X12 code pages (not committed); other files are in data/raw
pytest test_smoke.py     # works now: deterministic fakes stand in for llm.py
python run.py            # needs llm.py wired
pytest                   # after a run, also replays results/regressions.jsonl
```

### Wiring `llm.py`

Replace the three `NotImplementedError` bodies. `complete` must return a validated Pydantic object when
`schema` is given:

```python
def complete(prompt, system=None, schema=None):
    if schema is not None:
        system = (system or "") + "\nReply with JSON only, matching this schema:\n" + json.dumps(schema.model_json_schema())
    text = <your chat call>(system=system, user=prompt)   # or the provider's native structured output
    return schema.model_validate_json(text) if schema else text

def embed(texts):        return <your embedding call>(texts)          # list[list[float]]
def rerank(query, docs): return <your reranker call>(query, docs)     # list[float], one per doc
```

Any provider works. If yours has no reranker, `rerank` can be a `complete` call that scores each doc.
Corpus embeddings are cached in `data/processed/embeddings.npz`. Delete that file if you switch embedding
models. `count_tokens` is a chars/4 estimate; swap in the provider's usage numbers for exact cost.

## Caveats

- **Small eval.** 45 gold questions, 26 cache pairs and 20 judge labels show whether something works.
  They are not benchmarks, so differences of a few points between retrieval modes are noise.
- **Gold labels were drafted by one person, with AI help**, from the source text. They have not been
  independently double-annotated.
- **SBC retrieval is easy.** Each SBC has only ~25 chunks, so recall@10 there is near ceiling. The Medicare
  split is the harder test.
- **PDF text extraction is lossy.** SBC tables are flattened, and the NYSHIP exclusions list is missing from
  the text layer.
- **Answer accuracy is string matching** on key facts such as "$85". It misses correct paraphrases
  ("eighty-five dollars") and doesn't penalize extra wrong content; the groundedness check covers part of that.
- **Not real member data.** These are public plan summaries, not anyone's actual coverage. An SBC is a
  summary, and the plan document controls.
- **Code descriptions are stored as published.** Terminated (HCPCS) and deactivated (CARC/RARC) codes are
  flagged, not removed.

## Layout

```
llm.py             the only provider-facing file (3 stubs + token estimate)
ingest.py          PDFs/code lists → chunks.jsonl + codes.json
retrieve.py        BM25, dense, RRF, rerank; always scoped to one plan
copilot.py         router, code lookup, cache, generation, groundedness check
run.py             eval → results/metrics.json, figures, regressions.jsonl
test_smoke.py      full pipeline on deterministic fakes
test_regressions.py replays exported failures against the real model
eval/              gold set, cache pairs, judge labels
data/              raw sources, SOURCES.md, fetch.sh, processed chunks
```
