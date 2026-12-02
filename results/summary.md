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
