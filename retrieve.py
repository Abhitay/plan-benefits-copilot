"""BM25 + dense retrieval, reciprocal rank fusion, then an LLM reranker. Always scoped to one plan."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

import llm

MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]


def tokenize(s):
    return re.findall(r"[a-z0-9$%]+", s.lower())


def unit(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)


class Index:
    def __init__(self, chunks, emb_cache=None, rrf_k=60):
        self.chunks = chunks
        self.by_id = {c["id"]: c for c in chunks}
        self.rrf_k = rrf_k
        self.rows = {None: list(range(len(chunks)))}  # plan -> row indices; None = all documents (unscoped)
        for i, c in enumerate(chunks):
            self.rows.setdefault(c["plan"], []).append(i)
        self._qvecs = {}  # eval-only memo so tuning sweeps don't re-embed the same question
        self.bm25 = {p: BM25Okapi([tokenize(chunks[i]["text"]) for i in rows]) for p, rows in self.rows.items()}
        self.emb = unit(self._embed_corpus([c["text"] for c in chunks], emb_cache))

    @staticmethod
    def _embed_corpus(texts, cache):
        """Embedding the corpus is the one big call; cache it on disk keyed by the corpus text."""
        key = hashlib.sha1(json.dumps(texts).encode()).hexdigest()
        if cache and Path(cache).exists():
            z = np.load(cache)
            if str(z["key"]) == key:
                return z["emb"]
        emb = np.concatenate([np.asarray(llm.embed(texts[i:i + 64]), dtype=np.float32) for i in range(0, len(texts), 64)])
        if cache:
            np.savez(cache, key=key, emb=emb)
        return emb

    def qvec(self, q):
        """Memoized query embedding (the live path in copilot.py embeds fresh, so latency stays honest)."""
        if q not in self._qvecs:
            self._qvecs[q] = unit(llm.embed([q])[0])
        return self._qvecs[q]

    def bm25_search(self, q, plan, k):
        rows = self.rows[plan]
        scores = self.bm25[plan].get_scores(tokenize(q))
        return [self.chunks[rows[i]]["id"] for i in np.argsort(-scores, kind="stable")[:k]]

    def dense_search(self, q, plan, k, qvec=None):
        rows = self.rows[plan]
        qvec = self.qvec(q) if qvec is None else qvec
        scores = self.emb[rows] @ qvec
        return [self.chunks[rows[i]]["id"] for i in np.argsort(-scores, kind="stable")[:k]]

    def hybrid_search(self, q, plan, k, qvec=None, pool=50):
        fused = {}
        for ranked in (self.bm25_search(q, plan, pool), self.dense_search(q, plan, pool, qvec)):
            for r, cid in enumerate(ranked):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + r + 1)
        return sorted(fused, key=lambda c: -fused[c])[:k]

    def search(self, q, plan, k=10, mode="hybrid_rerank", qvec=None, pool=30):
        if mode == "bm25":
            return self.bm25_search(q, plan, k)
        if mode == "dense":
            return self.dense_search(q, plan, k, qvec)
        cands = self.hybrid_search(q, plan, pool if mode == "hybrid_rerank" else k, qvec)
        if mode == "hybrid":
            return cands
        docs = [self.by_id[c]["text"] for c in cands]
        self.last_rerank_tokens = sum(llm.count_tokens(q) + llm.count_tokens(d) for d in docs)
        scores = llm.rerank(q, docs)
        order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
        return [cands[i] for i in order[:k]]
