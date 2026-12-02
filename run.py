"""End-to-end eval.

1. Tune RRF k, generation top-k and the cache threshold on the DEV split only.
2. Report everything on the held-out TEST split, with bootstrap 95% CIs (1,000 resamples) and paired
   deltas against baselines: BM25-only retrieval, no router, unscoped cache.

Writes results/metrics.json, results/summary.md (README-ready table), results/failures.md (gallery),
results/regressions.jsonl (replayed by test_regressions.py), results/traces.jsonl and figures.

    python run.py          # needs llm.py wired
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import ingest
import llm
from copilot import INTENTS, NOT_FOUND, Copilot, SemanticCache
from retrieve import MODES

EVAL = Path(__file__).parent / "eval"
B = 1000
THRESHOLDS = [0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99]
RRF_GRID = [60, 10, 30, 100]  # 60 first: ties keep the standard value
TOPK_GRID = [3, 5, 8]


def jsonl(name):
    return [json.loads(l) for l in open(EVAL / name) if l.strip()]


# ---------- statistics ----------

def wilson(k, n, z=1.96):
    """Wilson score 95% interval for k successes out of n. Unlike a bootstrap it stays honest at 0/n and n/n."""
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def boot(stat, *cols):
    """Point estimate + 95% CI. Proportions (the mean of one 0/1 column) get a Wilson interval; everything
    else gets a percentile bootstrap that resamples the columns together (paired)."""
    cols = [np.asarray(c, dtype=float) for c in cols]
    n = len(cols[0])
    if n == 0:
        return {"value": None, "ci95": None, "n": 0}
    if stat is mean and len(cols) == 1 and np.isin(cols[0], (0, 1)).all():
        k = float(cols[0].sum())
        return {"value": k / n, "ci95": wilson(k, n), "n": n, "method": "wilson"}
    idx = np.random.default_rng(0).integers(0, n, (B, n))
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = np.array([stat(*(c[i] for c in cols)) for i in idx], dtype=float)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if not np.isnan(bs).all() else (np.nan, np.nan)
        return {"value": float(stat(*cols)), "ci95": [float(lo), float(hi)], "n": n}


def mean(x):
    return x.mean()


def ratio(a, b):
    return a.sum() / b.sum() if b.sum() else np.nan


def paired_diff(a, b):
    return (a - b).mean()


def kappa(pred, gold):
    po = (pred == gold).mean()
    pe = pred.mean() * gold.mean() + (1 - pred.mean()) * (1 - gold.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def ndcg_at_k(ranked, relevant, k=10):
    dcg = sum(1 / math.log2(i + 2) for i, c in enumerate(ranked[:k]) if c in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal


def recall(ranked, relevant):
    return len(set(ranked) & set(relevant)) / len(relevant)


# ---------- tuning (dev only) ----------

def retrieval_rows(cp, gold, mode):
    rows = []
    for g in gold:
        ranked = cp.index.search(g["query"], g["plan"], 10, mode)
        rows.append((recall(ranked, g["relevant"]), ndcg_at_k(ranked, set(g["relevant"]))))
    return np.array(rows).reshape(-1, 2)


def tune(cp, dev_benefit, dev_pairs):
    log = {"rrf_k": {}, "top_k": {}, "cache_threshold": {}}
    best = None
    for k in RRF_GRID:
        cp.index.rrf_k = k
        nd = float(retrieval_rows(cp, dev_benefit, "hybrid")[:, 1].mean())
        log["rrf_k"][k] = {"dev_hybrid_ndcg@10": nd}
        if best is None or nd > best[1]:
            best = (k, nd)
    cp.index.rrf_k = best[0]

    ranked = [cp.index.search(g["query"], g["plan"], max(TOPK_GRID), "hybrid_rerank") for g in dev_benefit]
    rec = {k: float(np.mean([recall(r[:k], g["relevant"]) for r, g in zip(ranked, dev_benefit)])) for k in TOPK_GRID}
    log["top_k"] = {k: {"dev_context_recall": v} for k, v in rec.items()}
    cp.k = min(k for k in TOPK_GRID if rec[k] >= rec[max(TOPK_GRID)] - 0.02)

    best = None
    for t in sorted(THRESHOLDS, reverse=True):  # ties keep the stricter threshold
        r = cache_rates(cp, dev_pairs, t, scoped=True)
        j = r["pos"] - r["same_plan"]
        log["cache_threshold"][t] = {"dev_hit_rate": r["pos"], "dev_same_plan_false_hit": r["same_plan"], "youden_j": j}
        if best is None or j > best[1]:
            best = (t, j)
    cp.cache.threshold = best[0]
    return {"rrf_k": cp.index.rrf_k, "top_k": cp.k, "cache_threshold": cp.cache.threshold,
            "rules": {"rrf_k": "max dev hybrid nDCG@10",
                      "top_k": f"smallest k with dev context recall within 0.02 of k={max(TOPK_GRID)}",
                      "cache_threshold": "max dev (hit rate - same-plan false-hit rate); ties -> stricter"},
            "grid": log}


# ---------- cache ----------

def pair_kind(p):
    return "pos" if p["same"] else ("same_plan" if p["plan1"] == p["plan2"] else "cross_plan")


def cache_hits(cp, pairs, t, scoped):
    """Replay each pair through the real SemanticCache. Unscoped baseline: the key ignores the plan."""
    out = []
    for p in pairs:
        c = SemanticCache(t)
        c.put(("benefit_question", p["plan1"] if scoped else None), cp.index.qvec(p["q1"]), "cached")
        out.append(c.get(("benefit_question", p["plan2"] if scoped else None), cp.index.qvec(p["q2"])) is not None)
    return np.array(out, dtype=float)


def cache_rates(cp, pairs, t, scoped):
    h, kinds = cache_hits(cp, pairs, t, scoped), np.array([pair_kind(p) for p in pairs])
    return {k: float(h[kinds == k].mean()) if (kinds == k).any() else float("nan")
            for k in ("pos", "same_plan", "cross_plan")}


def eval_cache(cp, pairs):
    t = cp.cache.threshold
    kinds = np.array([pair_kind(p) for p in pairs])
    out = {"threshold": t}
    for name, scoped in [("scoped", True), ("unscoped", False)]:
        h = cache_hits(cp, pairs, t, scoped)
        out[name] = {"hit_rate": boot(mean, h[kinds == "pos"]),
                     "false_hit_rate_same_plan": boot(mean, h[kinds == "same_plan"]),
                     "false_hit_rate_cross_plan": boot(mean, h[kinds == "cross_plan"]),
                     "cross_plan_false_hits_served": int(h[kinds == "cross_plan"].sum())}
    out["scoped"]["note"] = "cross-plan false hits are 0 by construction (the plan is part of the cache key)"
    out["sweep"] = [{"threshold": th, **{f"{name}_{k}": v for name, scoped in [("scoped", True), ("unscoped", False)]
                                          for k, v in cache_rates(cp, pairs, th, scoped).items()}}
                    for th in THRESHOLDS]
    return out


# ---------- end to end ----------

DECLINE = NOT_FOUND.split("{")[0]


def correct(g, answer, router=True):
    if not router and g["intent"] in ("ambiguous", "out_of_scope"):
        return answer.startswith(DECLINE)  # generous to the baseline: any decline counts as handled
    return all(a.lower() in answer.lower() for a in g["answer_contains"])


def run_e2e(cp, gold, router=True):
    traces = []
    for g in gold:
        try:
            t = cp.answer(g["query"], use_cache=False, router=router)  # the cache is measured on its own
        except llm.Pending:  # answered by the next bridge round (see bridge.py)
            continue
        t.update(gold_id=g["id"], split=g["split"], slice=g["slice"], intent=g["intent"])
        t["correct_route"] = t["route"]["intent"] == g["intent"] and (
            g["intent"] != "benefit_question" or t["route"]["plan"] == g["plan"])
        t["correct_answer"] = correct(g, t["answer"], router)
        traces.append(t)
    return traces


def summarize(traces, gold):
    by_id = {g["id"]: g for g in gold}
    cm = [[0] * len(INTENTS) for _ in INTENTS]
    for t in traces:
        cm[INTENTS.index(t["intent"])][INTENTS.index(t["route"]["intent"])] += 1
    acc = lambda ts: boot(mean, [t["correct_answer"] for t in ts])
    rag = [t for t in traces if t["sentences"]]
    usage_keys = sorted({k for t in traces for k in t["usage"]})
    lat = [t["latency_s"] for t in traces]
    return {
        "routing": {"labels": INTENTS, "confusion_matrix": cm,
                    "accuracy": boot(mean, [t["correct_route"] for t in traces])},
        "answer_accuracy": {
            "all": acc(traces),
            "by_intent": {i: acc([t for t in traces if t["intent"] == i]) for i in INTENTS},
            "by_slice": {s: acc([t for t in traces if t["slice"] == s]) for s in ("easy", "hard")},
            "benefit_by_slice": {s: acc([t for t in traces if t["slice"] == s and t["intent"] == "benefit_question"])
                                 for s in ("easy", "hard")},
        },
        "context_recall": boot(mean, [recall(t["retrieved"], by_id[t["gold_id"]]["relevant"]) for t in traces
                                      if t["intent"] == "benefit_question" and t["retrieved"]]),
        "groundedness": dict(boot(mean, [float(s["supported"]) for t in rag for s in t["sentences"]]),
                             n_questions=len(rag),
                             note="supported / generated sentences; n = sentences (Wilson interval)"),
        "latency_s": {"p50": boot(lambda x: np.percentile(x, 50), lat), "p95": boot(lambda x: np.percentile(x, 95), lat)},
        "cost_per_query": {i: {k: boot(mean, [t["usage"].get(k, 0) for t in traces if t["intent"] == i])
                               for k in usage_keys} for i in INTENTS},
        "token_note": "token counts are llm.count_tokens estimates (chars/4 unless you replace it)",
    }


def eval_judge(cp, labels):
    pred = []
    for l in labels:
        try:
            pred.append(cp.verify(l["sentence"], cp.index.by_id[l["chunk_id"]]["text"]))
        except llm.Pending:
            pred.append(None)
    if None in pred:
        return None
    pred = np.array(pred, dtype=float)
    gold = np.array([l["label"] for l in labels], dtype=float)
    return {"agreement": boot(mean, (pred == gold).astype(float)), "cohen_kappa": boot(kappa, pred, gold),
            "disagreements": [dict(l, judge=bool(p)) for l, p in zip(labels, pred) if p != l["label"]]}


def answer_models():
    """How many stored LLM answers each model wrote (the bridge records it per answer)."""
    from collections import Counter
    from bridge import ANSWERS
    return dict(Counter(json.loads(f.read_text())["model"] for f in ANSWERS.glob("*.json")))


# ---------- failures ----------

def diagnose(t, g, k):
    """(kind, explanation) for each thing that went wrong, most upstream first."""
    why = []
    if t["route"]["intent"] != g["intent"]:
        why.append(("wrong_intent", f"routed to `{t['route']['intent']}`, expected `{g['intent']}`"))
    elif g["intent"] == "benefit_question" and t["route"]["plan"] != g["plan"]:
        why.append(("wrong_plan", f"routed to plan `{t['route']['plan']}`, expected `{g['plan']}`"))
    missing = [c for c in g.get("relevant", []) if t["retrieved"] and c not in t["retrieved"]]
    if missing:
        why.append(("retrieval_miss", f"relevant {', '.join(f'`{c}`' for c in missing)} not in the top {k} "
                                      f"(top-1 was `{t['retrieved'][0]}`)"))
    bad = [s for s in t["sentences"] if not s["supported"]]
    if bad:
        why.append(("ungrounded", f"{len(bad)} sentence(s) failed the groundedness check and were dropped"))
    if not t["correct_answer"]:
        lost = [a for a in g["answer_contains"] if a.lower() not in t["answer"].lower()]
        why.append(("missing_fact", f"answer is missing {lost}"))
    return why


def failures(traces, gold, k):
    by_id = {g["id"]: g for g in gold}
    out = []
    for t in traces:
        g = by_id[t["gold_id"]]
        why = diagnose(t, g, k)
        if why:
            out.append({"gold_id": g["id"], "split": g["split"], "slice": g["slice"], "hard_type": g.get("hard_type"),
                        "query": g["query"], "expected_intent": g["intent"], "expected_plan": g["plan"],
                        "answer_contains": g["answer_contains"], "got_route": t["route"], "got_answer": t["answer"],
                        "retrieved": t["retrieved"], "kind": why[0][0], "why": [w for _, w in why]})
    return out


def gallery(fails, n=8):
    """Up to n test-split misses: round-robin over failure kinds, hard slice first within each kind."""
    test = sorted([f for f in fails if f["split"] == "test"], key=lambda f: (f["slice"] != "hard", f["gold_id"]))
    seen = {}
    for f in test:
        f["_rank"] = seen[f["kind"]] = seen.get(f["kind"], -1) + 1
    picked = sorted(test, key=lambda f: (f["_rank"], f["slice"] != "hard", f["gold_id"]))[:n]
    lines = ["# Failure gallery (test split)", "",
             f"{len(picked)} of {len(test)} test-split misses, one per failure kind before repeating a kind.",
             "Generated by `run.py`: *Why* is mechanical. Write the real diagnosis under *Notes* after reading",
             "the trace in `traces.jsonl`.", ""]
    for f in picked:
        route = f"`{f['got_route']['intent']}`" + (f" / `{f['got_route']['plan']}`" if f["got_route"].get("plan") else "")
        lines += [f"## {f['gold_id']}: {f['kind']} ({f['slice']}{', ' + f['hard_type'] if f['hard_type'] else ''})", "",
                  f"**Question:** {f['query']}", "",
                  f"**Expected:** `{f['expected_intent']}`" + (f" / `{f['expected_plan']}`" if f["expected_plan"] else "")
                  + f", answer containing {f['answer_contains']}", "",
                  f"**What it did:** routed {route}"
                  + (f", retrieved {', '.join(f'`{c}`' for c in f['retrieved'])}" if f["retrieved"] else "")
                  + f". Answer: \"{f['got_answer'][:300]}\"", "",
                  "**Why:** " + "; ".join(f["why"]), "", "**Notes:** _to fill in_", ""]
    return "\n".join(lines)


# ---------- report ----------

def fmt(s):
    if not s or s.get("value") is None or math.isnan(s["value"]):
        return "–"
    return f"{s['value']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]"


def summary_md(m):
    t, d, r, c = m["test"], m["test"]["deltas"], m["test"]["retrieval"], m["cache"]
    rows = [
        ("**Δ nDCG@10, hybrid+rerank − BM25** (paired)", d["hybrid_rerank_minus_bm25"]["ndcg@10"]),
        ("**Δ recall@10, hybrid+rerank − BM25** (paired)", d["hybrid_rerank_minus_bm25"]["recall@10"]),
        ("**Δ handled correctly, router − no router** (paired)", d["router_minus_no_router"]),
        ("**Cross-plan false-hit rate, unscoped cache (baseline)**", c["unscoped"]["false_hit_rate_cross_plan"]),
        ("nDCG@10, BM25 / hybrid+rerank, all", (r["bm25"]["ndcg@10"], r["hybrid_rerank"]["ndcg@10"])),
        ("nDCG@10, BM25 / hybrid+rerank, hard slice", (r["by_slice"]["hard"]["bm25"]["ndcg@10"],
                                                       r["by_slice"]["hard"]["hybrid_rerank"]["ndcg@10"])),
        ("nDCG@10, BM25 / hybrid+rerank, Medicare (501 chunks)", (r["by_doc"]["medicare"]["bm25"]["ndcg@10"],
                                                                 r["by_doc"]["medicare"]["hybrid_rerank"]["ndcg@10"])),
        ("nDCG@10, BM25 / hybrid+rerank, SBC (easy: ~25 chunks per plan)", (r["by_doc"]["sbc"]["bm25"]["ndcg@10"],
                                                                           r["by_doc"]["sbc"]["hybrid_rerank"]["ndcg@10"])),
        ("Benefit answer accuracy, easy / hard", (t["answer_accuracy"]["benefit_by_slice"]["easy"],
                                                 t["answer_accuracy"]["benefit_by_slice"]["hard"])),
        ("Routing accuracy", t["routing"]["accuracy"]),
        ("Groundedness (supported sentences)", t["groundedness"]),
        ("Cache hit rate / same-plan false-hit rate", (c["scoped"]["hit_rate"], c["scoped"]["false_hit_rate_same_plan"])),
        ("Judge agreement / Cohen's κ", (m["judge"]["agreement"], m["judge"]["cohen_kappa"])),
    ]
    out = ["| Metric (held-out test split) | n | Value [95% CI] |", "|---|---|---|"]
    for name, s in rows:
        ss = s if isinstance(s, tuple) else (s,)
        out.append(f"| {name} | {' / '.join(str(x['n']) for x in ss)} | {' / '.join(fmt(x) for x in ss)} |")
    out.append(f"| Cross-plan false hits served, unscoped vs scoped | {c['unscoped']['false_hit_rate_cross_plan']['n']} "
               f"| {c['unscoped']['cross_plan_false_hits_served']} vs {c['scoped']['cross_plan_false_hits_served']} "
               "(scoped = 0 by construction) |")
    out.append("| Latency | – | not measured: answers were replayed from stored agent outputs (see bridge.py) |")
    cfg = m["config"]
    out.append(f"\nTuned on dev only: RRF k = {cfg['rrf_k']}, top-k = {cfg['top_k']}, "
               f"cache threshold = {cfg['cache_threshold']}.")
    return "\n".join(out) + "\n"


def figures(m, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = m["test"]["retrieval"]
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    x = np.arange(len(MODES))
    for i, metric in enumerate(["recall@10", "ndcg@10"]):
        vals = [r[mo][metric] for mo in MODES]
        err = np.clip([[v["value"] - v["ci95"][0] for v in vals], [v["ci95"][1] - v["value"] for v in vals]], 0, None)
        ax.bar(x + (i - 0.5) * 0.38, [v["value"] for v in vals], 0.38, yerr=err, capsize=3, label=metric)
    ax.set_xticks(x, MODES)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Retrieval, test split (n={r['bm25']['ndcg@10']['n']}), 95% bootstrap CI")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "retrieval.png", dpi=150)

    cm = np.array(m["test"]["routing"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm, cmap="Greys")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks(range(len(INTENTS)), INTENTS, rotation=30, ha="right")
    ax.set_yticks(range(len(INTENTS)), INTENTS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(f"Routing, test split (n={cm.sum()})")
    fig.tight_layout()
    fig.savefig(out / "routing_confusion.png", dpi=150)

    s = m["cache"]["sweep"]
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ts = [p["threshold"] for p in s]
    ax.plot(ts, [p["scoped_pos"] for p in s], "o-", label="hit rate (paraphrases)")
    ax.plot(ts, [p["scoped_same_plan"] for p in s], "s--", label="false-hit, same plan")
    ax.plot(ts, [p["unscoped_cross_plan"] for p in s], "x:", label="false-hit, cross plan, unscoped baseline")
    ax.axvline(m["cache"]["threshold"], color="grey", lw=0.8)
    ax.set_xlabel("cosine threshold (line = value tuned on dev)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    ax.set_title(f"Semantic cache, {m['splits']['cache_pairs']['test']} test pairs")
    fig.tight_layout()
    fig.savefig(out / "cache_sweep.png", dpi=150)
    plt.close("all")


def main(out_dir="results", emb_cache=ingest.OUT / "embeddings.npz"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    llm.MISSES.clear()
    chunks, codes = ingest.load()
    cp = Copilot(chunks, codes, emb_cache=emb_cache)
    gold, pairs, labels = jsonl("gold.jsonl"), jsonl("cache_pairs.jsonl"), jsonl("judge_labels.jsonl")
    split = lambda rows, s: [r for r in rows if r["split"] == s]
    benefit = lambda rows: [g for g in rows if g["intent"] == "benefit_question"]
    dev, test = split(gold, "dev"), split(gold, "test")

    m = {"corpus": {"chunks": len(chunks), "codes": {k: len(v) for k, v in codes.items()}},
         "splits": {"gold": {s: [g["id"] for g in split(gold, s)] for s in ("dev", "test")},
                    "cache_pairs": {s: len(split(pairs, s)) for s in ("dev", "test")},
                    "judge_labels": {"n": len(labels), "note": "nothing is tuned on these; all are held out"}},
         "config": tune(cp, benefit(dev), split(pairs, "dev"))}

    # ---- everything below is the held-out test split ----
    tb = benefit(test)
    rows = {mode: retrieval_rows(cp, tb, mode) for mode in MODES}
    sub = lambda keep: {mode: {"recall@10": boot(mean, rows[mode][keep, 0]), "ndcg@10": boot(mean, rows[mode][keep, 1])}
                        for mode in MODES}
    med = np.array([g["plan"] == "medicare" for g in tb])
    hard = np.array([g["slice"] == "hard" for g in tb])
    retrieval = dict(sub(np.ones(len(tb), bool)), by_doc={"medicare": sub(med), "sbc": sub(~med)},
                     by_slice={"easy": sub(~hard), "hard": sub(hard)})

    traces = run_e2e(cp, gold)  # dev too, so the regression export covers every item; headline = test only
    test_tr = [t for t in traces if t["split"] == "test"]
    no_router = run_e2e(cp, test, router=False)
    judge = eval_judge(cp, labels)
    if llm.pending_count():
        print(f"{llm.pending_count()} LLM requests pending: answer them (python bridge.py status), then rerun.")
        return None
    m["test"] = summarize(test_tr, gold)
    m["test"]["retrieval"] = retrieval
    m["test"]["no_router_answer_accuracy"] = boot(mean, [t["correct_answer"] for t in no_router])
    m["test"]["deltas"] = {
        "hybrid_rerank_minus_bm25": {met: boot(paired_diff, rows["hybrid_rerank"][:, j], rows["bm25"][:, j])
                                     for j, met in enumerate(["recall@10", "ndcg@10"])},
        "router_minus_no_router": boot(paired_diff, [t["correct_answer"] for t in test_tr],
                                       [t["correct_answer"] for t in no_router]),
        "no_router_note": "no router = every question goes to RAG over all documents; for ambiguous and "
                          "out-of-scope questions any decline counts as handled (generous to the baseline)",
    }
    m["dev_for_reference"] = {"answer_accuracy": boot(mean, [t["correct_answer"] for t in traces if t["split"] == "dev"])}
    m["cache"] = eval_cache(cp, split(pairs, "test"))
    m["judge"] = judge
    m["models"] = {"complete": llm.COMPLETE_MODEL, "embed": llm.EMBED_MODEL, "rerank": llm.RERANK_MODEL,
                   "answers_by_model": answer_models()}

    fails = failures(traces, gold, cp.k)
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    (out / "summary.md").write_text(summary_md(m))
    (out / "failures.md").write_text(gallery(fails))
    with open(out / "traces.jsonl", "w") as fh:
        fh.writelines(json.dumps(t) + "\n" for t in traces + [dict(t, baseline="no_router") for t in no_router])
    with open(out / "regressions.jsonl", "w") as fh:
        fh.writelines(json.dumps({k: v for k, v in f.items() if k != "_rank"}) + "\n" for f in fails)
    figures(m, out)
    print((out / "summary.md").read_text())
    print(f"{len(fails)} failing cases -> {out / 'regressions.jsonl'}; gallery -> {out / 'failures.md'}")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    main(ap.parse_args().out)
