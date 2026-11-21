"""End-to-end eval. Writes results/metrics.json, results/*.png and results/regressions.jsonl.

    python run.py                 # needs llm.py wired
    python run.py --threshold 0.9 # cache threshold used for the live demo pass
"""
import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

import ingest
from copilot import INTENTS, Copilot, SemanticCache
from retrieve import MODES

EVAL = Path(__file__).parent / "eval"
THRESHOLDS = [0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99]


def jsonl(name):
    return [json.loads(l) for l in open(EVAL / name) if l.strip()]


def ndcg_at_k(ranked, relevant, k=10):
    dcg = sum(1 / math.log2(i + 2) for i, c in enumerate(ranked[:k]) if c in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal


def _retrieval_scores(cp, gold):
    out = {}
    for mode in MODES:
        rec, nd = [], []
        for g in gold:
            ranked = cp.index.search(g["query"], g["plan"], 10, mode)
            rec.append(len(set(ranked) & set(g["relevant"])) / len(g["relevant"]))
            nd.append(ndcg_at_k(ranked, set(g["relevant"])))
        out[mode] = {"recall@10": statistics.mean(rec), "ndcg@10": statistics.mean(nd)}
    return dict(out, n_queries=len(gold))


def eval_retrieval(cp, gold):
    # SBCs are ~25 chunks each, so recall@10 there is easy; the 500-chunk Medicare handbook is the real test.
    med = [g for g in gold if g["plan"] == "medicare"]
    sbc = [g for g in gold if g["plan"] != "medicare"]
    return dict(_retrieval_scores(cp, gold), by_doc={"medicare": _retrieval_scores(cp, med),
                                                      "sbc": _retrieval_scores(cp, sbc)})


def eval_cache(cp, pairs):
    """Replay paraphrase pairs through the real SemanticCache at each threshold."""
    qs = sorted({p["q1"] for p in pairs} | {p["q2"] for p in pairs})
    vec = dict(zip(qs, (cp._embed_query(q) for q in qs)))
    pos = [p for p in pairs if p["same"]]
    neg_same = [p for p in pairs if not p["same"] and p["plan1"] == p["plan2"]]
    neg_cross = [p for p in pairs if not p["same"] and p["plan1"] != p["plan2"]]
    sweep = []
    for t in THRESHOLDS:
        def hit(p):
            c = SemanticCache(t)
            c.put(("benefit_question", p["plan1"]), vec[p["q1"]], "cached")
            return c.get(("benefit_question", p["plan2"]), vec[p["q2"]]) is not None
        sweep.append({
            "threshold": t,
            "hit_rate": statistics.mean(map(hit, pos)),
            "false_hit_rate_same_plan": statistics.mean(map(hit, neg_same)),
            "false_hit_rate_cross_plan": statistics.mean(map(hit, neg_cross)),
        })
    return {"n_positive": len(pos), "n_negative_same_plan": len(neg_same),
            "n_negative_cross_plan": len(neg_cross), "sweep": sweep}


def eval_judge(cp, labels):
    preds = [cp.verify(l["sentence"], cp.index.by_id[l["chunk_id"]]["text"]) for l in labels]
    gold = [l["label"] for l in labels]
    agree = statistics.mean(p == g for p, g in zip(preds, gold))
    pe = statistics.mean(preds) * statistics.mean(gold) + (1 - statistics.mean(preds)) * (1 - statistics.mean(gold))
    kappa = (agree - pe) / (1 - pe) if pe < 1 else 1.0
    return {"n": len(labels), "agreement": agree, "cohen_kappa": kappa,
            "disagreements": [dict(l, judge=p) for l, p in zip(labels, preds) if p != l["label"]]}


def eval_end_to_end(cp, gold):
    traces, failures = [], []
    for g in gold:
        t = cp.answer(g["query"], use_cache=False)  # cache measured separately; keep this pass independent
        t["gold_id"] = g["id"]
        t["correct_route"] = t["route"]["intent"] == g["intent"] and (
            g["intent"] != "benefit_question" or t["route"]["plan"] == g["plan"])
        t["correct_answer"] = all(a.lower() in t["answer"].lower() for a in g["answer_contains"])
        traces.append(t)
        missing = sorted(set(g.get("relevant", [])) - set(t["retrieved"]))
        ungrounded = [s for s in t["sentences"] if not s["supported"]]
        if not t["correct_route"] or not t["correct_answer"] or ungrounded or (t["retrieved"] and missing):
            failures.append({"gold_id": g["id"], "query": g["query"], "expected_intent": g["intent"],
                             "expected_plan": g["plan"], "got_route": t["route"],
                             "answer_contains": g["answer_contains"], "got_answer": t["answer"],
                             "missing_chunks": missing if t["retrieved"] else [], "ungrounded": ungrounded})
    return traces, failures


def summarize(traces, gold):
    by_id = {g["id"]: g for g in gold}
    cm = [[0] * len(INTENTS) for _ in INTENTS]
    for t in traces:
        cm[INTENTS.index(by_id[t["gold_id"]]["intent"])][INTENTS.index(t["route"]["intent"])] += 1
    sents = [s for t in traces for s in t["sentences"]]
    lat = [t["latency_s"] for t in traces]
    usage_keys = sorted({k for t in traces for k in t["usage"]})
    per_intent = {}
    for it in INTENTS:
        ts = [t for t in traces if by_id[t["gold_id"]]["intent"] == it]
        if ts:
            per_intent[it] = {
                "n": len(ts),
                "answer_accuracy": statistics.mean(t["correct_answer"] for t in ts),
                "mean_latency_s": statistics.mean(t["latency_s"] for t in ts),
                **{f"mean_{k}_tokens" if k != "llm_calls" else "mean_llm_calls":
                   statistics.mean(t["usage"].get(k, 0) for t in ts) for k in usage_keys},
            }
    return {
        "routing": {"labels": INTENTS, "confusion_matrix": cm, "n": len(traces),
                    "accuracy": statistics.mean(t["correct_route"] for t in traces)},
        "groundedness": {"n_sentences": len(sents),
                         "supported_pct": 100 * statistics.mean(s["supported"] for s in sents) if sents else None},
        "latency_s": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95))},
        "per_intent": per_intent,
        "token_note": "token counts are llm.count_tokens estimates (chars/4 unless you replace it)",
    }


def figures(m, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = m["retrieval"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = np.arange(len(MODES))
    for i, metric in enumerate(["recall@10", "ndcg@10"]):
        ax.bar(x + (i - 0.5) * 0.38, [r[mo][metric] for mo in MODES], 0.38, label=metric)
    ax.set_xticks(x, MODES)
    ax.set_ylim(0, 1)
    ax.set_title(f"Retrieval on {r['n_queries']} benefit questions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "retrieval.png", dpi=150)

    cm = np.array(m["routing"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm, cmap="Greys")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks(range(len(INTENTS)), INTENTS, rotation=30, ha="right")
    ax.set_yticks(range(len(INTENTS)), INTENTS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(f"Routing (n={m['routing']['n']})")
    fig.tight_layout()
    fig.savefig(out / "routing_confusion.png", dpi=150)

    s = m["cache"]["sweep"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ts = [p["threshold"] for p in s]
    ax.plot(ts, [p["hit_rate"] for p in s], "o-", label=f"hit rate (n={m['cache']['n_positive']} paraphrases)")
    ax.plot(ts, [p["false_hit_rate_same_plan"] for p in s], "s--",
            label=f"false-hit, same plan (n={m['cache']['n_negative_same_plan']})")
    ax.plot(ts, [p["false_hit_rate_cross_plan"] for p in s], "x:",
            label=f"false-hit, cross plan (n={m['cache']['n_negative_cross_plan']})")
    ax.set_xlabel("cosine threshold")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("Semantic cache threshold sweep")
    fig.tight_layout()
    fig.savefig(out / "cache_sweep.png", dpi=150)
    plt.close("all")


def main(out_dir="results", threshold=0.92, emb_cache=ingest.OUT / "embeddings.npz"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chunks, codes = ingest.load()
    cp = Copilot(chunks, codes, cache_threshold=threshold, emb_cache=emb_cache)
    gold = jsonl("gold.jsonl")

    m = {"corpus": {"chunks": len(chunks), "codes": {k: len(v) for k, v in codes.items()},
                    "plans": sorted({c["plan"] for c in chunks})},
         "gold_n": {it: sum(g["intent"] == it for g in gold) for it in INTENTS}}
    m["retrieval"] = eval_retrieval(cp, [g for g in gold if g["intent"] == "benefit_question"])
    traces, failures = eval_end_to_end(cp, gold)
    m.update(summarize(traces, gold))
    m["cache"] = eval_cache(cp, jsonl("cache_pairs.jsonl"))
    m["judge"] = eval_judge(cp, jsonl("judge_labels.jsonl"))

    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    with open(out / "traces.jsonl", "w") as fh:
        fh.writelines(json.dumps(t) + "\n" for t in traces)
    with open(out / "regressions.jsonl", "w") as fh:  # replayed by test_regressions.py
        fh.writelines(json.dumps(f) + "\n" for f in failures)
    figures(m, out)
    print(json.dumps({k: m[k] for k in ["retrieval", "routing", "groundedness", "latency_s"]}, indent=2))
    print(f"{len(failures)} failing cases -> {out / 'regressions.jsonl'}")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.92)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.out, a.threshold)
