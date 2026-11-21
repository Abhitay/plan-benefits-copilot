"""Runs the whole pipeline with deterministic fakes in place of llm.py. No API key needed.

The fakes are crude on purpose (hashed bag-of-words embeddings, keyword router, copy-the-chunk answers):
the point is to prove the plumbing, guardrails and eval harness work, not to produce real numbers.
"""
import hashlib
import json
import re

import numpy as np
import pytest

import ingest
import llm
import run
from copilot import NOT_FOUND, Answer, Copilot, Route, Sentence, SemanticCache, Verdict, lookup_code
from retrieve import tokenize

PLAN_WORDS = {"medicare": "medicare", "cms sample": "cms_sample_ppo", "nyship": "nyship_hmo210",
              "ny state": "nyship_hmo210", "highmark": "nyship_hmo210", "aetna select": "njshbp_aetna_hmo10",
              "nj shbp": "njshbp_aetna_hmo10", "new jersey": "njshbp_aetna_hmo10"}
BENEFIT_WORDS = ("deductible", "copay", "referral", "out-of-pocket", "covered", "specialist", "therapy")


def fake_embed(texts):
    out = []
    for t in texts:
        v = np.zeros(256)
        for w in tokenize(t):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
        out.append(v.tolist())
    return out


def fake_rerank(query, docs):
    q = set(tokenize(query))
    return [len(q & set(tokenize(d))) for d in docs]


def fake_complete(prompt, system=None, schema=None):
    if schema is Route:
        q = prompt.lower()
        if "code" in q or "hcpcs" in q:
            return Route(intent="code_lookup", codes=re.findall(r"\b(?:[A-Z]{2}-)?\d{1,4}\b|\b[A-Z]{1,2}\d{2,4}\b", prompt))
        plan = next((p for w, p in PLAN_WORDS.items() if w in q), None)
        if plan:
            return Route(intent="benefit_question", plan=plan)
        return Route(intent="ambiguous" if any(w in q for w in BENEFIT_WORDS) else "out_of_scope")
    if schema is Answer:  # cite the first excerpt, copying its first 20 words
        cid, body = re.search(r"^\[(.+?)\]\n(.+)$", prompt, re.M).groups()
        return Answer(sentences=[Sentence(text=" ".join(body.split()[:20]), chunk_id=cid)])
    if schema is Verdict:
        excerpt, sentence = re.search(r"Excerpt:\n(.*)\n\nSentence:\n(.*)", prompt, re.S).groups()
        return Verdict(supported=sentence.strip().lower() in excerpt.lower())
    return "fake text"


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr(llm, "complete", fake_complete)
    monkeypatch.setattr(llm, "embed", fake_embed)
    monkeypatch.setattr(llm, "rerank", fake_rerank)


@pytest.fixture(scope="module")
def cp():
    chunks, codes = ingest.load()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(llm, "embed", fake_embed)
        return Copilot(chunks, codes)


def test_llm_unwired_raises(monkeypatch):
    monkeypatch.undo()  # the real, unwired llm.py
    for call in (lambda: llm.complete("hi"), lambda: llm.embed(["hi"]), lambda: llm.rerank("q", ["d"])):
        with pytest.raises(NotImplementedError):
            call()


def test_code_lookup_is_exact():
    _, codes = ingest.load()
    assert lookup_code("A0021", codes)[0][:2] == ("HCPCS", "A0021")
    assert lookup_code("a0021 ", codes)  # case/whitespace only
    assert lookup_code("A002", codes) == []  # prefix of a real code: no fuzzy match
    assert lookup_code("Z9999", codes) == []
    assert ("CARC", "45") in [h[:2] for h in lookup_code("CO-45", codes)]
    assert "terminated" in lookup_code("J1941", codes)[0][2]


def test_code_answer_and_unknown_code(cp):
    t = cp.answer("What does HCPCS code Z9999 cover?")
    assert t["route"]["intent"] == "code_lookup" and "no exact match" in t["answer"]


def test_router_guards(cp, monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: Route(intent="code_lookup", codes=["J9999"]))
    assert cp.route("what does code A0021 mean").codes == []  # hallucinated code dropped
    monkeypatch.setattr(llm, "complete", lambda *a, **k: Route(intent="benefit_question", plan=None))
    t = cp.answer("what's my deductible?")
    assert t["route"]["intent"] == "ambiguous" and t["answer"].startswith("Which plan")


def test_cache_is_scoped_by_plan():
    c, v = SemanticCache(threshold=0.0), np.ones(4) / 2
    c.put(("benefit_question", "nyship_hmo210"), v, "ny answer")
    assert c.get(("benefit_question", "njshbp_aetna_hmo10"), v) is None
    assert c.get(("benefit_question", "nyship_hmo210"), v) == "ny answer"


def test_cache_hit_on_repeat_but_not_other_plan(cp):
    q = "What is the specialist copay on the NY State Employees HMO 210?"
    first, second = cp.answer(q), cp.answer(q)
    assert not first["cache_hit"] and second["cache_hit"] and second["answer"] == first["answer"]
    other = cp.answer("What is the specialist copay on the New Jersey Aetna Select HMO 10?")
    assert not other["cache_hit"]


def test_answers_cite_retrieved_chunks(cp):
    t = cp.answer("How much is an emergency room visit on the NYSHIP Highmark HMO 210?", use_cache=False)
    assert t["sentences"] and all(s["supported"] for s in t["sentences"])
    for cid in re.findall(r"\[([^\]]+)\]", t["answer"]):
        assert cid in t["retrieved"] and cid.startswith("nyship_hmo210:")
    assert t["usage"]["llm_calls"] == 3  # route + generate + 1 verify


def test_ungrounded_sentence_is_dropped(cp, monkeypatch):
    def bad(prompt, system=None, schema=None):
        if schema is Answer:
            return Answer(sentences=[Sentence(text="It costs $1.", chunk_id="medicare:acupuncture:0")])
        return fake_complete(prompt, system, schema)
    monkeypatch.setattr(llm, "complete", bad)
    t = cp.answer("What is the ER copay on the New Jersey Aetna Select HMO 10?", use_cache=False)
    assert t["sentences"][0]["supported"] is False  # cited a chunk it was never given
    assert t["answer"] == NOT_FOUND.format(plan=ingest.PLANS["njshbp_aetna_hmo10"][1])


def test_run_end_to_end(tmp_path):
    m = run.main(out_dir=tmp_path, emb_cache=None)
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["routing"]["n"] == sum(m["gold_n"].values()) >= 40
    for mode in ["bm25", "dense", "hybrid", "hybrid_rerank"]:
        assert 0 <= saved["retrieval"][mode]["recall@10"] <= 1
    assert len(saved["cache"]["sweep"]) == len(run.THRESHOLDS)
    assert all(p["false_hit_rate_cross_plan"] == 0 for p in saved["cache"]["sweep"])
    assert saved["judge"]["n"] >= 15
    for f in ["retrieval.png", "routing_confusion.png", "cache_sweep.png", "regressions.jsonl"]:
        assert (tmp_path / f).exists()
