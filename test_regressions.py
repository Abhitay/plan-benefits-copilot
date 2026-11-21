"""Replays the failing traces that `python run.py` exported to results/regressions.jsonl against the
real wired llm.py. Each case should pass once the underlying failure is fixed. Skips when llm.py is not
wired or no run has produced the file yet."""
import json
from pathlib import Path

import pytest

import ingest
import llm
from copilot import Copilot

CASES = Path(__file__).parent / "results" / "regressions.jsonl"
cases = [json.loads(l) for l in open(CASES)] if CASES.exists() else []


@pytest.fixture(scope="module")
def cp():
    try:
        llm.embed(["ping"])
    except NotImplementedError:
        pytest.skip("llm.py not wired")
    return Copilot(*ingest.load(), emb_cache=ingest.OUT / "embeddings.npz")


@pytest.mark.parametrize("case", cases, ids=[c["gold_id"] for c in cases])
def test_regression(cp, case):
    t = cp.answer(case["query"], use_cache=False)
    assert t["route"]["intent"] == case["expected_intent"]
    if case["expected_intent"] == "benefit_question":
        assert t["route"]["plan"] == case["expected_plan"]
    assert all(s["supported"] for s in t["sentences"]), t["sentences"]
    for a in case["answer_contains"]:
        assert a.lower() in t["answer"].lower(), t["answer"]
