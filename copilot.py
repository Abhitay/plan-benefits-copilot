"""Router -> (exact code lookup | scoped RAG with citations + groundedness check | clarify | refuse)."""
import time
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel

import llm
from ingest import PLANS
from retrieve import Index, unit

INTENTS = ["code_lookup", "benefit_question", "ambiguous", "out_of_scope"]


class Route(BaseModel):
    intent: Literal["code_lookup", "benefit_question", "ambiguous", "out_of_scope"]
    plan: Optional[Literal[tuple(PLANS)]] = None
    codes: list[str] = []


class Sentence(BaseModel):
    text: str
    chunk_id: str


class Answer(BaseModel):
    sentences: list[Sentence]


class Verdict(BaseModel):
    supported: bool


PLAN_LIST = "\n".join(f"- {p}: {name}" for p, (_, name) in PLANS.items())

ROUTER_SYSTEM = f"""You route questions for a US health-plan benefits assistant. Pick one intent:
- code_lookup: the user asks what a specific HCPCS Level II code (e.g. A0021, J1941), claim adjustment
  reason code (CARC, e.g. 45, CO-45, B7) or remittance advice remark code (RARC, e.g. N130, M15) means.
  Put the codes exactly as written in `codes`.
- benefit_question: a question about coverage, cost sharing, enrollment or rights that one of these
  documents answers. Set `plan` to the document id:
{PLAN_LIST}
- ambiguous: a benefit question where the plan cannot be determined from the question (e.g. "what is my
  deductible?" with no plan named). Leave `plan` empty.
- out_of_scope: anything else (medical advice, other topics, requests to do things)."""

ANSWER_SYSTEM = """Answer the question using ONLY the numbered plan excerpts. Write 1-4 short sentences.
Every sentence must cite exactly one excerpt id in `chunk_id`, and must be fully supported by that excerpt.
Quote dollar amounts, percentages and limits exactly as written. If the excerpts do not answer the
question, return an empty `sentences` list."""

VERIFY_SYSTEM = """You check citations. Reply supported=true only if the excerpt fully supports the
sentence (numbers, conditions and plan all match). Otherwise supported=false."""

CLARIFY = "Which plan is this about? I can answer for: " + "; ".join(name for _, name in PLANS.values()) + "."
REFUSE = ("I can only answer questions about the loaded health-plan documents and look up HCPCS Level II, "
          "CARC and RARC codes. I can't help with that one.")
NOT_FOUND = "I couldn't find a supported answer to that in {plan}."


class SemanticCache:
    """Answer cache keyed by (intent, plan) scope first, then query-embedding cosine similarity.
    A cached answer for one plan can never be served for another: scopes never share entries."""

    def __init__(self, threshold=0.92):
        self.threshold = threshold
        self.store = {}  # scope -> (matrix of unit vectors, list of values)

    def get(self, scope, vec):
        vecs, vals = self.store.get(scope, (None, []))
        if not vals:
            return None
        sims = vecs @ vec
        i = int(np.argmax(sims))
        return vals[i] if sims[i] >= self.threshold else None

    def put(self, scope, vec, value):
        vecs, vals = self.store.get(scope, (np.empty((0, len(vec)), np.float32), []))
        self.store[scope] = (np.vstack([vecs, vec]), vals + [value])


GROUP_CODES = ("CO-", "PR-", "OA-", "PI-", "CR-")  # X12 claim adjustment group codes


def lookup_code(code, codes):
    """Exact match only. An X12 group-code prefix ('CO-45') is stripped; nothing else is normalized
    beyond case and whitespace, so 'N-130' or 'A002' get no match rather than a guess."""
    c = code.strip().upper()
    keys = [c, c[3:]] if c.startswith(GROUP_CODES) else [c]
    hits = [(sys_, k, table[k]) for k in dict.fromkeys(keys) for sys_, table in codes.items() if k in table]
    return hits


class Copilot:
    def __init__(self, chunks, codes, cache_threshold=0.92, emb_cache=None, k=5, rrf_k=60):
        self.index = Index(chunks, emb_cache, rrf_k)
        self.codes = codes
        self.cache = SemanticCache(cache_threshold)
        self.k = k
        self.usage = {}

    # every model call goes through these two so cost is counted in one place
    def _complete(self, prompt, system, schema):
        out = llm.complete(prompt, system=system, schema=schema)
        self.usage["llm_in"] = self.usage.get("llm_in", 0) + llm.count_tokens(prompt + system)
        self.usage["llm_out"] = self.usage.get("llm_out", 0) + llm.count_tokens(out.model_dump_json())
        self.usage["llm_calls"] = self.usage.get("llm_calls", 0) + 1
        return out

    def _embed_query(self, q):
        self.usage["embed"] = self.usage.get("embed", 0) + llm.count_tokens(q)
        return unit(llm.embed([q])[0])

    def route(self, q):
        r = self._complete(q, ROUTER_SYSTEM, Route)
        # Guardrails on the router: only trust codes that literally appear in the question, and never
        # answer a benefit question without knowing which plan it is about.
        flat = q.upper().replace(" ", "")
        r.codes = [c for c in r.codes if c.strip() and c.upper().replace(" ", "") in flat]
        if r.intent == "code_lookup" and not r.codes:
            r.intent = "ambiguous"
        if r.intent == "benefit_question" and r.plan is None:
            r.intent = "ambiguous"
        return r

    def verify(self, sentence, chunk_text):
        prompt = f"Excerpt:\n{chunk_text}\n\nSentence:\n{sentence}"
        return self._complete(prompt, VERIFY_SYSTEM, Verdict).supported

    def generate(self, q, plan, ids):
        name = PLANS[plan][1] if plan else "all loaded plan documents"
        ctx = "\n\n".join(f"[{cid}]\n{self.index.by_id[cid]['text']}" for cid in ids)
        ans = self._complete(f"Plan: {name}\n\nExcerpts:\n{ctx}\n\nQuestion: {q}", ANSWER_SYSTEM, Answer)
        sents, waiting = [], False
        for s in ans.sentences:
            s.chunk_id = s.chunk_id.strip("[] ")  # models sometimes echo the brackets
            try:  # queue every sentence's check before giving up, so one bridge round answers them all
                ok = s.chunk_id in ids and self.verify(s.text, self.index.by_id[s.chunk_id]["text"])
            except llm.Pending:
                waiting, ok = True, False
            sents.append({"text": s.text, "chunk_id": s.chunk_id, "supported": ok})
        if waiting:
            raise llm.Pending("verify")
        kept = [f"{s['text']} [{s['chunk_id']}]" for s in sents if s["supported"]]
        return (" ".join(kept) or NOT_FOUND.format(plan=name)), sents

    def answer(self, q, use_cache=True, router=True):
        """router=False is the 'no router' baseline: everything goes to RAG over all documents."""
        t0, self.usage = time.perf_counter(), {}
        trace = {"query": q, "cache_hit": False, "retrieved": [], "sentences": []}
        r = self.route(q) if router else Route(intent="benefit_question")
        trace["route"] = r.model_dump()
        if r.intent == "code_lookup":
            lines = []
            for c in r.codes:
                hits = lookup_code(c, self.codes)
                lines += [f"{s} {k}: {d}" for s, k, d in hits] or [
                    f"{c}: no exact match in the HCPCS Level II (Oct 2026), CARC or RARC lists."]
            trace["answer"] = "\n".join(lines)
        elif r.intent == "ambiguous":
            trace["answer"] = CLARIFY
        elif r.intent == "out_of_scope":
            trace["answer"] = REFUSE
        else:
            qvec = self._embed_query(q)
            scope = (r.intent, r.plan)
            hit = self.cache.get(scope, qvec) if use_cache else None
            if hit:
                trace.update(hit, cache_hit=True)
            else:
                ids = self.index.search(q, r.plan, self.k, qvec=qvec)
                self.usage["rerank"] = self.index.last_rerank_tokens
                text, sents = self.generate(q, r.plan, ids)
                trace.update(answer=text, retrieved=ids, sentences=sents)
                if use_cache:
                    self.cache.put(scope, qvec, {"answer": text, "retrieved": ids, "sentences": sents})
        trace["usage"] = dict(self.usage)
        trace["latency_s"] = time.perf_counter() - t0
        return trace
