"""The only file that talks to a model. Everything else calls these three functions.

Contract:
  complete(prompt, system=None, schema=None) -> str, or a validated `schema` instance (Pydantic class).
  embed(texts) -> list[list[float]]   one unit vector per input text, same dimension for all.
  rerank(query, docs) -> list[float]  one relevance score per doc, higher = more relevant.

How it is wired here (no API key, no fine-tuning anywhere):
  complete  record-and-replay through bridge.py. Answers come from Claude Sonnet / Haiku running as Claude
            Code agents; each answer is stored with the model that wrote it in .bridge/answers/. A request
            with no stored answer is written to .bridge/pending/ and raises Pending.
  embed     BAAI/bge-small-en-v1.5 (sentence-transformers, runs locally, off the shelf).
  rerank    cross-encoder/ms-marco-MiniLM-L-6-v2 (sentence-transformers, runs locally, off the shelf).
To use a paid API instead, replace `complete` with a real call; nothing else changes.
"""
import hashlib
import json

from bridge import ANSWERS, PENDING

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
COMPLETE_MODEL = "Claude Sonnet / Haiku via Claude Code agents (record-and-replay; see bridge.py)"


MISSES = set()  # requests this process could not answer from the store


class Pending(Exception):
    """No stored answer for this request yet; it has been written to .bridge/pending/."""


def _key(req):
    return hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()[:24]


def complete(prompt, system=None, schema=None):
    req = {"system": system, "prompt": prompt, "schema": schema.model_json_schema() if schema else None}
    key = _key(req)
    f = ANSWERS / f"{key}.json"
    if not f.exists():
        PENDING.mkdir(parents=True, exist_ok=True)
        p = PENDING / f"{key}.json"
        if not p.exists():
            p.write_text(json.dumps({"key": key, **req}))
        MISSES.add(key)
        raise Pending(key)
    out = json.loads(f.read_text())["output"]
    if schema is None:
        return out
    return schema.model_validate_json(out) if isinstance(out, str) else schema.model_validate(out)


def pending_count():
    """Requests this run needed but found no answer for."""
    return len(MISSES)


_models = {}


def _model(kind):
    if kind not in _models:
        from sentence_transformers import CrossEncoder, SentenceTransformer
        _models[kind] = SentenceTransformer(EMBED_MODEL) if kind == "embed" else CrossEncoder(RERANK_MODEL)
    return _models[kind]


def embed(texts):
    return _model("embed").encode(list(texts), normalize_embeddings=True, batch_size=32).tolist()


def rerank(query, docs):
    return _model("rerank").predict([(query, d) for d in docs]).tolist()


def count_tokens(text):
    # ponytail: chars/4 estimate; agents report no usage, so this is the only cost signal.
    return max(1, len(text) // 4)
