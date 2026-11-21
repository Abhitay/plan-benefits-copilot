"""The only file that talks to a model provider. Wire these three functions and everything runs.

Contract:
  complete(prompt, system=None, schema=None) -> str, or a validated `schema` instance when schema is a
      Pydantic model class (ask the provider for JSON matching schema.model_json_schema(), then return
      schema.model_validate_json(raw)).
  embed(texts) -> list[list[float]]   one vector per input text, same dimension for all.
  rerank(query, docs) -> list[float]  one relevance score per doc, higher = more relevant.

No fine-tuning anywhere: these are plain inference calls against off-the-shelf models.
"""


def complete(prompt, system=None, schema=None):
    raise NotImplementedError("wire your provider here")


def embed(texts):
    raise NotImplementedError("wire your provider here")


def rerank(query, docs):
    raise NotImplementedError("wire your provider here")


def count_tokens(text):
    # ponytail: chars/4 estimate; swap for the provider's tokenizer or its usage field for exact cost.
    return max(1, len(text) // 4)
