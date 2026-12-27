# T29 Semantic cache

Issue: none until D6 is decided.

Status: to build. Nothing here exists on main. It is only built if D6 asks for it. The exact-match cache `core/cache.py` is proposed in PR #60, not merged.

## Purpose

Return a stored answer when a new question means the same as an earlier one. This is the last open checklist item of #11.

## Public interface

```python
# core/cache.py
class SemanticCache:
    def __init__(self, cache: ResponseCache, embed: Callable[[list[str]], list[list[float]]],
                 threshold: float) -> None: ...
    def get(self, model: str, messages: Sequence[Mapping[str, Any]], call_args: Mapping[str, Any]) -> str | None: ...
    def set(self, model: str, messages: Sequence[Mapping[str, Any]], call_args: Mapping[str, Any], response: str) -> None: ...
```

`chat(cache="semantic")`. Embeddings come from `core/embeddings.py`, which [T35](rag.md#t35-index) adds. This task therefore waits for T35, which is part of M3.

| Setting | Default | Meaning |
| --- | --- | --- |
| `HELLM_CACHE_SEMANTIC` | `0` | Needs `HELLM_CACHE=1` as well |
| `HELLM_CACHE_THRESHOLD` | `0.95` | Smallest cosine similarity for a hit. A starting value that has to be checked with real questions |

## Inputs and outputs

A second table in `responses.sqlite3`: key, embedding model, vector as bytes, hash of everything that has to be equal. The comparison runs in Python over the rows with the same hash.

## Invariants and error behaviour

- Only the last user message is compared by meaning. Model, system prompt, earlier messages and call settings have to be equal.
- The exact cache is asked first. It costs no request.
- A failed embedding request counts as a miss and never fails the chat call.
- Vectors of different embedding models are never compared.
- Off by default. The benchmark, the judges and the anonymizer never use it.
- A hit is logged at level INFO with its similarity.

## Limits

Targets: at most 10000 entries, as in the exact cache. A lookup without the embedding request takes less than 100 ms at that size.

## Tests to write

`tests/core/test_semantic_cache.py` with fixed vectors: hit, miss, other system prompt, other model, other embedding model, failed embedding, expired entry.

## Acceptance criteria

1. With vectors of similarity 0.96 the second question makes no provider call, with 0.94 it makes one.
2. A question with the same meaning and another system prompt makes a provider call.
3. With only `HELLM_CACHE=1` no embedding request is sent.

## Non-goals

A vector database, sharing the cache between users, a check whether the answer fits.

## Open questions

- D6: build or descope. Descoping is the proposal.
