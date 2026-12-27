# Local models

Status: to build. Nothing here exists on main. `hellm ollama pull`, `rm`, `show` and `hellm bench --local` are proposed in PR #69, not merged.

Tasks: T27, T28. Issue: #5.

## Purpose

#5 names vLLM and asks for default settings that suit local models. Local models are slower, handle few requests at once, and need no pacing.

## Public interface

### T27 vLLM and local defaults

Issue: #87

Model names `vllm:NAME`. vLLM serves the OpenAI format, so the provider is a subclass of the `OpenaiProvider` in `aisuite`, in the same way as the Ollama provider there:

```python
# providers/vllm.py
class VllmProvider(OpenaiProvider):
    def __init__(self, **config: Any) -> None: ...

def list_vllm_models(base_url: str | None = None) -> list[str]: ...
```

It is registered in `ClientManager` next to the Blablador provider. `hellm models vllm` lists the served models.

| Setting | Default | Meaning |
| --- | --- | --- |
| `HELLM_VLLM_URL` | `http://localhost:8000/v1` | Address of the server |
| `VLLM_API_KEY` | empty | Only if the server was started with a key |
| `HELLM_LOCAL_TIMEOUT` | `600` | Request timeout in seconds for `ollama:` and `vllm:` |

### T28 Local benchmark run

Issue: #5

No new interface. `docs/benchmarking.md` gets the section "Benchmark a local model" with the commands that were run.

## Inputs and outputs

As for other chat models. Benchmark records keep the full name, `vllm:NAME` or `ollama:NAME`.

## Invariants and error behaviour

- The local defaults apply only to `ollama:` and `vllm:`. `HELLM_REQUEST_TIMEOUT`, if set, wins over `HELLM_LOCAL_TIMEOUT`.
- `hellm bench --local` uses `--concurrency 1` and skips pacing unless the user says otherwise.
- If the server does not answer, the message has the address and the name of the setting, as for Ollama.
- `vllm` is added to the known providers of the fallback chain, so `vllm:NAME` is not read as an Ollama model.
- The CLI accepts a Hugging Face name with a slash after `vllm:`.

## Limits

No speed targets. Local speed depends on the machine.

## Tests to write

- `tests/providers/test_vllm.py` against a small HTTP server in the test: chat, list, wrong address, key header.
- `tests/core/`: timeout per provider, `HELLM_REQUEST_TIMEOUT` wins.
- `tests/cli/`: `--local` sets concurrency 1, an explicit `--concurrency` wins.

## Acceptance criteria

1. `chat("vllm:org/model", ...)` sends one POST to `HELLM_VLLM_URL` plus `/chat/completions` with `"model": "org/model"`.
2. `_fallback_chain("blablador:x", ["vllm:m"])` returns `["vllm:m"]`.
3. Live model run (T28): `hellm bench --local --quick` followed by `hellm report FILE --format markdown` gives a report that contains the local model with a score. The pull request states the model, the machine and the time it took.

## Non-goals

- Starting or managing a vLLM server.
- Publishing local results on the public leaderboard.

## Open questions

- D5: whether vLLM is in scope. Without it T27 is only the local defaults, and #5 gets a note.
