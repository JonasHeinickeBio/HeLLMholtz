# Requests, retries, fallback and routing in the client

Status: to build. Nothing here exists on main, except the fallback chain `chat_with_fallback()` that T24 uses.

Tasks: T22, T23, T24, T25. Issue: #4.

## Purpose

The benchmark waits out rate limits, the client does not. The CLI ignores the configured fallback list. No code chooses between models by preference. These tasks close the rest of #4 and fix three small request defects.

## Public interface

### T22 Request defaults

Issue: #84

- `hellm chat --max-tokens N` passes the value on both paths.
- `chat()` passes `timeout=HELLM_REQUEST_TIMEOUT` unless the caller gives one, as `chat_raw()` does.
- `BlabladorManager.fetch_models(use_cache=True, max_age_seconds=86400)`. A failed request raises `ModelListError`.

### T23 Rate limits

Issue: #85

```python
# core/retry.py, moved from benchmark/runner.py
def is_retryable(error: Exception) -> bool: ...
def is_rate_limited(error: Exception) -> bool: ...
def is_model_unavailable(error: Exception) -> bool: ...
def retry_after_seconds(error: BaseException) -> float | None: ...
def call_with_retry(func, *, max_wait_seconds: float, on_wait=None, **kwargs) -> Any: ...
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `HELLM_MAX_RETRY_WAIT` | `30` | Longest total wait of one `chat()` call in seconds. `0` turns retries off |

### T24 Configured fallback

Issue: #86

- `hellm chat --no-fallback` ignores `HELLM_FALLBACK_MODELS`.
- `hellm chat-interactive` (PR #65) follows the same rule and shows the model that answered.
- The MCP tools `ask_external` and `chat_external` use the list only for calls without an explicit `model`. The input schema does not change. If a fallback answered, the first line of the text is `[answered by MODEL]`.

### T25 Routing preference

Issue: #4

```python
# core/router.py
Preference = Literal["quality", "speed", "cost"]

@dataclass(frozen=True)
class Choice:
    model: str
    reason: str

class ModelRouter:
    def __init__(self, data: Path | None = None, prices: Path | None = None) -> None: ...
    def choose(self, prefer: Preference, *, category: str | None = None,
               candidates: list[str] | None = None) -> Choice: ...
```

`ClientManager.get_router()` returns the shared router. The router returns names with the provider, `blablador:NAME`. The rows of `data.json` have the bare name, and all of them are Blablador models. `candidates` may have either form.

CLI: `hellm chat --prefer quality|speed|cost`. `--model` is a required option today. It becomes optional, and exactly one of the two has to be given. Both or neither is an error with exit code 2, as for a missing required option.

Setting: `HELLM_ROUTING_DATA`, the path of a `data.json` file. The default is a copy in the package. `publish.yml` copies `docs/benchmark/data.json` there when it builds a release, so the copy is as old as the release.

## Inputs and outputs

The router reads `docs/benchmark/data.json` as `scripts/build_dashboard.py` writes it: per row `model`, `score`, `categories`, `speed_score`, `reliability`. For `cost` it needs the price file of [T11](observability.md#t11-usage-in-the-dashboard).

| Preference | Order |
| --- | --- |
| `quality` | `score`, or the score of `category`, highest first |
| `speed` | `speed_score`, highest first, only models within 10 points of the best score |
| `cost` | output price, lowest first, only models within 10 points of the best score |

Models with a `reliability` below 95 percent are left out.

## Invariants and error behaviour

- The benchmark runner behaves as before T23. Its tests are not changed, apart from import paths.
- `chat()` retries rate limits, restarts and lost connections. It does not retry wrong keys, unknown models or invalid requests.
- If `Retry-After` is longer than the time that is left, `chat()` raises at once and the message says how long the provider asked to wait. With a fallback list the next model is tried without waiting.
- The retries of the OpenAI SDK are turned off for these calls, so that waits do not add up.
- A fallback to another provider happens only if the user wrote that provider into the option or the variable.
- A fallback answer always names its model, on stderr in the CLI.
- The router chooses only among models that the provider lists at that moment, if the list can be read. It never sends a request to a model to test it.
- If the data file is older than 60 days, the router logs a warning with the date and the name of the setting for a newer file.
- `--prefer cost` without a price file ends with exit code 1 and says which file is missing.
- Every choice is logged at level INFO with model, preference and the values that decided.

## Limits

Targets: choosing a model from the data file takes less than 50 ms. One `chat()` call waits at most `HELLM_MAX_RETRY_WAIT` seconds between attempts, plus the request timeout per attempt.

## Tests to write

- `tests/cli/`: `test_max_tokens_without_fallback`, `test_env_fallback_is_used`, `test_no_fallback_flag`, `test_prefer_and_model_conflict`, `test_neither_prefer_nor_model`.
- `tests/core/test_retry.py`: each error class, `Retry-After` shorter and longer than the time left, no retry on a wrong key. Time is faked.
- `tests/core/test_router.py`: order per preference, category, reliability limit, old data, missing prices, unlisted model.
- `tests/mcp/`: fallback without `model`, none with `model`.
- `tests/benchmark/test_model_manager_core.py`: expired cache, failed request.

## Acceptance criteria

1. With a provider that always raises a connection error and `HELLM_FALLBACK_MODELS=ollama:test`, `hellm chat --model blablador:x hi` prints the answer of the fake Ollama and exits with 0. This is the "provider outage" of M2.
2. The same call without the variable exits with 1.
3. A 429 with `Retry-After: 2` is answered after one wait; with `Retry-After: 120` it fails at once, and the message contains `120`.
4. `ModelRouter(data=FIXTURE).choose("quality").model` is `blablador:` plus the name of the row with the highest score.
5. All existing tests under `tests/benchmark/` pass.
6. `hellm chat --model blablador:x --max-tokens 5 hi` with a fake client sends `max_tokens=5` and the timeout of `HELLM_REQUEST_TIMEOUT`.
7. `fetch_models()` with a cache file older than 24 hours sends a request. If that fails, `hellm manager list` exits with code 1.
8. With a fake provider that fails, the tool `ask_external` without `model` answers from `HELLM_FALLBACK_MODELS` and names the model. With `model` it returns the error.

## Non-goals

- Pacing for single chat calls across processes.
- Choosing a model by reading the prompt.
- Load balancing over several keys.

## Open questions

- D3: whether T25 is built, and with which preferences.
- D4: whether the variable alone is enough for a change of provider.
- D2: whether a price file exists.
