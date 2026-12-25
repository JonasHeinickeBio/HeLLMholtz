# Usage records, tracing and run statistics

Status: to build. Nothing here exists on main. The usage log it extends (`core/usage.py`, `hellm usage summary`) is proposed in PR #70, not merged. The cache is proposed in PR #60, not merged.

Tasks: T07, T09, T10, T11. Issue: #8.

## Purpose

PR #70 writes one record per call of `chat()` and `chat_raw()`. The records do not say which benchmark run or prompt they belong to, and nothing sends them to a tracing backend. These tasks correct the records, add the run context, export them, and show totals in the dashboard.

## Public interface

### T07 Cache hits

Issue: #72

No new interface. In `client.py` the provider part of `chat()` moves into a private function that carries the `@recorded("chat")` decorator:

```python
def chat(model, messages, *, temperature=None, max_tokens=None, cache=None, **kwargs) -> str: ...
    # signature of PR #60, unchanged; does the cache lookup and is not recorded

@recorded("chat")
def _provider_chat(model, messages, **call_args) -> str: ...
    # one record per request
```

`_provider_chat` returns a string, so `recorded` cannot read the token counts from the result. The call of `note_usage(response.usage)`, which PR #70 has in `chat()`, moves with it.

### T09 Run context

Issue: #74

```python
# core/usage.py
@dataclass
class UsageRecord:
    ...                                   # fields of PR #70, unchanged
    run_id: str | None = None
    prompt_id: str | None = None
    role: Literal["benchmark", "judge", "speed_probe"] | None = None

@contextmanager
def usage_context(
    *, run_id: str | None = None, prompt_id: str | None = None, role: str | None = None
) -> Iterator[None]: ...
```

`operation` gets the third value `"stream"` for the speed probe.

`run_benchmarks()` gets the parameter `run_id: str | None = None`. `hellm bench` creates the id once, from the start time, and passes it to the runner, the speed probe and the judges. The runner uses it for its file name. The second file that the CLI writes keeps its own time until [T17](T17-judging-checkpoint.md), which reuses this parameter.

### T10 Trace exporter

Issue: #75

```python
# integrations/tracing.py
def enable_tracing(endpoint: str, *, project: str = "hellmholtz") -> None: ...
def shutdown_tracing(timeout_seconds: float = 5.0) -> None: ...
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `HELLM_TRACE_ENDPOINT` | empty | OTLP over HTTP address, for example `http://localhost:6006/v1/traces`. Empty means that tracing is off |
| `HELLM_TRACE_PROJECT` | `hellmholtz` | Project name shown in the backend |
| `OTEL_EXPORTER_OTLP_HEADERS` | empty | Read by the OpenTelemetry package itself. Carries the key of a hosted backend |

New optional extra `tracing` with `opentelemetry-sdk` and `opentelemetry-exporter-otlp-proto-http`. The issue asks for a backend, so a new dependency is needed; which one depends on D1.

`get_settings()` returns both settings. The CLI enables tracing once, before the command runs. Python callers call `enable_tracing()` themselves.

If D1 picks a hosted backend, `weekly-benchmark.yml` passes the endpoint and a repository secret for the headers to the benchmark step. With a local backend the workflow stays as it is, and only local runs are visible.

### T11 Usage in the dashboard

Issue: #8

`scripts/build_dashboard.py` gets two options: `--usage FILE` (the JSONL log of the run) and `--prices FILE` (optional, see D2).

In `weekly-benchmark.yml` the benchmark step sets `HELLM_USAGE_LOG` to a file in `$RUNNER_TEMP`, and the dashboard step passes it with `--usage`. The log itself is not committed.

```yaml
# prices file, only if D2 asks for cost
currency: USD
models:
  "openai:gpt-4o": {input_per_million: 0.0, output_per_million: 0.0}
```

## Inputs and outputs

A record with context, as one JSON line:

```json
{"timestamp": "2027-01-10T00:05:00+00:00", "model": "blablador:alias-fast", "operation": "chat_raw",
 "latency_seconds": 1.2, "prompt_tokens": 80, "completion_tokens": 40, "total_tokens": 120,
 "ok": true, "error_type": null, "run_id": "2027-01-10T00-00-00", "prompt_id": "reasoning_01", "role": "benchmark"}
```

Span per record: name `chat MODEL`, start time from `timestamp`, end time from `latency_seconds`, attributes `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `hellm.run_id`, `hellm.prompt_id`, `hellm.role`, `error.type`. All records with the same `run_id` share one trace, whose root span is named `benchmark RUN_ID`. Records without `run_id` get a trace each.

Block in `docs/benchmark/data.json`:

```json
{"usage": {"run_id": "...", "models": [
  {"model": "alias-fast", "calls": 73, "failures": 1, "prompt_tokens": 0, "completion_tokens": 0,
   "mean_latency_s": 0.0, "p95_latency_s": 0.0, "cost": null}]}}
```

## Invariants and error behaviour

- A call answered from the cache writes no record. A cache miss writes exactly one.
- Records and spans never contain messages, answers, error texts or keys. This rule comes from PR #70 and also applies to the exporter.
- The context follows the work into threads. The runner, the judge panel and the speed probe use thread pools, and a `ContextVar` is not copied into pool threads, so `usage_context` is entered inside the worker function.
- The run id is the one in the name of the runner's result file.
- `summarise()` still accepts lines written before T09.
- Tracing never fails a model call. A backend that does not answer gives one warning per process, as other sinks in PR #70 do.
- If `HELLM_TRACE_ENDPOINT` is set and the extra is missing, the command stops with exit code 1 and names the extra.
- `shutdown_tracing()` runs at exit and gives up after its timeout.
- The dashboard builds without `--usage`. The previous `usage` block is then left out, since old numbers would look like those of the new run.
- A model without a price has `cost: null`. A missing price is never shown as 0.

## Limits

Targets, not measured:

- Recording and handing over one record takes less than 1 ms, since export is done in batches in the background.
- At most 2048 spans wait in memory. More are dropped with a warning.

## Tests to write

- `tests/core/test_usage.py`: `test_cache_hit_is_not_recorded`, `test_context_is_recorded`, `test_old_lines_still_load`.
- `tests/benchmark/test_resume_and_parallel.py`: `test_benchmark_records_carry_run_and_prompt` with `max_concurrent=2`; the same for the judge and the speed probe.
- `tests/integrations/test_tracing.py` with the in-memory exporter of the OpenTelemetry SDK: one trace per run, attributes, no message text in any attribute, backend error, missing extra.
- `tests/benchmark/`: `build_dashboard` with and without `--usage` and `--prices`.

How they run in CI: the `tests` job of `quality.yml` (PR #59) installs only `--extras mcp`, and `publish.yml` installs no extra. This task adds `--extras tracing` to the `tests` and `typecheck` jobs of `quality.yml` and to the test job of `publish.yml`. The test files start with `pytest.importorskip("opentelemetry.sdk")`, so that a local run without the extra still works. In CI they have to run: the log of the `tests` job may not list them as skipped.

## Acceptance criteria

1. Two equal calls with the cache on give one provider call and one record.
2. A mocked benchmark of 2 models and 3 prompts with one judge gives records that all have the same `run_id`, a `prompt_id`, and the role `benchmark` or `judge`.
3. With the in-memory exporter a mocked benchmark of 2 models and 3 prompts with one judge gives one trace, with one child span per record.
4. With no setting, `python -c "import sys, hellmholtz.client; print('opentelemetry' in sys.modules)"` prints `False`.
5. `data.json` from a run with `--usage` has one entry per model, and the page shows it.
6. The first weekly run after T11 publishes a `data.json` with the `usage` block.
7. T10: the `tests` job of `quality.yml` runs `tests/integrations/test_tracing.py` without a skip.
8. T10, live model run: `hellm bench --quick --models blablador:alias-fast` with the endpoint set is visible in the backend chosen in D1, with tokens and latency. The pull request has a screenshot.
9. T09: a mocked speed probe gives two records per model with the role `speed_probe`, and `hellm usage summary` still reads a log line without the new fields.

## Non-goals

- Storing prompts or answers in the backend.
- Tracing requests of the LiteLLM proxy. They do not pass through the client.
- A trace view inside the dashboard.
- Built-in prices.

## Open questions

- D1: with a hosted product, does its OTLP endpoint accept these attributes, or is its own package needed?
- D2: whether cost is shown.
