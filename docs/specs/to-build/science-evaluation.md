# Scientific datasets in the benchmark

Status: to build. Nothing here exists on main. The tasks `hellm_pubmedqa` and `hellm_sciq`, the group `helmholtz_science`, `write_results()` and `hellm lm-eval --output` are proposed in PR #62, not merged.

Tasks: T12, T13, T14, T15. Issue: #3.

## Purpose

After PR #62 a science task can be run by hand against Blablador. Its requests bypass the rate limits and the usage log, other providers except OpenAI still go to the wrong address, and the scores end up in a single file. These tasks run lm-eval through the package's own client, put the scores into the published reports, and run the tasks on a schedule.

## Public interface

### T12 lm-eval through the client

Issue: #76

A small adapter, registered with lm-eval under the name `hellmholtz`. `run_lm_eval()` keeps its signature from PR #62 and uses the adapter for every model name with a provider.

```python
# integrations/lm_eval.py
class HellmLM(lm_eval.api.model.LM):
    def __init__(self, model: str, workers: int = 4) -> None: ...
    def generate_until(self, requests: list[Instance], disable_tqdm: bool = False) -> list[str]: ...
    def loglikelihood(self, requests, disable_tqdm=False): ...           # raises, see below
    def loglikelihood_rolling(self, requests, disable_tqdm=False): ...   # raises, see below
```

The adapter replaces the environment handling (`_openai_key`) and the choice of addresses from PR #62. The class is defined only when lm-eval is installed.

### T13 Scores in the reports

Issue: #77

- `scripts/build_dashboard.py --science FILE...` reads one or more files from `write_results()`.
- `write_results()` of PR #62 names its files with `output.with_suffix(".json")`. For `science_deepseek-v4.1-flash-at-hzdr` that gives `science_deepseek-v4.json`, so two models can overwrite each other. The function is changed: a trailing `.json` or `.md` is removed, and the suffixes are then appended.
- `scripts/build_docs.py` writes the section "Scientific datasets" into `docs/performance.md` and the wiki pages.

### T14 Workflow step

Issue: #3

New input `science` (boolean, default `false`) of `weekly-benchmark.yml` for manual runs. The monthly full run sets it to true. Changes to the workflow:

1. "Install dependencies" runs `poetry install --extras eval`. Today it installs no extra, so `lm_eval` is missing.
2. A new step "Science tasks" between "Run benchmark" and "Build dashboard", with `SELECTED` from the step "Select models" and `continue-on-error: true`:

```bash
FAILED=0
for MODEL in ${SELECTED//,/ }; do
  NAME=$(printf '%s' "${MODEL#blablador:}" | tr -c 'A-Za-z0-9.-' '_')
  poetry run hellm lm-eval "$MODEL" helmholtz_science --limit 50 \
    --output "results/science_$NAME.json" || FAILED=1
done
exit $FAILED
```

3. "Build dashboard" adds `--science` with the files that exist:

```bash
shopt -s nullglob
SCIENCE=(results/science_*.json)
if [ ${#SCIENCE[@]} -gt 0 ]; then SCIENCE=(--science "${SCIENCE[@]}"); fi
poetry run python scripts/build_dashboard.py "$RESULTS" --run-id "$RUN_ID" "${SCIENCE[@]}"
```

4. A last step fails the job if the outcome of "Science tasks" was `failure`, after the results are published.

`tasks` is a positional argument of `hellm lm-eval`, not an option.

### T15 Physics task

Issue: #78

`integrations/lm_eval_tasks/hellm_physics.yaml`, listed in the group `helmholtz_science`. It is built like `hellm_sciq`: a question with lettered options and an extraction rule for the letter.

## Inputs and outputs

Input of the dashboard, as written by PR #62:

```json
{"model": "blablador:alias-fast", "results": {"hellm_pubmedqa": {"exact_match,extract": 0.0, "exact_match_stderr,extract": 0.0}}}
```

T13 adds the keys `date` and `limit` to that file. Stored in `reports/results_latest.json` and shown in `docs/benchmark/data.json`:

```json
{"science": [{"model": "alias-fast", "task": "hellm_pubmedqa", "metric": "exact_match",
              "score": 0.0, "stderr": 0.0, "questions": 50, "date": "2027-02-01"}]}
```

## Invariants and error behaviour

- Every request of the adapter goes through `chat_raw()` and, for `blablador:` models, first through `wait_turn()`. Retries use the helper that the benchmark runner uses.
- Results are returned in the order of the requests, although they run in parallel.
- `until`, `max_gen_toks` and `temperature` of a task are passed on. A stop text that a provider rejects is applied to the answer afterwards.
- `loglikelihood` raises `NotImplementedError` with this message: the task needs token probabilities, chat models do not provide them, use a task of type `generate_until`.
- A failed request after all retries ends the run with an error. Counting it as a wrong answer would lower the score without a reason that the reader can see.
- Reasoning text is removed with `strip_reasoning()` from `benchmark/checks.py` before the answer is extracted.
- Science scores do not change `final_score` or the rank in the main table. They come from another scale.
- A new science file replaces the entries of its own model and task only.
- A failed science step does not stop the publishing of the ordinary benchmark. The job is marked as failed afterwards.
- Every selected model has its own result file, also if its name contains dots.

## Limits

Targets, not measured:

- 50 questions per task and model. A score from 50 questions has a standard error of up to 7 percentage points, so the report shows it next to the score.
- At the smallest external rate limit in the registry (20 requests a minute, of which 80 percent are used), 100 questions take at least 6 minutes per model.

## Tests to write

- `tests/integrations/test_lm_eval.py`: `test_requests_go_through_chat_raw` for all five providers, `test_blablador_is_paced`, `test_order_is_kept`, `test_loglikelihood_is_refused`, `test_failed_request_raises`.
- `tests/benchmark/`: science block in `data.json`, replacement by model and task, build without science files, table in the leaderboard.
- T13: `test_output_name_with_dots` for `write_results()`.
- T15: the task with lm-eval's `dummy` model and `--limit 2`, with a local sample in place of the download.
- T14: `actionlint` in `quality.yml` checks the workflow file. The step itself is only tested by the live run.

How they run in CI: the `tests` job of `quality.yml` (PR #59) installs only `--extras mcp`, and `publish.yml` installs no extra. This task adds `--extras eval` to the `tests` and `typecheck` jobs of `quality.yml` and to the test job of `publish.yml`. The test files start with `pytest.importorskip("lm_eval")`, so that a local run without the extra still works. In CI they have to run: the log of the `tests` job may not list them as skipped.

The tests of T13 read small JSON files and need no extra. With the adapter of T12 the package sends the requests itself, so `lm-eval[api]` is not needed.

## Acceptance criteria

1. With `chat_raw` replaced by a fake that answers `yes`, `run_lm_eval("google:x", ["hellm_pubmedqa"], limit=2)` finishes and the fake saw the model `google:x`.
2. The tests need no network and no key.
3. `python scripts/build_dashboard.py RESULTS --science FILE --out-dir TMP --reports-dir TMP --readme TMP/README.md --store TMP/store.json --history TMP/history.json` writes the science block, and `TMP/leaderboard.md` has the table. Nothing in the checkout changes.
4. `write_results()` with the output `science_a-4.1-x` writes `science_a-4.1-x.json` and `science_a-4.1-x.md`.
5. T12: the `tests` job of `quality.yml` runs `tests/integrations/test_lm_eval.py` without a skip.
6. T14: with a science step that fails for one model, the ordinary results are still published and the job ends red.
7. T14, live model run: a manual workflow run with `science` on is green, and its pull request shows at least one PubMedQA or SciQ score in `reports/leaderboard.md`.
8. T15: `run_lm_eval("dummy", ["hellm_physics"], limit=2)` finishes in a test, and `docs/usage.md` lists the task.

## Non-goals

- Tasks that need token probabilities.
- Few-shot settings for science tasks.
- Local Hugging Face models. `hellm lm-eval hf ...` is passed through as today.

## Open questions

- D7: models, number of questions, schedule, and whether T15 is built. MMLU has physics subjects that could be used; its licence and size have to be checked first.
