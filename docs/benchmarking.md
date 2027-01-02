# Benchmarking and the leaderboard

HeLLMholtz benchmarks every available Blablador chat model on a fixed prompt suite and
publishes the result as an auto-updating leaderboard.

- **Live dashboard:** <https://jonasheinickebio.github.io/HeLLMholtz/benchmark/>
- **Static copy:** the *Model Leaderboard* section of the README (rewritten on every run)
- **Raw data:** `docs/benchmark/data.json`, history in `reports/history.json`

## How a response is scored

Every run gets a score from 0 to 100 built from two independent signals.

| Signal | What it is | Used for |
|---|---|---|
| **Checks** | Deterministic: exact final answers, executed unit tests, JSON schema, word/sentence limits, required/forbidden content | Anything verifiable (math, code, instruction following, extraction) |
| **Judge panel** | Blind LLM judges grade correctness, completeness, instruction following and clarity (1-5 each) against a reference answer and a per-prompt rubric | Open-ended answers (creative, medical, knowledge, summaries) |

* Prompts that have checks and a rubric blend them: `60% checks + 40% judge`.
* Prompts fully covered by checks are **not** judged - deterministic results are authoritative.
* A failed, truncated or empty run scores **0**; a model that errors on half the prompts cannot
  outrank one that answers all of them. Reliability is shown separately.
* The overall score is the mean of the **category** means, so a category with many prompts does
  not dominate. The dashboard shows a 95% confidence interval.

### Why the scoring is strict

A first version saturated: 70 % of judge verdicts were perfect, 78 % of runs scored 99 or more and
39 of 58 prompts were solved by at least 90 % of the models. Three measures keep the leaderboard
critical (all in `benchmark/scoring.py`):

* **Judge credit is non-linear.** The judge score counts as `judge ** 1.8`: a "minor flaw" (4/5)
  is worth 0.60, "partly right" (3/5) 0.29, and only a flawless answer keeps full credit. The judge
  is also told to assume a flaw until it has checked the answer, and to reserve 5 for answers where
  it found nothing to fix.
* **Prompts are weighted by difficulty** (easy 0.4, medium 1.0, hard 2.5) inside each category, so the
  many easy prompts every model solves cannot push the field against the ceiling.
* **Prompts are weighted by how much they tell models apart.** On top of the difficulty weight, each
  prompt counts `4 * p * (1 - p)` (at least 0.15), where `p` is the share of models scoring 90 or more
  on it: a prompt every model solves carries almost no weight, one that splits the field carries full
  weight. The unweighted macro mean stays available as `raw_score` in `data.json`.
* **A separate `Hard` score** (mean over the difficulty-3 prompts) is shown next to the overall score.

Stored records keep their raw auto and judge scores; the leaderboard recomputes every final score
under the current policy, so old and new runs are comparable.

### Judge design

The judge never sees which model wrote the answer, receives a reference and rubric when the
prompt defines them, must answer in JSON (analysis first, then scores), and runs at temperature 0.
Judges form a panel (default: `alias-huge` + `alias-deepseek-v41-flash-booster`); scores are
averaged, the disagreement is stored as `judge_spread`, and **a judge never grades its own
model** (self-preference bias).

### Adding a prompt

Append a `_p(...)` call to `src/hellmholtz/benchmark/prompts.py` with a stable `id`, a category,
`checks` and/or `reference` + `rubric`, then add a gold answer to
`tests/benchmark/test_checks_and_scoring.py` - the test suite verifies that every prompt
accepts a correct answer. See `src/hellmholtz/benchmark/checks.py` for the check types.

## Speed and reasoning behaviour

Quality and speed are reported separately; the speed probe never touches the score.

* **Speed probe.** After the quality prompts, every model gets two streamed requests
  with a fixed short task (`hellm bench --speed-probe`, on by default;
  `--no-speed-probe` skips it). It measures **time to first token (TTFT)** and **decode
  throughput** (tokens after the first, per second). End-to-end latency from the quality
  prompts is kept too, but it mixes in answer length and thinking time.
* **Speed score (0-100).** Mean of two log-scaled parts: throughput (10 tok/s = 0,
  200 tok/s = 100) and TTFT (10 s = 0, 0.3 s = 100). Without a probe the score falls back
  to throughput from the quality runs.
* **Reasoning prompts.** Twelve multi-step problems with unique, machine-checkable
  answers (rate/probability puzzles, ordering and river-crossing planning, ...). Beyond
  the final answer, the judge also rates the working through a process rubric, so a lucky
  guess does not score like a sound derivation.
* **Thinking behaviour.** `Think %` is the share of output tokens spent on reasoning,
  from the provider's `reasoning_tokens` or estimated from `reasoning` (Blablador) or `reasoning_content` /
  `<think>` blocks. `Cut-off %` is the share of runs that hit the token limit
  (`finish_reason=length`), typically reasoning models running out of budget.

## Tiers: quick vs. full

| Tier | Prompts | When |
|---|---|---|
| `quick` (`hellm bench --quick`) | 20, at least one per category | every Sunday |
| full (`--all-prompts`) | 58 | 1st of the month, newly available models, manual runs |

Results merge per (model, prompt), so a quick run refreshes the quick prompts and the rest of
the leaderboard keeps the values from the last full run. Trigger either manually with the
workflow's `mode` input.

## Running it yourself

```bash
# Everything available, 8 workers, judged by the default panel (~1 h)
hellm bench --models "$(python scripts/select_models.py)" --all-prompts \
  --temperatures 0.2 --replications 1 --max-tokens 4096 --concurrency 8 --evaluate-with default

# Only models that appeared since the last committed models_status.yaml
python scripts/select_models.py --new-since HEAD

# Re-score and (re-)judge an existing results file; resumable, never self-judges
python scripts/run_llm_judge.py results/benchmark_X.json --workers 4

# Rebuild dashboard, README leaderboard and history from a judged file
python scripts/build_dashboard.py results/benchmark_X.json
```

Reasoning models need a generous `--max-tokens` (4096) or
they spend the budget thinking and return an empty answer. `HELLM_REQUEST_TIMEOUT` (default
120 s) bounds each request.

`hellm bench` writes one `results/benchmark_RUN.json` per run. While it runs, answers and judge
verdicts are appended to `results/benchmark_RUN.partial.jsonl`; a later line for the same answer
replaces the earlier one. After an interruption, repeat the command with
`--resume results/benchmark_RUN.partial.jsonl`: successful answers are not requested again and
judged answers are not judged again. The speed probe runs again.

## Hard tier

The first suite saturated: in December 2026 most strong models scored 95-100 and the leaderboard
differences were within noise. `hellm bench --hard` runs the difficulty-3 prompts only (inclusion-
exclusion counting, conditional probability, code that must survive edge cases, five simultaneous
formatting constraints, a log aggregation). All are machine-checkable. The weekly workflow's full
run includes them; their results merge into the leaderboard per model and prompt.

## Rate limits and model selection

Blablador limits requests per key and per exact model string (see
[Blablador API](blablador-api.md#rate-limits)). The benchmark therefore

* spaces requests per model at 80 % of the documented limit (`benchmark/pacing.py`, tier from
  `BLABLADOR_RATE_TIER`, default `external`; `HELLM_NO_PACING=1` switches it off), for the
  benchmark prompts and for every judge call;
* waits for `Retry-After` on a 429 instead of hammering a model that is locked for 60-120 s, and
  blocks every worker of that model for the lockout; each lockout also halves that model's request
  rate for the rest of the run (down to 1/8), because a 429 despite pacing means the real limit is
  lower than assumed (shared or punished key);
* paces the speed probe the same way as the quality prompts;
* waits 10, 30 and 90 s on a 503 (the model is being restarted) instead of retrying within seconds;
* asks the judges of a panel at the same time, since each judge model has its own limit;
* selects aliases and bare ids only (`scripts/select_models.py`; `--include-descriptive` adds the
  long display names), because descriptive names share the slow default bucket and duplicate the
  alias of the same deployment.

## Charts in the README

`scripts/build_dashboard.py` also writes `reports/scatter.svg` (quality against speed with the
Pareto frontier) and `reports/heatmap.svg` (score by category for the top models) through
`scripts/charts.py`; the README block between the `LEADERBOARD` markers embeds them next to the
leaderboard bars. All three follow the light and dark theme.

## Docs and wiki pages

`scripts/build_docs.py` turns the dashboard data into `docs/performance.md`, the model table in
`docs/models.md` (between the `MODELS` markers) and the GitHub wiki pages in `wiki/`. The
weekly workflow runs it after every benchmark, adds the result to the
`automation/generated-updates` pull request and pushes `wiki/` to the repository wiki. The wiki repo only exists after its first page was created once in the
GitHub UI (Wiki tab -> Create the first page); until then the step is skipped.

## How GitHub keeps it current

| Workflow | When | What |
|---|---|---|
| `daily-model-check.yml` | daily 02:00 UTC | Syncs the model registry and sends one 5-token request per listed model; publishes `models_status.yaml` through the automation pull request. Then probes the speed of every chat model (two streamed requests) and appends tokens/s and time to first token to `reports/speed_history.csv`, published the same way. No quality benchmarks |
| `hourly-availability.yml` | hourly (minute 7) | One 8-token request per listed chat alias; force-pushes `availability.json`, `badge.json` and `availability.svg` to the `status-data` branch (README badge and status image, no commits to `main`). Needs no dependency install, about 20 s of runner time per run |
| `weekly-benchmark.yml` | Sundays (quick), 1st of month (full), or manually | Benchmarks all (or only new / selected) models, judges, merges into the rolling `reports/results_latest.json`, rebuilds the dashboard + README leaderboard, opens or updates the automation pull request, deploys to Pages |

New models are merged per (model, prompt), so an "only new models" run adds them to the
leaderboard without discarding everyone else. Models that disappear from the API are dropped.

The daily and weekly workflows do not push to `main`. They commit to the
`automation/generated-updates` branch and keep one pull request open for it; the results reach
`main` when it is merged.

**One-time setup:** set the `BLABLADOR_API_KEY` repository secret and enable
*Settings → Pages → Source: GitHub Actions*. To let the workflows open their pull request, also
enable *Settings → Actions → General → Workflow permissions → Allow GitHub Actions to create and
approve pull requests*.
