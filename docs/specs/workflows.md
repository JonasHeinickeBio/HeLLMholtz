Status: as built on main (d1a07f7), taken from the code.

# Workflows and scripts

## Purpose

`.github/workflows/` runs the model status checks, the benchmarks and the package release. `scripts/` holds the programs those jobs call to probe models and build the dashboard and docs pages.

## Public interface

| Workflow | Triggers | Permissions | Timeout |
| --- | --- | --- | --- |
| `daily-model-check.yml` | `0 2 * * *`, manual | `contents: write` | 30 min |
| `weekly-benchmark.yml` | `0 0 * * 0` (quick), `0 0 1 * *` (full), manual, `workflow_call` | `contents`, `issues: write` | 340 min |
| `hourly-availability.yml` | `7 * * * *`, manual | `contents: write` | 10 min |
| `publish.yml` | release published, manual | `contents: read` by default | none set |

The weekly `deploy` job has its own `pages: write` and `id-token: write`.

| Input of `weekly-benchmark.yml` | Type | Manual default | `workflow_call` default |
| --- | --- | --- | --- |
| `mode` | `quick` or `full` | `quick` | `full` |
| `only_new` | boolean | false | true |
| `models` | string, comma-separated | empty | empty |

`publish.yml` has one input, `target` (`pypi` or `testpypi`, default `pypi`).

| Secret | Default | Used by |
| --- | --- | --- |
| `BLABLADOR_API_KEY` | secret, no default | daily, weekly, hourly |
| `BLABLADOR_API_BASE` | secret, no default; daily and weekly fall back to the public URL | daily, weekly, hourly |

Script arguments (from the `argparse` definitions):

| Script | Arguments (default) |
| --- | --- |
| `check_availability.py` | `--out` (`status-out`), `--previous` (none), `--workers` (4) |
| `select_models.py` | `--status` (`models_status.yaml`), `--new-since`, `--models`, `--include-descriptive` |
| `build_dashboard.py` | `results`, `--history`, `--store`, `--status`, `--out-dir` (`docs/benchmark`), `--reports-dir`, `--readme`, `--run-id`, `--date`, `--dashboard-url` |
| `build_docs.py` | `--data` (`docs/benchmark/data.json`), `--status`, `--docs-dir`, `--wiki-dir` |
| `run_llm_judge.py` | `results`, `--judges`, `--output` (`<stem>.judged.json`), `--workers` (4), `--limit`, `--verbose` |
| `generate_comprehensive_report.py` | results file (JSON or `.partial.jsonl`) |
| `generate_chart.py` | results file, output image |

`charts.py` is imported by the dashboard build (`render_scatter`, `render_heatmap`).

## Inputs and outputs

| Job | Reads | Writes |
| --- | --- | --- |
| daily | model API | `models_status.yaml`, `src/hellmholtz/providers/models/`, committed to the branch |
| weekly | registry, prompts | `results/`, `reports/`, `docs/`, `wiki/`, `README.md`, `models_status.yaml`, `src/hellmholtz/providers/models/`, GitHub wiki, Pages site |
| hourly | model API, previous `availability.json` | single force-pushed commit on `status-data` |
| publish | repository | `dist/`, PyPI or TestPyPI, tag and GitHub release |

`build_dashboard.py` writes `index.html`, `data.json`, `.nojekyll`, `history.json`, `leaderboard.md`, `leaderboard.svg`, `scatter.svg`, `heatmap.svg` and updates the README block.

```mermaid
flowchart TD
    S["models sync"] --> A["check all models"]
    A --> P["select_models.py"]
    P --> B["hellm bench"]
    B --> D["build_dashboard.py"]
    D --> E["build_docs.py"]
    E --> C["commit, wiki, Pages"]
```

```mermaid
flowchart LR
    Q["quality-gate"] --> T["test-suite (3.12, 3.13, 3.14)"]
    T --> B["build-package"]
    B --> P["publish-pypi / publish-testpypi"]
    B --> R["create-release"]
    B --> U["upload-release-artifacts"]
```

## Invariants and error behaviour

- Without `BLABLADOR_API_KEY` the daily, weekly and hourly jobs skip their work and succeed.
- Daily and weekly commits use `git pull --rebase --autostash` before pushing.
- Concurrency: `daily-model-check` and `benchmark` queue; `availability` cancels the running job.
- Weekly: a failed `models sync` continues with the checked-in registry; `monitor` failures stop the job.
- Weekly: with no selected model the benchmark step is skipped.
- Weekly: model-written test code runs in bubblewrap.
- Weekly: a failure opens a GitHub issue labelled `bug` and `automated`.
- Weekly: a missing wiki repository only raises a notice.
- Hourly: probes stop starting after the script's deadline so results are still published.
- Publish: tests, lint, types, `bandit` and `safety check` must pass before building; `doc8` cannot fail the job. PyPI upload uses trusted publishing.
- Publish: an existing tag is reused.

## Limits and measured figures

| Figure | Value | Source |
| --- | --- | --- |
| Weekly run settings | temperature 0.2, 1 replication, 4096 tokens, concurrency 6 | `weekly-benchmark.yml` |
| Coverage gate | 50 % | `publish.yml` |
| Hourly probe step timeout | 8 min | `hourly-availability.yml` |
| Committed dashboard data | 73 prompts, 2 judges, 1863 runs, 709 judged, 28 model rows | `docs/benchmark/data.json` |

Job durations: not measured (the "~20 s" comment in the hourly workflow has no committed record).

## Tests

| File | Checks |
| --- | --- |
| `tests/providers/test_check_availability.py` | the hourly probe script |
| `tests/benchmark/test_build_docs.py` | docs page generation |
| `tests/benchmark/test_charts.py` | SVG charts |
| `tests/providers/test_blablador_api.py` | includes `select_models.py` |

No tests were found for `build_dashboard.py`, `run_llm_judge.py`, `generate_chart.py`, `generate_comprehensive_report.py` or the workflow files. No workflow runs tests on pull requests or pushes.

## Known gaps

- `upload-release-artifacts` tests `needs.create-release.outputs.tag_name` but does not list `create-release` in `needs`, so it never runs on a manual publish (`publish.yml`).
- `create-release` does not wait for `publish-pypi` (`publish.yml`).
- The full weekly run builds `html-detailed` with a template that leaves placeholders unreplaced (see [reporting.md](reporting.md)).
- If no judge passes the availability check, no `*_evaluated.json` exists. The benchmark step still passes (no `pipefail`, so `NEWEST` is empty) and "Build dashboard" then fails at `cp` (`weekly-benchmark.yml:172`, `cli/benchmark.py:277-281`). Judges that pass the check and fail later still produce the file.
- The schedule comment says "full suite (58 prompts)"; the built-in suite has 73 (`weekly-benchmark.yml:7`).
- `workflow_call` is declared and nothing in the repository calls it.
- `run_llm_judge.py` and `generate_chart.py` are not used by any workflow.
- `publish.yml` installs without the `mcp`, `eval` and `proxy` extras.
- `publish.yml` pins actions by commit; the other workflows use version tags.
- `mkdocs-material` is installed unpinned (`weekly-benchmark.yml`).
