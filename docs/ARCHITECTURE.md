# HeLLMholtz architecture and finishing plan

Read from `main` at commit `d1a07f7` on 25 December 2026. Draft pull requests are described as they were on the same day.

Three words are used strictly in this document. "On main" means the code is in the commit above. "Proposed in PR #N" means it is in an open draft and not merged. "To build" means it does not exist anywhere yet.

The diagrams are Mermaid. They render on GitHub now, and on the documentation site once #71 is merged, which adds the Mermaid setting to `mkdocs.yml`.

## Contents

1. [Purpose and system context](#1-purpose-and-system-context)
2. [What is built on main and how](#2-what-is-built-on-main-and-how)
3. [Proposed, not merged](#3-proposed-not-merged)
4. [What is missing to finish](#4-what-is-missing-to-finish)
5. [The plan](#5-the-plan)
6. [Open decisions and risks](#6-open-decisions-and-risks)
7. [Specifications](#7-specifications)

## 1. Purpose and system context

HeLLMholtz is a Python package (`hellmholtz`) with a command line tool (`hellm`).
It gives one interface to models from Blablador, OpenAI, Anthropic, Google and a local Ollama server, on top of the `aisuite` library.
It benchmarks those models with its own prompts, automatic checks and judge models, and publishes a leaderboard and a dashboard.
It tracks which Blablador models are up, and removes personal data from text with a Blablador model.
It also connects other programs to the models, through an MCP server and a LiteLLM proxy.

```mermaid
flowchart LR
    U["Users and developers"]
    MC["MCP clients<br/>(Claude Desktop, Cherry Studio)"]
    CC["Claude Code and<br/>OpenAI-compatible tools"]
    GH["GitHub Actions<br/>(.github/workflows/)"]

    subgraph H["HeLLMholtz"]
        CLI["hellm CLI"]
        PY["Python API"]
        MCP["MCP server<br/>(hellm mcp)"]
        PX["LiteLLM proxy<br/>(hellm proxy)"]
    end

    BL["Blablador API"]
    S1["System-One host<br/>(typed decisions)"]
    EXT["OpenAI, Anthropic, Google"]
    OL["Local Ollama server"]
    HF["Hugging Face API<br/>(token limits)"]
    PAGES["GitHub Pages and wiki"]
    SD["status-data branch<br/>(badge, status image)"]
    PYPI["PyPI and GitHub releases"]

    U --> CLI
    U --> PY
    MC -->|"stdio or HTTP"| MCP
    CC --> PX
    CLI --> PY
    MCP --> PY
    PY --> BL
    PY --> S1
    PY --> EXT
    PY --> OL
    PY --> HF
    PX --> EXT
    PX --> OL
    PX -.->|"only with a hand-written setup"| BL
    CLI -->|"starts"| PX
    GH -->|"weekly benchmark, daily check"| CLI
    GH -->|"hourly probe"| BL
    GH --> PAGES
    GH --> SD
    GH --> PYPI
```

The proxy is a separate `litellm` process started by `src/hellmholtz/integrations/litellm.py`. Requests from Claude Code go through that process and do not use the Python client. The proxy reaches the providers that LiteLLM knows, and Blablador is not one of them. It needs a LiteLLM config file, or `OPENAI_API_BASE` together with an `openai:NAME` model. The documented command `hellm proxy blablador:alias-fast` does not set this up (B23).

## 2. What is built on main and how

### 2.1 Components

Paths starting with `src/` are shortened to the part after `src/hellmholtz/` in the diagram. The table below has the full paths. An arrow means "calls or imports". The judges and the speed probe use the retry helper and the result class of the runner.

```mermaid
flowchart TD
    subgraph ENTRY["Entry points"]
        CLI["CLI<br/>cli/"]
        MCP["MCP server<br/>mcp/server.py, mcp/tools.py"]
    end

    subgraph CORE["Core"]
        CFG["Settings<br/>core/config.py"]
        PR["Prompt models<br/>core/prompts.py"]
        EXP["Config exporters<br/>core/exporters.py"]
        MM["Model manager<br/>core/model_manager.py"]
    end

    CL["Client<br/>client.py"]

    subgraph PROV["Providers"]
        BP["Blablador provider<br/>providers/blablador_provider.py"]
        BR["Model registry<br/>providers/models/blablador_models.py"]
        OLL["Ollama discovery<br/>providers/ollama.py"]
        SO["System-One<br/>providers/systemone.py"]
        AI["aisuite client and providers<br/>(dependency)"]
    end

    subgraph BENCH["Benchmark"]
        RUN["Runner<br/>benchmark/runner.py"]
        PACE["Pacing<br/>benchmark/pacing.py"]
        CHK["Checks and sandbox<br/>benchmark/checks.py"]
        EV["Judges<br/>benchmark/evaluator.py"]
        SC["Scoring<br/>benchmark/scoring.py"]
        SP["Speed probe<br/>benchmark/speed.py"]
    end

    LM["lm-eval<br/>integrations/lm_eval.py"]
    LL["LiteLLM proxy<br/>integrations/litellm.py"]
    REP["Reports<br/>reporting/"]
    MON["Monitoring<br/>monitoring.py"]
    DIAG["Diagnostics<br/>diagnostics.py"]
    AN["Anonymizer<br/>anonymizer/"]
    SCR["Scripts<br/>scripts/ (repository root)"]
    WF["Workflows<br/>.github/workflows/"]

    CLI --> CL
    CLI --> RUN
    CLI --> LM
    CLI --> LL
    CLI --> REP
    CLI --> MON
    CLI --> DIAG
    CLI --> AN
    CLI --> EXP
    CLI --> MM
    CLI --> SO
    CLI --> OLL
    CLI --> EV
    CLI --> SP
    CLI --> MCP
    MCP --> CL
    MCP --> DIAG
    AN --> CL
    MON --> CL
    MON --> BR
    CL --> CFG
    CL -->|"registers"| BP
    CL --> OLL
    CL --> BR
    CL -->|"every chat call"| AI
    AI -->|"blablador: models"| BP
    CL --> SO
    BP --> BR
    RUN --> PACE
    RUN --> CHK
    RUN --> SC
    RUN --> PR
    RUN --> CL
    EV --> CL
    EV --> PACE
    EV --> RUN
    EV --> SC
    EV --> CHK
    SP --> CL
    SP --> PACE
    SP --> RUN
    REP --> RUN
    SCR --> SC
    SCR --> EV
    SCR --> BR
    WF --> CLI
    WF --> MON
    WF --> SCR
```

Status words: "works" means the unit tests pass and no defect that blocks normal use was found; "partial" means a part of it is missing or wrong; "broken" means its main job fails today. No model endpoint was called for this review, so "works" says nothing about live providers.

| Component | Paths | Status | Specification |
| --- | --- | --- | --- |
| Client | `src/hellmholtz/client.py` | works, with a fallback naming defect (B8) | [client](specs/client.md) |
| Blablador provider and registry | `src/hellmholtz/providers/blablador_provider.py`, `blablador.py`, `blablador_api.py`, `blablador_config.py`, `models/blablador_models.py` | works | [client](specs/client.md) |
| Ollama discovery | `src/hellmholtz/providers/ollama.py` | works, list and chat only | [client](specs/client.md) |
| System-One | `src/hellmholtz/providers/systemone.py`, `systemone_benchmark.py` | works | [client](specs/client.md) |
| Core | `src/hellmholtz/core/config.py`, `prompts.py`, `exporters.py`, `model_manager.py`, `logging_utils.py` | partial (B6, B11, B12) | [core](specs/core.md) |
| Benchmark | `src/hellmholtz/benchmark/` | works, defects B9 and B10 | [benchmark](specs/benchmark.md) |
| lm-eval | `src/hellmholtz/integrations/lm_eval.py` | broken for every provider except OpenAI (B5) | [lm-eval](specs/lm-eval.md) |
| LiteLLM proxy | `src/hellmholtz/integrations/litellm.py` | works for providers that LiteLLM knows, not for `blablador:` names (B23) | [lm-eval and proxy](specs/lm-eval.md) |
| Reports | `src/hellmholtz/reporting/`, `src/hellmholtz/evaluation_analysis.py` | works, except on empty results (B10) | [reporting](specs/reporting.md) |
| Dashboard and generated pages | `scripts/build_dashboard.py`, `scripts/charts.py`, `scripts/dashboard_template.html`, `scripts/build_docs.py` | works, but results do not reach `main` (B1) | [reporting](specs/reporting.md) |
| Monitoring and diagnostics | `src/hellmholtz/monitoring.py`, `src/hellmholtz/diagnostics.py`, `scripts/check_availability.py`, `scripts/select_models.py` | hourly probe works, daily check broken (B2) | [monitoring](specs/monitoring.md) |
| Anonymizer | `src/hellmholtz/anonymizer/` | works for text files, leaks original values for `.json` input (B21) | [anonymizer](specs/anonymizer.md) |
| CLI | `src/hellmholtz/cli/` | partial (B7, B12) | [cli](specs/cli.md) |
| MCP server | `src/hellmholtz/mcp/` | works, tested with mocks | [mcp-server](specs/mcp-server.md) |
| Workflows | `.github/workflows/` | weekly, daily and publish broken, hourly works | [workflows](specs/workflows.md) |
| Packaging | `pyproject.toml`, `poetry.lock`, `uv.lock`, `requirements.txt`, `MANIFEST.in` | partial (B3, B13) | [packaging](specs/packaging.md) |

### 2.2 A chat call

Model names have the form `provider:model`. `client.py` does not parse the name for a normal call; `aisuite` does. On the first call the client registers the Blablador provider with `aisuite` by adding a module to `sys.modules` and patching `ProviderFactory.get_supported_providers`.

```mermaid
sequenceDiagram
    participant U as User
    participant C as cli/chat.py
    participant K as client.py
    participant A as aisuite Client
    participant B as BlabladorProvider
    participant API as Blablador API
    participant O as Ollama or another provider

    U->>C: hellm chat --model blablador:alias-fast "text"
    alt no --fallback option
        C->>K: chat(model, messages, temperature 0.7 unless given)
        K->>A: chat.completions.create
        A->>B: chat_completions_create
        B->>B: resolve name or alias, refuse non-chat models
        opt model list older than 300 s
            B->>API: GET /models
            API-->>B: model list, registry is used if this fails
        end
        alt model is not in the list
            B-->>K: LLMError, not currently available
        else model is listed
            B->>API: POST /chat/completions
            API-->>B: response or error
            B-->>K: response, or LLMError
        end
        K-->>C: text, errors are logged and raised
        C-->>U: answer, or message and exit code 1
    else --fallback given one or more times
        C->>K: chat_with_fallback_detailed(model, fallbacks)
        K->>K: build the chain from option, variable or Ollama
        loop primary model, then each fallback, until one answers
            opt candidate is "ollama" and HELLM_OLLAMA_MODEL is not set
                K->>O: ask Ollama for its installed models
                O-->>K: first installed model is used
            end
            K->>K: chat(candidate)
            K->>A: chat.completions.create
            alt candidate starts with blablador
                A->>B: same steps as in the first branch
                B->>API: POST /chat/completions
                API-->>B: response or error
                B-->>K: response, or LLMError
            else any other provider
                A->>O: request to that provider
                O-->>K: response or error
            end
        end
        alt one candidate answered
            K-->>C: FallbackResult
            C-->>U: answer, and a note on stderr if a fallback answered
        else all failed
            K-->>C: FallbackError with every attempt
            C-->>U: message and exit code 1
        end
    end
```

`chat()` sets no timeout of its own. `chat_raw()`, which the benchmark uses, sets `HELLM_REQUEST_TIMEOUT` (120 seconds by default). Neither function retries; the OpenAI SDK inside the provider has its own small default for that.

The fallback list comes from the function argument, then `HELLM_FALLBACK_MODELS`, then the local Ollama server. `hellm chat` only takes the fallback path when `--fallback` is given, and that option then replaces the variable. The variable therefore has an effect only for Python callers of `chat_with_fallback()`.

### 2.3 A benchmark run

The weekly workflow runs `hellm bench` with `--temperatures 0.2 --replications 1 --max-tokens 4096 --concurrency 6 --evaluate-with default`.

```mermaid
sequenceDiagram
    participant W as cli/benchmark.py
    participant R as benchmark/runner.py
    participant P as benchmark/pacing.py
    participant M as Model
    participant S as benchmark/speed.py
    participant J as benchmark/evaluator.py
    participant F as results/

    W->>R: run_benchmarks(models, prompts, max_concurrent)
    Note over R: With --concurrency above 1, each model is split into up to 4 prompt groups for a thread pool
    loop every model, prompt, temperature, replication
        loop until answered or given up
            R->>P: wait_turn(model), before every attempt
            P-->>R: returns when 80 percent of the rate limit allows it
            R->>M: chat_raw, 120 s timeout
            alt answer
                M-->>R: text and token counts
                R->>R: run checks, model-written Python runs in a bubblewrap sandbox
            else 429 rate limited
                R->>P: cool_down blocks all workers of this model, rate is halved
                Note over R: Wait for Retry-After, or 61 s then 121 s, up to 5 retries
            else 503 model restarting
                Note over R: Wait 10, 30, then 90 s, up to 5 retries
            else other transient error
                Note over R: Wait 1, 2, 4 s, up to 3 retries
            else any other error, such as a rejected key
                Note over R: Give up at once
            end
        end
        R->>F: append record to the partial.jsonl file
        Note over R: 5 failed calls in a row skip the rest of this model
    end
    R->>F: benchmark_TIME1.json, no speed probe, no judge scores
    opt speed probe, on by default
        W->>S: probe_models(models, 2 runs)
        loop 2 requests per model
            S->>P: wait_turn(model)
            S->>M: streamed request
            M-->>S: time to first token, tokens per second
        end
        S-->>W: speed records
    end
    alt no --evaluate-with
        W->>F: benchmark_TIME2.json
    else --evaluate-with
        W->>M: test request to every judge, silent ones are dropped
        alt no judge left
            W->>F: benchmark_TIME2.json
        else at least one judge
            W->>J: evaluate_responses, 6 workers
            loop every answer that needs a judge
                par all judges at once
                    J->>P: wait_turn(judge)
                    J->>M: ask the judge, up to 3 tries for a readable verdict
                    M-->>J: verdict
                end
                Note over J: A judge never scores its own model, scores are averaged
            end
            J-->>W: results with judge and final scores
            W->>F: benchmark_TIME2_evaluated.json
        end
    end
```

The weekly workflow puts more steps around the same command:

```mermaid
flowchart LR
    SY["hellm models sync"] --> AV["check_all_models_automatically<br/>monitoring.py"]
    AV --> SE["scripts/select_models.py"]
    SE --> BE["hellm bench<br/>--evaluate-with default"]
    BE --> DA["scripts/build_dashboard.py<br/>merges into reports/results_latest.json"]
    DA --> DO["scripts/build_docs.py"]
    DO --> LE["comprehensive report, report, chart<br/>(full runs only)"]
    LE --> PU["commit and push<br/>(fails on main, B1)"]
    PU --> WI["GitHub wiki"]
    WI --> PA["docs build, GitHub Pages"]
```

Points that matter when changing this code:

- Pacing state is per process and only applies to `blablador:` models. Two processes with the same key do not know of each other. `HELLM_NO_PACING` turns it off, `BLABLADOR_RATE_TIER` selects the limits.
- `--resume FILE` reads a `.partial.jsonl` file, reuses the successful answers and retries the failed ones. It does not restore judge verdicts, because those are only written at the very end (B9).
- An empty or cut-off answer counts as a failed run for the score. It does not count towards the five failures that skip a model.
- Skipped prompts leave no record, so a model that was skipped halfway has fewer prompts in the leaderboard, not zeros.
- The push step at the end of the weekly run is the one that fails on `main` (B1).

### 2.4 Configuration and secrets

`src/hellmholtz/core/config.py` loads configuration when it is imported. `get_settings()` then reads the environment on each call. The effective order, highest first:

1. A project `.env` file, for every value in it that is not empty.
2. Variables from the shell.
3. The user file `~/.config/hellmholtz/.env`.
4. Defaults in the code.

The project `.env` is searched upwards from the directory of the installed package, because `load_dotenv()` is called without a path. It is found when the package is installed in editable mode, or from a virtual environment inside the project. With `pipx` or a virtual environment elsewhere, the `.env` in the working directory is not read. This was checked with a small test package on 25 December (B6).

| Group | Variables |
| --- | --- |
| Provider keys (secret) | `BLABLADOR_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `SYSTEMONE_API_KEY`, `LITELLM_MASTER_KEY` |
| Endpoints | `BLABLADOR_API_BASE`, `SYSTEMONE_ENDPOINT`, `OLLAMA_API_URL` |
| Models | `AISUITE_DEFAULT_MODELS`, `HELLM_OLLAMA_MODEL`, `HELLM_FALLBACK_MODELS`, `HELLM_MCP_MODEL` |
| Limits | `HELLM_REQUEST_TIMEOUT` (120 s), `HELMHOLTZ_TIMEOUT_SECONDS` (30 s), `BLABLADOR_RATE_TIER` (`external`), `HELLM_NO_PACING` |
| MCP server | `HELLM_MCP_TRANSPORT`, `HELLM_MCP_HOST`, `HELLM_MCP_PORT` (read by `python -m hellmholtz.mcp`) |

In GitHub Actions the repository secrets `BLABLADOR_API_KEY` and `BLABLADOR_API_BASE` are written to a `.env` file in the checkout, except in the hourly probe, which reads them from its environment.

### 2.5 Packaging and release

- Version 0.6.7 is set by hand in `pyproject.toml`. The build backend is `poetry-core`. Python 3.12 to 3.14.
- Only `src/hellmholtz` goes into the wheel. `src/config_converter` does not; only `tests/benchmark/test_config_converter.py` uses it.
- `hellm` and `hellm-setup` both start `hellmholtz.cli:main`.
- Optional extras: `eval` (lm-eval), `proxy` (LiteLLM), `mcp`, `reporting` (matplotlib, numpy, scipy, seaborn).
- `.github/workflows/publish.yml` runs on a published release or by hand. The order is quality gate, tests on three Python versions, build, then PyPI or TestPyPI. A manual PyPI run also creates the tag and the GitHub release.

### 2.6 Tests and CI

There are 59 test files under `tests/`. On 25 December, in a fresh Python 3.12 environment with the `mcp` and `reporting` packages, `main` gave 1599 passed, 2 skipped, 1 expected failure, in about 40 seconds. `ruff check .` was clean. `mypy` reported one error (B3).

`tests/conftest.py` turns pacing off and blocks `urllib` and `requests`. Calls through `httpx` and the OpenAI SDK are not blocked there; those tests use mocks. The two skipped tests call the real anonymizer model when `BLABLADOR_API_KEY` is set.

No workflow on `main` runs for a pull request or a push. Checks run only inside `publish.yml`.

### 2.7 Partial or broken on main

| Id | Defect | Where | Fixed by |
| --- | --- | --- | --- |
| B1 | The weekly benchmark fails. The run of 20 December finished, but the push was refused because the default branch only accepts pull requests. The runs from 8 November to 13 December show rejected keys (HTTP 401) for every request and stopped at the dashboard step. The runs from 27 September to 1 November stopped on a missing `yaml` module, which is fixed; the first 401 in their logs is on 18 October. Older logs are no longer available | `.github/workflows/weekly-benchmark.yml` | PR #58 |
| B2 | Every run of the daily model check since 15 December has failed at the same push. Before that date it ran green, apart from 8 December | `.github/workflows/daily-model-check.yml` | PR #58 |
| B3 | A release cannot pass its quality gate: `mypy src/` reports `no-any-return` | `src/hellmholtz/core/exporters.py:75`, `.github/workflows/publish.yml` | PR #59 |
| B4 | On a manual release the upload job reads the output of `create-release` without depending on it, so it is skipped. The `doc8` step calls a tool that is not installed and hides the failure with `\|\| true` | `.github/workflows/publish.yml` | PR #68 for the upload, T08 for `doc8` |
| B5 | `hellm lm-eval` sends every provider to the OpenAI endpoint, with only the model name changed | `src/hellmholtz/integrations/lm_eval.py` | PR #62 for Blablador, T12 for the others |
| B6 | The project `.env` is searched from the package directory. It also overrides the shell, while the comment in the code says the opposite | `src/hellmholtz/core/config.py` | T20 |
| B7 | `hellm chat --max-tokens` is ignored unless `--fallback` is given. No draft fixes the plain path | `src/hellmholtz/cli/chat.py:55` | T22 |
| B8 | A bare Ollama name that is also an `aisuite` provider, such as `mistral`, is not turned into `ollama:mistral`, so that fallback entry fails. Two tests would show this, but they import a stub (B14) | `src/hellmholtz/client.py` (`_qualify_fallback`) | T31 |
| B9 | Judge verdicts are saved only at the end, so an interrupted judging phase is lost. Every `hellm bench` run also leaves two result files with different timestamps: the runner writes the first, without speed probe and judge scores, and the CLI writes the second | `src/hellmholtz/cli/benchmark.py` (`_bench_impl`), `src/hellmholtz/benchmark/runner.py` | T17 |
| B10 | Small benchmark defects: `run_benchmarks(repeat=...)` is accepted and ignored; `bench` without `--models` says it uses all models but takes the defaults plus three; `generate_insights([])` crashes; a workflow comment says 58 prompts, there are 73 | `src/hellmholtz/benchmark/runner.py`, `src/hellmholtz/cli/common.py`, `src/hellmholtz/reporting/stats.py`, `.github/workflows/weekly-benchmark.yml` | T18 |
| B11 | The model cache of `hellm manager` never expires, and a failed request prints a message and returns an old or empty list | `src/hellmholtz/core/model_manager.py` | T22 |
| B12 | `hellm setup setup --show` prints the API key in full, and the file is written with the default permissions of the user | `src/hellmholtz/cli/setup.py` | T21 |
| B13 | Two lock files are kept by hand. `uv.lock` still says version 0.6.5 | `poetry.lock`, `uv.lock` | PR #66 for the version, T30 for the cause |
| B14 | `aisuite/` in the repository root is a small stand-in for the real library. It is imported whenever the root is on the Python path, which is the case in the whole test suite. The tests never load the real library | `aisuite/__init__.py`, `aisuite/provider.py` | T31 |
| B15 | README and guides name commands and options that do not exist, such as `hellm monitor --check-config`, `hellm chat --interactive` and `hellm models --details`, and call `report`, `lm-eval` and `bench-throughput` with option forms they do not have | `README.md`, `docs/` | PR #67 |
| B16 | README and `docs/configuration.md` show `AISUITE_DEFAULT_MODELS` as JSON, the code expects a comma-separated list. README links to three report files that do not exist and to `sphinx` and `doc8` commands that are not set up. An old PDF of the guide is in `docs/` | `README.md`, `docs/configuration.md`, `docs/COMPREHENSIVE_GUIDE_improved.pdf` | T08 |
| B17 | No checks on pull requests or pushes | `.github/workflows/` | PR #59 |
| B18 | Code without a caller in the package, scripts or workflows | `src/hellmholtz/export.py`, `src/config_converter/`, `scripts/generate_chart.py`, `get_prompts_by_category_or_default` in `src/hellmholtz/cli/common.py` | T30 |
| B19 | `mkdocs build --strict` stops on one link to the generated dashboard page | `docs/index.md` | T39 |
| B20 | The MCP server has no authentication on the HTTP transport. It binds to `127.0.0.1` by default, but the documentation offers it for remote clients | `src/hellmholtz/mcp/server.py`, `docs/connect-your-client.md` | T37 documents it, see D10 |
| B21 | `anonymize_file()` and `anonymize_files()` write a second file with the detected names and the original values. Its path is the output path with the suffix `.json`. For a `.json` input that is the output file itself, so the anonymized text is replaced by the original values. Two inputs that differ only in the suffix (`n.md`, `n.txt`) share one such file, and the later one wins | `src/hellmholtz/anonymizer/convenience.py:81` and `:124` | T42 |
| B22 | `hellm doctor` tells users to run `hellm setup`, but the command is `hellm setup setup`. `docs/publishing.md` describes jobs `test`, `build`, `publish-to-pypi`, which are named differently in the workflow, and its version examples are from 0.2 and 0.3. #67 corrects the Python versions there, not these two | `src/hellmholtz/cli/doctor.py`, `src/hellmholtz/diagnostics.py`, `docs/publishing.md` | T08 |
| B23 | `hellm proxy blablador:NAME` cannot reach Blablador. The name goes to LiteLLM as `blablador/NAME` or unchanged, LiteLLM has no provider of that name, and neither address nor key is passed on. Two guides show this command, one of them with two models separated by a comma, which is not split either | `src/hellmholtz/integrations/litellm.py`, `docs/connect-your-client.md`, `examples/one-api/README.md` | T44 |

B21 was reproduced on 25 December with a fake model in place of the real one. B23 was found by reading the code and searching the LiteLLM package; no proxy was started.

Two behaviours are easy to misread and are not counted as defects. `check_model_availability()` returns `False` for a Blablador model that is not a chat model, such as an embedding model, without sending a request, because the provider refuses it first. And `available: true` in `models_status.yaml` means the API lists the model. If the test request failed, only `latency` is empty.

## 3. Proposed, not merged

Nothing in this section is on `main`. All 14 pull requests are drafts from 24 and 25 December 2026.

| PR | What it changes | Component | Issue |
| --- | --- | --- | --- |
| #58 | Scheduled workflows publish through one pull request from `automation/generated-updates`; the API key is checked first; failures reuse one issue | workflows, `scripts/ci_publish_pr.sh` | #47 to #53, #55 |
| #59 | `quality.yml` with six jobs on pull requests and pushes; fixes the `mypy` error | CI | #22 |
| #60 | Exact-match response cache in SQLite, off by default; `hellm cache` | client, `core/cache.py` | #11 |
| #61 | `chat_structured()` and `hellm chat --json-schema` | client, `core/structured.py` | #6 |
| #62 | PubMedQA and SciQ tasks for chat models; `lm-eval` reaches Blablador; `--output` | lm-eval, `integrations/lm_eval_tasks/` | #3 |
| #63 | Versioned prompt registry; `hellm prompts`; `bench --prompt-ref` | core, `core/prompt_registry.py` | #2 |
| #64 | API reference and two tutorials | docs | #10 |
| #65 | `hellm chat-interactive` with stored sessions and slash commands | CLI, `cli/interactive.py` | #9 |
| #66 | Locked packages with known advisories updated; replaces #45 | packaging | #22 |
| #67 | Commands in README and docs corrected | docs, CLI hints | #10 |
| #68 | Release files are attached on manual releases | `publish.yml` | #22 |
| #69 | `hellm ollama pull`, `rm`, `show`; `bench --local` | Ollama, CLI | #5 |
| #70 | One usage record per request in a JSONL file; `hellm usage summary` | client, `core/usage.py` | #8 |
| #71 | Overview page of this change set, Mermaid on the docs site | docs | #10, #22, #47 |

Merge order: #58, #59, #66, #68, #67, #60, #61, #62, #63, #64, #65, #69, #70, #71.

The first 13 were merged locally in this order on 25 December. The combined tree passed `ruff`, `mypy`, `vulture`, `actionlint`, `pip-audit` and 1826 tests. The conflicts, how to resolve them, and the follow-ups are on the page `docs/progress/change-set-2026-12-25.md`. That page is part of #71 and exists on `main` only after #71 is merged; until then [read it on the branch](https://github.com/JonasHeinickeBio/HeLLMholtz/blob/docs/change-set-overview/docs/progress/change-set-2026-12-25.md).

Dashed boxes are proposed. Their labels end with the pull request number.

```mermaid
flowchart TD
    CLI["CLI<br/>cli/"]
    CLP["prompts, cache, usage commands<br/>(PR #63, PR #60, PR #70)"]
    INT["Interactive chat<br/>cli/interactive.py (PR #65)"]
    MCP["MCP server<br/>mcp/"]
    CL["Client<br/>client.py"]
    CA["Response cache<br/>core/cache.py (PR #60)"]
    ST["Structured output<br/>core/structured.py (PR #61)"]
    US["Usage records<br/>core/usage.py (PR #70)"]
    REG["Prompt registry<br/>core/prompt_registry.py (PR #63)"]
    PROV["Providers<br/>providers/"]
    OM["Ollama pull, rm, show<br/>providers/ollama.py (PR #69)"]
    BEN["Benchmark<br/>benchmark/"]
    LM["lm-eval<br/>integrations/lm_eval.py"]
    SCI["Science tasks<br/>integrations/lm_eval_tasks/ (PR #62)"]
    REP["Reports and dashboard<br/>reporting/, scripts/build_dashboard.py"]
    MON["Monitoring<br/>monitoring.py"]
    AN["Anonymizer<br/>anonymizer/"]
    WF["Scheduled workflows<br/>.github/workflows/"]
    PUB["Publish by pull request<br/>scripts/ci_publish_pr.sh (PR #58)"]
    QUA["Quality checks<br/>.github/workflows/quality.yml (PR #59)"]
    DOC["Docs site<br/>mkdocs.yml, docs/"]
    API["API reference, tutorials<br/>docs/api/, docs/tutorials/ (PR #64)"]

    CLI --> CL
    CLI --> BEN
    CLI --> LM
    CLI --> REP
    CLI --> MON
    CLI --> AN
    CLI --> MCP
    MCP --> CL
    AN --> CL
    BEN --> CL
    CL --> PROV
    BEN --> REP
    WF --> BEN
    WF --> MON
    WF --> DOC

    CLI -.-> CLP
    CLP -.-> REG
    CLP -.-> CA
    CLP -.-> US
    CLI -.-> INT
    INT -.-> CL
    CLI -.-> ST
    ST -.-> CL
    CL -.-> CA
    CL -.-> US
    REG -.-> BEN
    PROV -.-> OM
    LM -.-> SCI
    WF -.-> PUB
    QUA -.-> SRC
    DOC -.-> API

    SRC["Source tree and tests<br/>src/, tests/"]

    classDef proposed stroke-dasharray: 6 4,stroke-width:2px
    class CLP,INT,CA,ST,US,REG,OM,SCI,PUB,QUA,API proposed
```

Five older pull requests are also open. #16 (agents), #18 (CI), #21 (RAG and AnythingLLM) and #24 (daily check) are drafts that conflict with `main`. #45 is the Dependabot update of `aiohttp` that #66 replaces.

## 4. What is missing to finish

Finished means that the four open milestones meet their definition of done. The requirement texts in quotation marks are from the issues. "Needed" names the task in [section 5](#5-the-plan) and the decision in [section 6](#6-open-decisions-and-risks).

### 4.1 M1 Benchmarking, CI and observability (due 14 January 2027)

Done when: the weekly benchmark is green for two or more consecutive runs; tracing is visible for benchmark runs; at least one custom dataset is in the report.

**#47 to #53 and #55, Weekly Benchmark Failed**

| Requirement | State | Needed |
| --- | --- | --- |
| Results reach `main` although the branch only accepts pull requests | draft PR #58 | T01. Repository setting: allow Actions to create pull requests (off on 25 December) |
| The API key is valid | accepted on 20 December; the logs show it rejected from 18 October to 13 December | A working `BLABLADOR_API_KEY` secret from the owner |
| "Next scheduled weekly benchmark run passes on main", twice for the milestone | missing | T16 |
| "Duplicate reports closed with a link to the fixing commit/PR" | missing | T16 |

**#3 Expand benchmarking with custom scientific datasets**

| Requirement | State | Needed |
| --- | --- | --- |
| "Identify relevant scientific benchmarks (e.g., PubMedQA, SciQ)" | draft PR #62 | T04 |
| "Create custom task definitions for `lm-eval`" | draft PR #62 | T04 |
| "Implement data loading for custom datasets" | draft PR #62 | T04 |
| "Add reporting for domain-specific metrics" | draft PR #62 writes one file per run; nothing in the dashboard | T13 |
| "≥1 custom scientific dataset runs end-to-end through the existing pipeline" | missing, only a dummy model was used | T12, T14, live model run |
| "Domain-specific scores appear in reports" | missing | T13, T14 |
| Physics, named in the objective | missing | T15, D7 |

**#8 Integrate LLM observability**

| Requirement | State | Needed |
| --- | --- | --- |
| "Select an observability backend (WandB Weave, Arize Phoenix, or LangSmith)" | missing | D1 |
| "Instrument the `Client` and `Provider` classes" | draft PR #70 records `chat()` and `chat_raw()` in a local file; the speed probe is not covered and records do not name the run | T06, T07, T09 |
| "Add configuration to enable/disable tracing" | draft PR #70 for the local file; missing for a backend | T10 |
| "Visualize benchmark runs in the dashboard" | on main for scores and speed; tokens and cost missing | T11 |
| "Token usage, latency and cost visible per run in the chosen backend" | missing | T10, D2 for cost |
| "Tracing off by default with one-config enablement" | missing | T10 |

**#22 Add more code quality checks**

| Requirement | State | Needed |
| --- | --- | --- |
| "Dependency scanning", "Configuration validation", "Dead code detection" | draft PR #59, clean together with #66 | T02 |
| "Import order checking" | on main as a `ruff` rule, run only at release; on pull requests with PR #59 | T02 |
| "≥3 new quality checks running in CI", "Failures produce actionable annotations" | draft PR #59 | T02 |
| "Documentation completeness", "API stability checks", "Performance benchmarks" | missing | T19, D11 |
| "Parallel test execution groups", "Staged quality gates" | PR #59 runs six jobs in parallel; `publish.yml` is staged | none, unless D11 says otherwise |
| "Incremental analysis", "Custom rule sets per directory", "Coverage thresholds per module" | missing, apart from a few per-file `ruff` exceptions | T19, D11 |

Merging #59 closes #22 automatically. The rows that are still missing are in #81.

### 4.2 M2 Core client capabilities (due 30 January 2027)

Done when: each checklist item of #2, #4, #5, #6 and #11 is shipped or explicitly descoped, and the fallback survives a provider outage.

**#2 Prompt management:** all four checklist items and both acceptance criteria are in draft PR #63 (T04). Nothing else is missing.

**#4 Model routing and fallback**

| Requirement | State | Needed |
| --- | --- | --- |
| "Define fallback logic (e.g., Blablador -> OpenAI -> Local)" | on main: `chat_with_fallback()`, local Ollama by default, any chain through `HELLM_FALLBACK_MODELS` | T31 for the naming defect B8 |
| "Provider outage transparently falls back per config" | on main for Python callers; the CLI needs `--fallback`; the MCP tools never fall back | T24, D4 |
| "Handle rate limits and errors gracefully" | on main in the benchmark only | T23 |
| "Implement a router class in `ClientManager`" | missing | T25, D3 |
| "Add configuration for routing preferences (cost vs. performance)" | missing | T25, D3 and D2 |
| "Routing decisions logged/observable" | on main as log warnings for fallbacks | T25 adds the reason for the choice |

The issue text still says "Not started". The fallback chain was added later.

**#5 Local models**

| Requirement | State | Needed |
| --- | --- | --- |
| "Add direct client support for Ollama API" | on main | none |
| "Implement model pulling/management via CLI" | draft PR #69 | T06 |
| "Optimize default configurations for local inference" | missing | T27, D5 |
| "Add specific benchmarks for local models" | draft PR #69 (`bench --local`) | T06 |
| vLLM, from the title | missing | T27, D5 |
| "Each checklist item shipped or explicitly descoped" | open until T27 is done or D5 descopes it | T27, D5 |
| "At least one local-model benchmark runs in the standard report flow" | missing, no real Ollama server was used | T28 |

**#6 Structured output**

| Requirement | State | Needed |
| --- | --- | --- |
| "Integrate `instructor` or similar library" | draft PR #61, own implementation on `response_format` | T03 |
| "Add Pydantic model validation for responses" | draft PR #61 | T03 |
| "Support JSON mode in CLI (e.g., `--json-schema`)" | draft PR #61 | T03 |
| "Test with various providers (Blablador, OpenAI, Local)" | missing | T26, keys and a live run |
| "Schema-validated output across ≥2 providers" | missing, mocks only | T26 |
| "CLI flag documented with examples" | draft PR #61 | T03 |

**#11 Response caching**

| Requirement | State | Needed |
| --- | --- | --- |
| "Choose a caching backend (Redis, SQLite, or DiskCache)" | draft PR #60, SQLite | T03 |
| "Add configuration for cache TTL and eviction policies" | draft PR #60 | T03 |
| "Integrate with `ClientManager` to check cache before calling providers" | draft PR #60, in `chat()` | T03 |
| "Implement semantic caching (cache similar queries)" | missing | D6: descope, or T29 |
| "Identical repeat queries served from cache (measurable latency drop)" | draft PR #60 | T03 |
| "Cache configurable (on/off, TTL) and bypassable per call" | draft PR #60, except that `chat-interactive` and `prompts run` have no switch for it | T03, T41 |

### 4.3 M3 RAG, agents and advanced capabilities (due 14 February 2027)

Done when: `hellm rag chat` answers from local documents, and a tool-calling loop runs behind an agent command.

**#1 Basic RAG pipeline**

Draft PR #21 from March has a loader, a Chroma store, a pipeline and a `hellm rag` command, and next to them an AnythingLLM container setup. It conflicts with `main`, its answers do not show sources, and its embedding model brings in `sentence-transformers` and `torch`. The specification reuses its module layout and command names and leaves the rest.

| Requirement | State | Needed |
| --- | --- | --- |
| "Import framework (LangChain and LlamaIndex) as optional group in poetry" | missing (LangChain in old PR #21) | T35, D8 |
| "Implement document ingestion (PDF, Markdown, TXT)" | missing (in old PR #21) | T35 |
| "Set up a vector store (ChromaDB or FAISS)" | missing (Chroma in old PR #21) | T35 |
| "Create a retrieval-augmented chat interface" | missing | T36 |
| "`hellm rag chat` answers from local documents with visible sources" | missing | T36, live model run |
| "RAG deps stay optional (base install unaffected)" | missing | T35 |

**#7 Agents and tool use**

Draft PR #16 from January has a tool class, three tools and a loop that reads actions out of plain text with a regular expression. It was written before the CLI was split into modules. Meanwhile `aisuite` 0.2.0, already the locked version, ships a tool-calling loop, tool policies and file tools. The issue asks to "reuse existing modules that can be imported", so the specification builds on those and takes only the calculator from #16.

| Requirement | State | Needed |
| --- | --- | --- |
| "Framework decision documented (from #26 PoC)" | missing | T32, D9 |
| "Define a standard Tool interface" | missing (in old PR #16) | T33 |
| "Implement basic tools (Search, Calculator, File I/O)" | missing (in old PR #16) | T33, D9 for search |
| "Create a ReAct or function-calling loop" | missing (in old PR #16) | T33 |
| "Add an `agent` command to the CLI" | missing (in old PR #16) | T34 |
| "Python REPL", from the objective | missing | D9 |
| "`hellm agent` completes a multi-step tool task end-to-end" | missing | T34, live model run |

### 4.4 M4 Docs and developer experience (due 27 February 2027)

Done when: the docs navigation covers API reference and tutorials; the CLI has history and slash commands; the connect-your-client guide matches the shipped tooling.

**#9 Interactive mode:** history, multi-line input, highlighting and slash commands are in draft PR #65 (T05). The same PR covers both acceptance criteria, "Chat history persists across sessions" and "Slash commands work in interactive mode". It was tested with scripted input only, so one session in a real terminal is still needed (T43).

**#10 Documentation site**

| Requirement | State | Needed |
| --- | --- | --- |
| "Set up `mkdocs-material`", "Write 'Getting Started' guide" | on main | none |
| "Document API reference (auto-generated)" | draft PR #64, without the modules added by the other drafts | T05, T39 |
| "Add tutorials for common workflows (Benchmarking, RAG)" | benchmarking in draft PR #64; RAG missing | T05, T40 |
| "API reference auto-generated and in nav" | draft PR #64 | T05, T39 for the new modules |
| "≥1 tutorial per major workflow" | benchmarking in draft PR #64; RAG and agent missing | T05, T40 |
| "Publish to GitHub Pages" | on main inside the weekly workflow, after the step that fails | T01 |

**#26 Agent tooling research**

| Requirement | State | Needed |
| --- | --- | --- |
| "Shortlist delivered" | done, in the issue text | none |
| "Add a `docs/agent-framework-evaluation.md` matrix template" | missing | T32 |
| "Implement 2 reference workflows [...] in 2 candidate frameworks" | missing | T32, live model run |
| "Run existing benchmark prompts through each prototype", "Compare developer effort, runtime reliability, and debugging UX" | missing | T32 |
| "Recommend one framework for v1 integration" | missing | T32, then D9 |
| "Follow-up PoC tasks owned by a concrete issue" | open; the issue suggests a new one | T32 stays with #26, unless the owner prefers a new issue |

This issue is in M4, but #7 in M3 waits for its result. T32 is therefore planned before the M3 work.

**#40 Connect desktop apps, Claude Code and team gateways**

| Requirement | State | Needed |
| --- | --- | --- |
| "Bundled MCP", "Diagnostics", "Team sharing" | on main: `hellm mcp`, `hellm doctor`, `examples/one-api/` | none |
| "copy-paste snippets for each app": Cherry Studio, Chatbox, Msty, LibreChat, Open WebUI, Jan, LM Studio | on main for Jan, and Cherry Studio over MCP; the others missing | T37, D10 |
| Claude Code through the proxy | command and settings on main, but the proxy does not reach Blablador (B23) | T44 |
| "add `--anthropic`/gateway mode, an `apiKeyHelper` example, and ready-made config" | `apiKeyHelper` on main (`hellm proxy --print-claude-settings`); no gateway mode | D10 |
| "Every client in the issue has a verified, documented connection path" | missing | T38, desktop apps |
| "MCP bridge instructions tested against a real desktop client" | missing | T38, desktop app |

## 5. The plan

One task is one pull request. The exceptions are T01 to T06, which cover drafts that already exist, and T16, which is a check without code. Sizes of T01 to T06 are those of the drafts together, lock files included.

Size: S is up to about 150 changed lines, M up to about 500, L more. The dates in the chart are slots up to the milestone dates. They are not effort estimates.

```mermaid
gantt
    title Slots from 25 December 2026 to the milestone dates
    dateFormat YYYY-MM-DD
    axisFormat %d %b

    section Merge drafts
    T01 publish fix                  :crit, t01, 2026-12-26, 1d
    T02 CI and dependencies          :crit, t02, 2026-12-27, 2d
    T03 docs, cache, structured      :crit, t03, 2026-12-29, 2d
    T04 lm-eval tasks, prompts       :crit, t04, 2026-12-31, 1d
    T05 API docs, interactive chat   :crit, t05, 2027-01-01, 1d
    T06 Ollama, usage log, overview  :crit, t06, 2027-01-02, 2d

    section M1 required
    T16 two green weekly runs        :crit, t16, 2027-01-03, 8d
    T09 run names in usage records   :crit, t09, 2027-01-04, 3d
    T10 trace exporter               :crit, t10, 2027-01-07, 4d
    T12 lm-eval through the client   :crit, t12, 2027-01-04, 2d
    T13 science scores in dashboard  :crit, t13, 2027-01-06, 3d
    T14 science tasks in workflow    :crit, t14, 2027-01-09, 3d
    M1 due                           :milestone, m1, 2027-01-14, 0d

    section M1 remaining
    T42 anonymizer data leak         :t42, 2026-12-28, 1d
    T07 cache hits in usage log      :t07, 2027-01-04, 1d
    T08 T17 T18 repairs              :t17, 2027-01-10, 4d
    T11 usage in dashboard           :t11, 2027-01-11, 3d
    T15 T19 after decisions          :t19, 2027-01-11, 3d

    section M2
    T20 to T22 configuration, fixes  :t20, 2027-01-15, 4d
    T31 real aisuite in tests        :t31, 2027-01-15, 2d
    T23 T24 errors and fallback      :t23, 2027-01-19, 5d
    T27 vLLM and local defaults      :t27, 2027-01-22, 4d
    T25 routing preference           :t25, 2027-01-24, 4d
    T26 T28 live checks              :t28, 2027-01-26, 4d
    T30 clean-up                     :t30, 2027-01-28, 2d
    M2 due                           :milestone, m2, 2027-01-30, 0d

    section M3
    T32 framework comparison         :crit, t32, 2027-01-25, 8d
    T33 agent loop and tools         :crit, t33, 2027-02-02, 6d
    T34 agent command                :crit, t34, 2027-02-08, 5d
    T35 RAG index                    :t35, 2027-02-01, 7d
    T36 RAG command                  :t36, 2027-02-08, 5d
    M3 due                           :milestone, m3, 2027-02-14, 0d

    section M4
    T44 proxy to Blablador           :t44, 2027-02-15, 2d
    T39 API pages, strict build      :t39, 2027-02-15, 2d
    T41 T43 interactive chat         :t41, 2027-02-15, 3d
    T37 client pages                 :t37, 2027-02-17, 4d
    T40 tutorials                    :t40, 2027-02-17, 4d
    T38 client checks                :t38, 2027-02-21, 4d
    M4 due                           :milestone, m4, 2027-02-27, 0d
```

T29 (semantic cache) has no slot, because it is only built if D6 asks for it.

The dependencies that decide the order:

```mermaid
flowchart LR
    T01["T01 publish fix"] --> T02["T02 CI, dependencies"]
    T02 --> T03["T03 docs, cache, structured"]
    T03 --> T04["T04 lm-eval, prompts"]
    T04 --> T05["T05 API docs, chat"]
    T05 --> T06["T06 Ollama, usage log"]
    T01 --> T16["T16 two green runs"]

    T06 --> T09["T09 run names"]
    T09 --> T10["T10 trace exporter"]
    D1{{"D1 backend"}} --> T10
    T09 --> T11["T11 dashboard usage"]
    T10 --> T11
    D2{{"D2 cost"}} --> T11
    T09 --> T17["T17 one result file"]

    T04 --> T12["T12 lm-eval client"]
    T04 --> T13["T13 science in dashboard"]
    T12 --> T14["T14 science in workflow"]
    T13 --> T14
    T01 --> T14
    D7{{"D7 datasets"}} --> T14

    T06 --> T22["T22 request defaults"]
    T22 --> T23["T23 rate limits"]
    T23 --> T24["T24 configured fallback"]
    D4{{"D4 fallback rule"}} --> T24
    T24 --> T25["T25 routing"]
    D2 --> T25
    D3{{"D3 preference"}} --> T25
    T06 --> T27["T27 vLLM, local defaults"]
    D5{{"D5 local models"}} --> T27
    T27 --> T28["T28 local benchmark"]

    T06 --> T31["T31 real aisuite"]
    T31 --> T32["T32 comparison"]
    T32 --> D9{{"D9 framework"}}
    D9 --> T33["T33 agent loop"]
    T31 --> T33
    T32 --> T33
    T33 --> T34["T34 hellm agent"]
    T06 --> T35["T35 RAG index"]
    D8{{"D8 RAG parts"}} --> T35
    T35 --> T36["T36 hellm rag"]
    T06 --> T39["T39 API pages"]
    T34 --> T40["T40 tutorials"]
    T36 --> T40
    T39 --> T40
    T03 --> T37["T37 client pages"]
    T03 --> T44["T44 proxy to Blablador"]
    T44 --> T37
    D10{{"D10 clients"}} --> T37
    T37 --> T38["T38 client checks"]
```

Not in the chart: tasks that no other task in it waits for (T07, T08, T15, T18 to T21, T26, T29, T30, T41 to T43). Their dependencies are in the table.

M1 has the least room. Its definition of done needs #62 and #70, which are eighth and thirteenth in the merge order. Either all drafts land in the first days of January, or those two are moved forward. Moving them moves the known conflicts to other pull requests; the way to resolve them stays the same.

### 5.1 Task table

Every task with code also has to pass `poetry run ruff check .`, `poetry run mypy` and `poetry run pytest`. This is not repeated below. Test names are the names the task should create, unless the text says that the test exists.

"Issue" is the issue that the task completes. #72 to #97 were created for this plan. The merge tasks T01 and T03 to T06 get no issue; the column has the numbers of their draft pull requests. T29 has no issue until D6 is decided. T42 is a defect that fits no milestone; it is listed under M1 so that it is not forgotten.

| Id | Task | Component and files | Done when | Size | Depends on | Milestone | Issue | Needs owner | Specification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T01 | Review and merge #58 | workflows, `scripts/ci_publish_pr.sh` | #58 is merged; a manual run of `daily-model-check.yml` ends green and, if files changed, opens or updates the pull request from `automation/generated-updates`; #24 is closed or its remaining parts are in a new issue | M | - | M1 | PR #58 | repository setting, API key | no spec, see done-criteria |
| T02 | Review and merge #59, #66, #68 | `.github/workflows/quality.yml`, `publish.yml`, lock files | all six jobs of `quality.yml` are green on `main`; #45 and #18 are closed | L | T01 | M1 | #22 | decision (merge) | no spec, see done-criteria |
| T03 | Review and merge #67, #60, #61 | docs, `core/cache.py`, `core/structured.py` | `quality.yml` green on `main`; `hellm cache stats` runs and `hellm chat --help` shows `--json-schema`; #11 is closed | L | T02 | M2 | PR #67, PR #60, PR #61 | decision (merge) | no spec, see done-criteria |
| T04 | Review and merge #62, #63 | `integrations/lm_eval_tasks/`, `core/prompt_registry.py` | `quality.yml` green on `main`; `HELLM_PROMPTS_DIR=examples/prompts hellm prompts list` shows the example prompts; #2 is closed | L | T03 | M1 | PR #62, PR #63 | decision (merge) | no spec, see done-criteria |
| T05 | Review and merge #64, #65 | `docs/api/`, `docs/tutorials/`, `cli/interactive.py` | `quality.yml` green on `main`; `mkdocs build` writes the API pages; `hellm chat-interactive --help` works; #9 is closed | L | T04 | M4 | PR #64, PR #65 | decision (merge) | no spec, see done-criteria |
| T06 | Review and merge #69, #70, #71 | `providers/ollama.py`, `core/usage.py`, docs | `quality.yml` green on `main`; `hellm ollama --help` lists `pull`, `rm`, `show`; `hellm usage summary --help` works; the change-set page is in the navigation | L | T05 | M1 | PR #69, PR #70, PR #71 | decision (merge) | no spec, see done-criteria |
| T07 | Leave cache hits out of the usage log | `client.py`, `tests/core/test_usage.py` | test `test_cache_hit_is_not_recorded`: two equal cached calls give one provider call and one record | S | T06 | M1 | #72 | no | [observability](specs/to-build/observability.md#t07-cache-hits) |
| T08 | Remove leftovers in CI, docs and hints | `.github/actionlint.yaml`, `publish.yml`, `README.md`, `docs/configuration.md`, `docs/publishing.md`, `diagnostics.py`, `cli/doctor.py`, the PDF guide | `actionlint` passes without the file; `git grep -n "doc8\|sphinx" -- README.md .github` finds nothing; `AISUITE_DEFAULT_MODELS` is shown comma-separated; `docs/publishing.md` names the jobs of `publish.yml`; `hellm doctor` names `hellm setup setup`; every relative link in `README.md` has a target; the PDF is deleted | S | T03 | M1 | #73 | no | no spec, see done-criteria |
| T09 | Name run, prompt and role in usage records | `core/usage.py`, `benchmark/runner.py`, `evaluator.py`, `speed.py` | test `test_benchmark_records_carry_run_and_prompt` with two workers; an old log line without the new fields still loads; the two streamed requests of the speed probe are recorded | M | T06 | M1 | #74 | no | [observability](specs/to-build/observability.md#t09-run-context) |
| T10 | Send usage records to a tracing backend | new `integrations/tracing.py`, `core/config.py`, `pyproject.toml` extra, `quality.yml`, `publish.yml` | test with an in-memory exporter: a mocked benchmark gives one span per request in one trace; without the setting the tracing package is not imported; a quick run is visible in the backend; the `tests` job of `quality.yml` installs the extra and runs these tests without skipping them | M | T09, D1 | M1 | #75 | decision, API key for a hosted backend, live model run | [observability](specs/to-build/observability.md#t10-trace-exporter) |
| T11 | Show token use, latency and cost in the dashboard | `scripts/build_dashboard.py`, `scripts/dashboard_template.html`, `weekly-benchmark.yml` | tests on `docs/benchmark/data.json`: a `usage` block with one row per model; no cost column without a price file; the workflow sets `HELLM_USAGE_LOG` and passes the file with `--usage`, and the published page of the next run has the block | M | T09, T10, D2 | M1 | #8 | decision | [observability](specs/to-build/observability.md#t11-usage-in-the-dashboard) |
| T12 | Run lm-eval through the package's own client | `integrations/lm_eval.py`, `quality.yml`, `publish.yml` | parametrised test: for each provider the tasks reach `chat_raw` with the full `provider:model` name; requests to Blablador pass `wait_turn`; a task that needs token probabilities is refused with a message; the `tests` job of `quality.yml` installs the `eval` extra and runs these tests without skipping them | M | T04 | M1 | #76 | no | [science evaluation](specs/to-build/science-evaluation.md#t12-lm-eval-through-the-client) |
| T13 | Show science scores in dashboard and leaderboard | `integrations/lm_eval.py` (`write_results`), `scripts/build_dashboard.py`, `scripts/build_docs.py`, template | tests: a file from `write_results` gives a `science` block in `data.json` and a table in `reports/leaderboard.md`; a second run replaces only its own models | M | T04 | M1 | #77 | no | [science evaluation](specs/to-build/science-evaluation.md#t13-scores-in-the-reports) |
| T14 | Run the science tasks in the benchmark workflow | `.github/workflows/weekly-benchmark.yml` | the workflow installs the `eval` extra, runs the tasks before the dashboard step and passes the files with `--science`; a manual run with `science` switched on ends green, and its pull request changes `reports/leaderboard.md` with at least one PubMedQA or SciQ score | S | T01, T12, T13, D7 | M1 | #3 | decision, live model run | [science evaluation](specs/to-build/science-evaluation.md#t14-workflow-step) |
| T15 | Add a physics task | `integrations/lm_eval_tasks/` | the task runs with lm-eval's dummy model in a test; it is listed in `docs/usage.md` | S | T12, D7 | M1 | #78 | decision | [science evaluation](specs/to-build/science-evaluation.md#t15-physics-task) |
| T16 | Confirm two green weekly runs in a row and close the failure issues | none | two consecutive scheduled runs of `weekly-benchmark.yml` have the conclusion `success` and judged results; #47 to #53 and #55 are closed with a link to PR #58 | S | T01 | M1 | #47 | live model run, merge of the generated pull request | no spec, see done-criteria |
| T17 | Save judge verdicts as they arrive, one result file | `cli/benchmark.py`, `benchmark/runner.py`, `evaluator.py`, `weekly-benchmark.yml` | test: a run stopped after n verdicts and continued with `--resume` asks the judge only for the rest; one `benchmark_*.json` per run | M | T09 | M1 | #79 | no | [judging checkpoint](specs/to-build/T17-judging-checkpoint.md) |
| T18 | Fix small benchmark defects | `benchmark/runner.py`, `cli/common.py`, `reporting/stats.py`, `weekly-benchmark.yml`, `pyproject.toml` | `repeat` is gone, also from the `vulture` ignore list; the `--models` help states what is used; the expected failure for `generate_insights` is an ordinary passing test; the workflow comment names no number of prompts | S | T06 | M1 | #80 | no | no spec, see done-criteria |
| T19 | Add the remaining quality checks that are chosen | `quality.yml`, `pyproject.toml` | each chosen check fails on a prepared bad change and passes on `main`; the others are listed as descoped in the issue | M | T02, D11 | M1 | #81 | decision | [quality checks](specs/to-build/T19-quality-checks.md) |
| T20 | Find `.env` from the working directory, state its order | `core/config.py`, `diagnostics.py`, `docs/configuration.md` | tests for all levels of the order in a temporary directory; `hellm doctor` prints which files were read | M | T03, D12 | M2 | #82 | decision | [configuration](specs/to-build/configuration.md#t20-env-lookup-and-precedence) |
| T21 | Protect the key in the setup command | `cli/setup.py` | test: `hellm setup setup --show` does not contain the key; the file has mode 0600, also if it existed before | S | T03 | M2 | #83 | no | [configuration](specs/to-build/configuration.md#t21-setup-command) |
| T22 | Fix `--max-tokens`, chat timeout and manager cache | `cli/chat.py`, `client.py`, `core/model_manager.py` | tests: `--max-tokens 5` reaches the provider without `--fallback`; `chat()` passes `HELLM_REQUEST_TIMEOUT`; a listing older than 24 hours is fetched again and a failed fetch exits with code 1 | S | T06 | M2 | #84 | no | [client routing](specs/to-build/client-routing.md#t22-request-defaults) |
| T23 | Handle rate limits in the client | new `core/retry.py`, `client.py`, `benchmark/runner.py` | the existing runner tests pass against the moved code; test: `chat()` waits for `Retry-After` within the allowed time and otherwise raises an error that names the wait | M | T22 | M2 | #85 | no | [client routing](specs/to-build/client-routing.md#t23-rate-limits) |
| T24 | Use the configured fallback in CLI and MCP | `cli/chat.py`, `cli/interactive.py`, `mcp/tools.py` | test with a provider that raises: `hellm chat` answers from `HELLM_FALLBACK_MODELS` and says so; without the variable the behaviour is unchanged | M | T23, D4 | M2 | #86 | decision | [client routing](specs/to-build/client-routing.md#t24-configured-fallback) |
| T25 | Choose a model by preference | new `core/router.py`, `client.py`, `cli/chat.py` | tests on a fixed data file: each preference gives the expected order with `blablador:` names; the choice and its reason are logged | M | T24, D2, D3 | M2 | #4 | decision | [client routing](specs/to-build/client-routing.md#t25-routing-preference) |
| T26 | Test structured output with real providers | new `tests/integrations/test_structured_live.py`, `docs/usage.md` | the test passes for Blablador, OpenAI and Ollama where a key or server is present and is skipped otherwise; the docs name which mode each provider used | S | T03 | M2 | #6 | API key, live model run | [structured output check](specs/to-build/T26-structured-output-live.md) |
| T27 | Add vLLM and defaults for local models | new `providers/vllm.py`, `client.py`, `core/config.py` | tests against a fake server: `vllm:NAME` reaches `HELLM_VLLM_URL`; local defaults apply only to `ollama:` and `vllm:` | M | T06, D5 | M2 | #87 | decision | [local models](specs/to-build/local-models.md#t27-vllm-and-local-defaults) |
| T28 | Run one local benchmark through the reports | `docs/benchmarking.md` | `hellm bench --local --quick` on a real Ollama server, then `hellm report`, gives a report with that model; the commands and the model are in the docs | S | T27 | M2 | #5 | live model run | [local models](specs/to-build/local-models.md#t28-local-benchmark-run) |
| T29 | Semantic cache, only if D6 asks for it | `core/cache.py`, `core/embeddings.py` | tests with fixed vectors: a similar question is a hit above the threshold and a miss below | M | T03, T35, D6 | M2 | none until D6 | decision | [semantic cache](specs/to-build/T29-semantic-cache.md) |
| T30 | Remove unused code and settle the lock files | files of B18, `uv.lock`, `requirements.txt` | `git grep -nE "hellmholtz.export|config_converter|generate_chart|get_prompts_by_category_or_default" -- src tests scripts .github` finds nothing that belongs to the removed code; every remaining lock file is checked in `quality.yml` | S | T02, D13 | M2 | #88 | decision | no spec, see done-criteria |
| T31 | Test against the real `aisuite` and fix the fallback names | delete `aisuite/`, `client.py`, `tests/`, workflows | `python -c "import aisuite; print(aisuite.__file__)"` in the root prints a path in `site-packages`; `_qualify_fallback("mistral")` gives `ollama:mistral`; the two affected tests pass | S | T06 | M2 | #89 | no | [aisuite stub](specs/to-build/T31-aisuite-stub.md) |
| T32 | Compare agent frameworks on two workflows | new `docs/agent-framework-evaluation.md`, `examples/agents/` | the page has a filled matrix for the candidates, the measured runs and one recommendation; each example runs with one command | L | T31 | M4 | #26 | live model run | [agents](specs/to-build/agents.md#t32-framework-comparison) |
| T33 | Tool interface, basic tools and the tool-calling loop | new `src/hellmholtz/agent/` | tests with scripted model answers: a two-step task ends with the right answer; reading outside the workspace is refused; the turn limit is reported | M | T31, T32, D9 | M3 | #90 | decision | [agents](specs/to-build/agents.md#t33-loop-and-tools) |
| T34 | `hellm agent` | new `cli/agent.py`, `docs/usage.md` | CLI tests with a mocked loop; one recorded run of a two-tool task on a Blablador model; #16 is closed | M | T33 | M3 | #7 | live model run | [agents](specs/to-build/agents.md#t34-hellm-agent) |
| T35 | Document loading, embeddings and vector store | new `src/hellmholtz/rag/`, `core/embeddings.py`, `rag` extra, `quality.yml`, `publish.yml` | tests with a fake embedder: PDF, Markdown and TXT are indexed and found again with file and page; without the extra `import hellmholtz` works; the `tests` job of `quality.yml` installs the extra and runs these tests without skipping them | L | T06, D8 | M3 | #91 | decision | [RAG](specs/to-build/rag.md#t35-index) |
| T36 | `hellm rag ingest` and `hellm rag chat` | `rag/`, new `cli/rag.py`, `docs/usage.md` | CLI tests with fakes: the answer is followed by its sources, an empty index gives a clear error; one live run on real documents; #21 is closed | M | T35 | M3 | #1 | live model run | [RAG](specs/to-build/rag.md#t36-hellm-rag) |
| T37 | One page section per supported client | `docs/connect-your-client.md`, `docs/blablador-integrations.md` | each client chosen in D10 has a section with address, key, model name and a check; the page states that the MCP server has no login on HTTP | M | T03, T44, D10 | M4 | #92 | decision | [client connections](specs/to-build/client-connections.md#t37-client-sections) |
| T38 | Check each client section with the real app | `docs/connect-your-client.md` | every section shows app version and date of a successful chat; Claude Desktop answered through `hellm mcp` | S | T37 | M4 | #40 | desktop app, API key | [client connections](specs/to-build/client-connections.md#t38-checks-with-real-apps) |
| T39 | API pages for the new modules and a strict docs build | `docs/api/`, `docs/index.md`, `quality.yml` | `mkdocs build --strict` passes locally and as a job; pages exist for `core.cache`, `core.structured`, `core.prompt_registry`, `core.usage` and `cli.interactive` | S | T06 | M4 | #93 | no | no spec, see done-criteria |
| T40 | Tutorials for RAG and the agent | `docs/tutorials/`, `mkdocs.yml` | both are in the navigation; their commands run as written on a sample folder in the repository | S | T34, T36, T39 | M4 | #10 | live model run | no spec, see done-criteria |
| T41 | Add `--no-cache` to interactive chat and prompt runs | `cli/interactive.py`, `cli/prompts.py` | tests: `hellm chat-interactive --no-cache` and `hellm prompts run --no-cache` call `chat()` with `cache=False`; without the option the behaviour is unchanged | S | T05 | M4 | #94 | no | no spec, see done-criteria |
| T42 | Keep original values out of the anonymized output | `anonymizer/convenience.py`, `tests/anonymizer/test_convenience.py` | tests for `anonymize_file` and `anonymize_files`: anonymizing `x.json` leaves an output file without any original value and a separate file with the mapping; `n.md` and `n.txt` get one mapping file each | S | - | M1 | #95 | no | [anonymizer files](specs/to-build/T42-anonymizer-sidecar.md) |
| T43 | Check the interactive chat in a real terminal | `docs/usage.md`, `cli/interactive.py` | a session with history from an earlier session, a multi-line message, a code block, `/save` and Ctrl-D was run in a real terminal; `docs/usage.md` names the terminal and the date; every failure has an issue or a fix with a test | S | T05 | M4 | #96 | live model run | no spec, see done-criteria |
| T44 | Let `hellm proxy` reach Blablador models | `integrations/litellm.py`, `docs/connect-your-client.md`, `examples/one-api/README.md` | tests: for `blablador:alias-fast` the generated config has the model `openai/alias-fast`, the Blablador address and a reference to the key variable, never the key; two models separated by a comma give two entries; `openai:` names are unchanged | S | T03 | M4 | #97 | no | [client connections](specs/to-build/client-connections.md#t44-proxy-to-blablador) |

## 6. Open decisions and risks

### 6.1 Decisions

Each decision blocks the tasks named with it. D1 and D7 are needed by about 6 January, because the definition of done of M1 depends on them.

**D1 Which tracing backend? (T10)**

| Option | What it costs |
| --- | --- |
| Arize Phoenix over OpenTelemetry | No account, and no data leaves the machine. Somebody has to run a server. Runs in GitHub Actions cannot reach a server on a laptop, so only local benchmark runs would show up, unless Phoenix is hosted somewhere |
| W&B Weave | An account, and an API key as a repository secret. Weekly runs show up without a server to run. Model names, token counts and times go to an outside company |
| LangSmith | The same costs as W&B Weave. Closest to LangChain, which this repository does not use |

The specification is written for OpenTelemetry, because the exporter is then not tied to one product. If the weekly runs should appear without hosting anything, a hosted backend is the only choice. This decision also settles how "tracing visible for benchmark runs" is shown for M1.

**D2 Should cost appear at all? (T11, T25)** Neither the code nor the docs name a price per token for Blablador, so there is nothing to compute from. One way is to leave cost out and note it in #8; the acceptance criterion that names cost is then descoped. The other is a small price file for the paid providers, which the owner has to update. Prices built into the package go out of date without anybody noticing.

**D3 What does "cost vs. performance" mean for routing? (T25)** It can be descoped, since the fallback chain already covers outages. It can mean choosing by the benchmark's own scores for quality and speed; this needs a data file, and old data gives wrong choices. Choosing by cost needs a price file from D2 as well.

**D4 When may a request move to another provider by itself? (T24)** A prompt that was meant for Blablador could be sent to a commercial provider. The proposal is: only if the user has set `HELLM_FALLBACK_MODELS`, and the answer always says which model gave it. The alternative is to keep the present behaviour, where every CLI call needs `--fallback`; the acceptance criterion "transparently falls back per config" then stays open.

**D5 Is vLLM in scope, and which local defaults? (T27)** vLLM means one more provider and its tests, without a real server in CI. Without it, #5 needs a note that vLLM was descoped. For the defaults, the specification proposes a longer timeout, one request at a time and no automatic model choice from the network.

**D6 Is semantic caching wanted? (T29)** It returns a stored answer for a similar question, so it can return a wrong one, and each lookup costs an embedding request. The exact-match cache in #60 has neither problem. The proposal is to descope it. If it is built, it needs the embedding code of T35 and therefore lands after the date of M2. Merging #60 closes #11 either way.

**D7 Which science tasks run, on which models, how often? (T14, T15)** The proposal is PubMedQA and SciQ with 50 questions each, on the models of the monthly full run. That is 100 more requests per model. For physics, the physics questions inside SciQ may be enough, or the physics subjects of MMLU become a third task.

**D8 What is the RAG stack, and what happens to #21? (T35)**

| Option | What it costs |
| --- | --- |
| Small own pipeline: `chromadb`, `pypdf`, embeddings from Blablador | Two optional packages. Document text is sent to Blablador for embedding and for the answer. It departs from the wording of #1, which names LangChain and LlamaIndex |
| LangChain or LlamaIndex, as #1 says | More packages to keep up to date. More loaders and retrievers to choose from later |
| #21 as it is, with local `sentence-transformers` embeddings | Embeddings stay local. `torch` becomes part of the extra, with a large download and more memory. The branch has to be rebuilt on the current code |

The specification follows the first option. In all three the AnythingLLM container part of #21 is left out, because no checklist item asks for it.

**D9 Which base for the agent, and which tools? (T33)** Decide after T32. The candidates are the loop in `aisuite` 0.2.0, which needs no new package, the OpenAI Agents SDK, and LangGraph. It is also possible to skip the comparison and take the `aisuite` loop now, which removes the longest task before M3; #26 would then be closed with a note. Two tools need a yes or no: web search, which needs a package and sends queries to a search service, and running Python, which can use the existing bubblewrap sandbox and therefore works only on Linux.

**D10 Which clients are supported, and how far does the gateway go? (T37, T38)** #40 recommends Cherry Studio, LibreChat and Claude Code. Each further client is one more section to check again when the app changes. For Claude Code the choice is to stay with the LiteLLM proxy, once T44 has made it reach Blablador, or to follow Anthropic's own gateway protocol, which means a second code path and a new task. For the MCP server the question is whether use over a network is supported. If yes, it needs a login, which is also a new task. If no, the documentation says that it is for the local machine only.

**D11 Which further checks from #22 are worth their upkeep? (T19)** The proposal is a check for missing docstrings on public functions and a check for changes in the public API against the last release. Splitting the tests into groups gains little at 40 seconds. Incremental analysis, performance checks and coverage limits per module would be descoped.

**D12 Which source of settings wins, and where is `.env` searched? (T20)** Today the project `.env` wins over the shell, and `docs/configuration.md` says so. Many tools do it the other way round, but a change could surprise existing users. Searching from the working directory is what a user of an installed package expects. A `.env` in a cloned repository could then change `BLABLADOR_API_BASE` and so receive the user's key. The specification therefore refuses an address from the project file together with a key from another source, unless the user allows it.

**D13 What can be deleted? (T30)** The candidates are `src/hellmholtz/export.py`, `src/config_converter/`, `scripts/generate_chart.py` and one unused helper. `export.py` can be imported by users of the package, so its removal belongs in the release notes. For the lock files: CI and the release build use Poetry, nothing in the repository uses `uv.lock`. Keeping both means two lock commands for every dependency change. Deleting `uv.lock` ends `uv sync` for contributors who use it.

### 6.2 Risks

- **The date for M1.** The weekly run starts on Sundays. Before 14 January these are 27 December, 3 January and 10 January, and there is a full run on 1 January. If #58 is not merged and the key not valid by 3 January, two scheduled runs in a row are no longer possible in time. If the run on 3 or 10 January fails, the owner has to count manual runs or move the date. Tracing and the science scores need two decisions and two drafts from the end of the merge order.
- **One maintainer.** Every merge, decision, key and live run goes through the owner. Of the 44 tasks, 29 need the owner for something other than reading the pull request.
- **An external API.** Models are renamed and removed and limits change. The logs show the API key rejected in every weekly run from 18 October to 13 December. The workflow did not stop at the first rejected request; it sent every request of the run and failed later for another reason. With #58 it checks the key first.
- **Memory and download size.** `lm-eval` itself does not need `torch`. Its `hf` extra and `sentence-transformers` do. As long as neither is added, the package installs on small machines and runners. This is one reason for the first option in D8.
- **Two lock files.** `uv.lock` still had version 0.6.5 at release 0.6.7, and no check failed. An audit of `poetry.lock` says nothing about `uv.lock`.
- **Drafts going stale.** Thirteen of the 14 drafts edit `CHANGELOG.md`, and some also conflict in code. The combined tree was tested on 25 December. Any other change to `main` before the merges, including a dependency update, makes that test less useful. #16 and #21 have been open since January and March and conflict with `main`.
- **Generated pull requests.** With #58 the results reach `main` only when the owner merges the generated pull request. GitHub does not start other workflows for pull requests opened with the workflow token, so `quality.yml` does not run on them.
- **The docs theme.** `mkdocs-material` announces its end of life for 5 May 2027 in its build output.

## 7. Specifications

The [as-built specifications](specs/README.md) describe what is on `main`:
[client](specs/client.md), [core](specs/core.md), [benchmark](specs/benchmark.md), [lm-eval](specs/lm-eval.md), [reporting](specs/reporting.md), [monitoring](specs/monitoring.md), [anonymizer](specs/anonymizer.md), [cli](specs/cli.md), [mcp-server](specs/mcp-server.md), [workflows](specs/workflows.md), [packaging](specs/packaging.md).

The [target specifications](specs/to-build/README.md) describe what does not exist yet. When a task is merged, its content moves into the matching as-built specification and the target file is deleted.
