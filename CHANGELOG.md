# Changelog

All notable changes to HeLLMholtz will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **Leftovers.** `hellm doctor` names `hellm setup setup`. README and docs show
  `AISUITE_DEFAULT_MODELS` comma-separated, `docs/publishing.md` names the jobs of `publish.yml`,
  and the `doc8` and `sphinx` steps, dead report links, an outdated PDF guide and
  `.github/actionlint.yaml` are gone.

- **Scheduled workflows.** The daily and weekly workflows publish generated files through one
  pull request (`automation/generated-updates`) instead of pushing to `main`, which the
  repository ruleset rejects. The weekly run checks the API key first, fails when no judged
  results were produced, and comments on the open failure issue instead of opening a new one.
- `hellm proxy blablador:NAME` now reaches Blablador, also for a comma-separated list of models.
  The model is exposed under its bare name, and `BLABLADOR_API_KEY` must be set.

### Added

- **CI checks on pull requests.** `quality.yml` runs ruff, mypy, pytest with coverage, pip-audit,
  vulture and config validation (lock file, YAML/JSON/TOML syntax, actionlint).
  A `docs` job runs `mkdocs build --strict`; the API reference covers the cache, structured
  output, prompt registry, usage log and interactive chat modules.

- **Response cache.** Opt-in exact-match cache for `chat()` in a SQLite file (`HELLM_CACHE`,
  TTL and size limit), `cache=` per call, `hellm chat --no-cache` and `hellm cache stats|clear`. `hellm chat-interactive` and
  `hellm prompts run` take `--no-cache` too.

- **Structured output.** `hellmholtz.core.structured.chat_structured` returns an answer validated
  against a Pydantic model or a JSON Schema, and `hellm chat --json-schema PATH` does the same
  from the command line.

- **Science scores in the reports.** `scripts/build_dashboard.py --science FILE...` shows the
  scores of `hellm lm-eval --output` in the dashboard, `reports/leaderboard.md` and the
  performance pages. Output names with dots are no longer cut at the last dot.
- **Science tasks for `hellm lm-eval`.** `hellm_pubmedqa`, `hellm_sciq` and the group
  `helmholtz_science` score short generated answers, so they run on chat APIs. New `--output`
  option writes JSON and markdown scores.
- **`hellm lm-eval` uses the package's client.** `provider:model` names now reach their own
  provider instead of the OpenAI endpoint, Blablador requests are rate-limit paced, and tasks
  that need token probabilities are refused with a message.

- **Prompt registry.** Versioned Jinja2 prompt templates as YAML files, with a content hash per
  version, `hellm prompts list|show|render|run`, and `hellm bench --prompt-ref` to benchmark
  them under the id `name@version` (#2).

- **API reference and tutorials.** The docs site has a reference generated from the docstrings and
  two tutorials (benchmarking, availability with local fallback).

- **Interactive chat.** `hellm chat-interactive` keeps the conversation in a JSON session file,
  accepts multi-line input, renders Markdown with highlighted code and has slash commands
  (`/help`, `/clear`, `/save`, `/config`, `/model`, `/system`, `/history`, `/sessions`, `/exit`) (#9).

- **Local models.** `hellm ollama pull`, `rm` and `show`, and `hellm bench --local` to benchmark
  the installed Ollama models. Charts keep the tag in Ollama model names.

- **Usage log.** `HELLM_USAGE_LOG` records model, latency, token usage and outcome of every chat call
  as JSON lines (off by default); `hellm usage summary` aggregates them per model (#8).
  Records of benchmark, judge and speed probe requests also name the run, the prompt and the role,
  and the speed probe's streamed requests are recorded (#74). Answers from the response cache are
  not recorded (#72).

- **Retries in `chat()`.** Rate limits, model restarts and lost connections are retried, waiting
  at most `HELLM_MAX_RETRY_WAIT` seconds (default 30, `0` turns retries off). A longer
  `Retry-After` raises an error that names the wait. The benchmark's retry code moved to
  `core/retry.py`.

- **Informativeness weighting.** Prompts solved by (almost) every model count less (`4*p*(1-p)`, floor
  0.15); the unweighted mean is kept as `raw_score`.

- **Hard tier.** 15 new difficulty-3 prompts (math, reasoning, coding with unit tests, instruction,
  extraction, knowledge) and `hellm bench --hard`, because the first suite saturated at 95-100.

- **Live availability.** `hourly-availability.yml` probes every Blablador chat alias once an hour
  with an 8-token request and publishes `availability.json`, a shields badge and a status image
  on the `status-data` branch; the README shows both. No hourly commits on `main`.
- **README charts.** Quality-versus-speed scatter with Pareto frontier and a category heatmap,
  next to the leaderboard bars; the README table is now compact (score, speed, reliability, prompts).
- **Rate-limit pacing.** Benchmark and judge requests are spaced per model at 80 % of Blablador's
  documented limit; 429s wait for `Retry-After`. The selector prefers aliases over descriptive names.

- **Generated docs and wiki.** `scripts/build_docs.py` writes a performance page, a
  scored model table and the GitHub wiki pages from the latest benchmark; the docs site
  (with the dashboard at `/benchmark/`) is now built and deployed to Pages by the weekly
  workflow.
- **Speed and reasoning metrics.** Streamed speed probe per model (time to first token,
  decode tokens/s, 0-100 speed score), reasoning-token share and cut-off rate, six more
  reasoning prompts (58 total) with a judged process rubric, and a dashboard speed view
  (TTFT / latency / throughput vs. quality).
- **Benchmark v2.** 58 prompts across 11 categories, each with deterministic `checks`
  (exact answers, executed unit tests, JSON/format/length rules) and/or a `reference` +
  `rubric` for the judge. `Prompt` gained `reference`, `rubric`, `checks`, `difficulty`.
- **Combined scoring** (`benchmark.scoring`): 0-100 per run from checks and judge, failed runs
  count as 0, macro-averaged category leaderboard with 95% CI.
- **LLM-as-a-Judge rewrite**: blind, rubric- and reference-aware JSON verdicts, judge panel
  (`--evaluate-with default` or a comma list), no self-judging, disagreement stored as
  `judge_spread`. Fully check-covered prompts skip the judge.
- `hellm bench --concurrency N` runs (model, prompt-chunk) units in parallel.
- Interactive dashboard (`scripts/build_dashboard.py`): leaderboard, quality-vs-speed Pareto
  chart, category heatmap, radar compare, trend lines, per-model drill-down, prompt difficulty.
  Also writes `reports/leaderboard.svg`/`.md` and rewrites the README leaderboard section.
- `scripts/select_models.py` (chat-model selection, `--new-since`), `docs/benchmarking.md`.
- GitHub Actions: the weekly benchmark judges, merges, rebuilds the dashboard and deploys it to
  Pages; the daily check only syncs the model registry and sends one tiny request per model to
  record availability (scored benchmarks of new models run in the weekly workflow).
- New Blablador models: Mistral Large 4, DeepSeek-V4.1-Flash (Booster and HZDR), MedGemma,
  HyperQwen, plus the rest of the current registry.
- Ollama fallback: `chat_with_fallback` / `chat_with_fallback_detailed` retry a failed chat
  against a configurable chain (`HELLM_FALLBACK_MODELS`, default local Ollama), raising
  `FallbackError` with per-model errors when everything fails. `ollama_chat` and
  `hellmholtz.providers.ollama` (`is_available`, `list_models`, `resolve_model`) wrap local
  models; `OLLAMA_API_URL` and `HELLM_OLLAMA_MODEL` configure the server and preferred model.
- `hellm ollama status|models|chat` and `hellm chat --fallback/-f`.

### Fixed

- The publish workflow now lists `create-release` in the `needs` of `upload-release-artifacts`, so
  a manual PyPI run can attach the built files to the release it creates.
- Documentation and the `hellm setup setup` closing hint now show commands the CLI has, and the
  documented Python versions match `pyproject.toml`.
- **Anonymizer mapping file.** `anonymize_file(write=True)` and `anonymize_files()` now name it
  `<output name>.mapping.json` (mode 0600). Before, a `.json` output was overwritten by it and held
  the original values: check the `*.anonymized.json` files you already have. `anonymize_files()`
  with `out_dir` now raises `ValueError` if two inputs share an output name.
- `hellm chat --max-tokens` was ignored unless `--fallback` was given.
- `chat()` had no request timeout; it now uses `HELLM_REQUEST_TIMEOUT` (default 120 s) unless the
  caller passes `timeout`.
- `hellm manager` kept the cached model list forever. A list older than 24 hours is fetched again,
  and a failed fetch exits with code 1 (`BlabladorManager.fetch_models` raises `ModelListError`).
- `generate_insights` returns an empty list for no results instead of raising, and the help of
  `hellm bench --models` states which models are used without it.
- `hellm setup setup --show` masks keys and leaves out comments. The user configuration file is
  written with mode 0600 (directory 0700), also if it existed with wider permissions, and lines
  the command does not set are kept.
- The project `.env` is searched from the working directory instead of from the installed package
  (#82). `HELLM_ENV_FILE` names a file instead, `hellm doctor` lists the files that were read, and an
  unreadable file logs a warning. The precedence is unchanged; `docs/configuration.md` now states it
  correctly: project `.env`, then shell variables, then the user file.
- `hellm models sync` produced an unimportable module (duplicate `available=False`),
  mis-indexed its edits, ignored `max_model_len`, wrote alias ids that never matched the API,
  and never re-enabled models that came back.
- `chat_raw` had no request timeout, so one stalled connection could block a worker for 10 min;
  default is now 120 s (`HELLM_REQUEST_TIMEOUT`). HTTP 429 now backs off 8-60 s instead of 1 s.
- Check matching is robust to LaTeX, sub/superscripts and curly quotes.
- A test stub of `aisuite` in the repository root shadowed the installed library in tests and
  in CI. It is removed, so tests run against the real package.
- A fallback entry without a colon, such as `mistral`, is always an Ollama model. It was passed
  on unchanged when `aisuite` had a provider of that name, and that fallback then failed.
  `mistral:<tag>` still means the Mistral API and now logs a warning with the Ollama spelling.

### Changed

- `hellm bench` writes one `benchmark_*.json` per run instead of two, and judge verdicts are saved
  as they arrive, so `--resume` only asks the judge for the missing ones (#79).
- Runtime dependencies and extras now live in `[project]` metadata (PEP 621), so published
  extras carry real version constraints (`hellmholtz[proxy]` used to install any `litellm`).
  `httpx`, which the code imports directly, is now a declared runtime dependency.
- Development dependencies are split into `test`, `lint`, `typing`, `security` and
  `reporting` groups, replacing `dev`. All are non-optional, so `poetry install` is unchanged;
  `--with dev` no longer exists. `numpy` is declared for `reporting`.
- Dependencies refreshed (`litellm` 1.103, `mcp` 2.2, and transitive updates). `openai` stays
  on 2.x and `rich` on 13.x because `litellm[proxy]` caps both.
- The MCP server now targets `mcp>=2` (`FastMCP` became `MCPServer`); `hellmholtz[mcp]`
  installs 2.x.
- Locked versions of packages with known advisories updated (`aiohttp`, `pillow` 13, `nltk` and
  others).

### Removed

- The `repeat` argument of `run_benchmarks()`, which was accepted and ignored; use
  `replications`.
- Unused dev dependencies `isort` (ruff's `I` rules cover it), `types-redis` and `types-toml`.

## [0.6.7] - 2026-10-01

### Added

- The bundled MCP server now covers the full MCP protocol surface: new `check_model` and
  `run_doctor` tools, `hellm://info` and `hellm://models` resources, and `summarize`,
  `translate`, and `explain` prompts, alongside the existing four tools (issue #40).
- `hellm doctor` — one-shot connectivity diagnostics for python version, optional extras,
  credentials, base URL, model ids, and a live chat round-trip; exits non-zero only on hard
  failures, with `--model` and `--skip-chat` options (issue #40).
- `hellm proxy --print-claude-settings` — prints a ready-to-paste `~/.claude/settings.json`
  block that hands the proxy master key to Claude Code via `apiKeyHelper`, without starting
  the proxy (issue #40).
- "Connect Your Client" documentation hub page routing Claude Code, MCP clients,
  OpenAI-compatible tools, and team deployments to the right setup, plus an
  `examples/one-api/` docker-compose team gateway with per-user tokens (issue #40).

## [0.6.6] - 2026-10-01

### Added

- Bundled MCP server (`hellm mcp`, optional `hellmholtz[mcp]` extra) exposing Blablador
  models to MCP clients such as Claude Desktop and Claude Code: `ask_external`,
  `chat_external`, `list_models`, and `get_info` tools over stdio or streamable HTTP,
  with `hellm mcp --print-config` generating ready-to-paste Claude Desktop configs
  and an integration guide in `docs/blablador-integrations.md` (issue #40).

## [0.6.2] - 2026-09-30

### Added

- System-One (Laya) CLI (`hellm systemone`) for routing clinical states and benchmarking across scenarios.
- Benchmark module for System-One with offline test suite.
- Updated README with System-One usage examples.
- Version bump to 0.6.2.

## [0.6.4] - 2026-09-30

### Fixed
- Updated token limit for System-One model ``alias-laya`` to 8192 to satisfy test expectations.

## [0.6.3] - 2026-09-30
### Fixed
- Removed redundant cast in SystemOne provider to resolve mypy error.
- Bumped package version to 0.6.3.

## [0.6.1] - 2026-09-23

### Changed

- No functional changes. Version bump released immediately after v0.6.0.

## [0.6.0] - 2026-09-23

### Added

- **PII Anonymization** (`hellmholtz.anonymizer`): entity-aware text anonymization
  powered by the ShinrAI PII 1.3 model (any `blablador:` chat endpoint)
  - Detects and redacts personal data (names, emails, phone numbers, addresses,
    account numbers, dates, ...) with optional fuzzy matching
  - Pluggable prompt strategies: `default`, `strict`, `framed`, `footer_off`,
    `multilingual`
  - Long-text support via sentence-aware chunking, configurable retries, and
    optional footer validation for reliable entity reports
- **Python API**: `Anonymizer`, `anonymize_text()`, and `anonymize_file()`
  (writes an `.anonymized` output file plus a JSON sidecar report)
- **CLI**: `hellm anonymize <file>` (print result, write output, JSON report)
  and `hellm anonymize-benchmark` (compare prompt strategies against the
  fixture corpus with ground-truth recall / leak-rate metrics)
- **Benchmark corpus**: anonymizer fixtures with ground-truth entity labels
  (`tests/anonymizer/fixtures/`) and an offline test suite for the whole module

### Documentation

- README: PII Anonymization sections (Python API + CLI usage)
- `reports/anonymizer/prompt-comparison-20260923-131346.md`: live benchmark of
  all five prompt strategies on the ShinrAI PII 1.3 model

### Known limitations

- German dot-separated dates (e.g. `12.03.2025`) may leak with every prompt
  strategy (model limitation; live benchmark: recall 0.944, leak rate 0.056)
- `framed`, `strict`, and `footer_off` are ~5x faster than `default`
  (p50 ≈ 0.3s vs ≈ 1.6s) at equal recall

## [0.5.0] - 2026-09-17

### Added

- **Claude Code support for the built-in proxy**: `hellm proxy <model> --claude-code`
  auto-generates a master key and prints a shell snippet that points Claude Code
  at the proxy via `ANTHROPIC_BASE_URL`, so any routed model (OpenAI, Gemini,
  Ollama, Blablador, ...) works as an Anthropic-compatible endpoint
- **New proxy flags**: `--host`, `--name`, `--master-key`, `--config`, `--claude-code`
- **Automatic proxy config generation**: `--name`/`--master-key` (or the
  `LITELLM_MASTER_KEY` environment variable) produce a temporary LiteLLM config
  file that is cleaned up when the proxy stops
- **docs/claude-code.md**: complete guide for running Claude Code against the proxy

### Changed

- **CLI**: `proxy` options `--port` and `--debug` are now options; passing them
  positionally is no longer supported (minor breaking change)
- **Packaging**: the optional `proxy` extra now installs `litellm[proxy]` so the
  proxy server dependencies (e.g. `websockets`, `uvicorn`) are present; the
  generated config rewrites `provider:model` to the config-compatible
  `provider/model` form (the LiteLLM CLI accepts both, but its config loader
  does not recognize the colon form)
- **Config loading**: a `.env` file can no longer replace a non-empty
  environment variable with an empty one (e.g. a placeholder
  `OPENAI_API_KEY=""` in the project `.env` no longer wipes out a key exported
  in the shell — previously this silently broke `hellm proxy` upstream calls).
  Non-empty `.env` values keep the documented precedence (project `.env` >
  user config).

### Documentation

- New [Claude Code guide](docs/claude-code.md)
- Updated [Usage](docs/usage.md) proxy section with all available flags
- Claude Code guide: recommend naming the `--name` alias after a model in
  Claude Code's catalog (e.g. `claude-sonnet-4-6`) so the CLI applies the
  correct context window instead of logging `unrecognized_model` and assuming
  200k tokens; includes `CLAUDE_CODE_MAX_CONTEXT_TOKENS` workaround

## [0.4.0] - 2026-06-03

### Added

- **User-Level Configuration**: Persistent configuration via `~/.config/hellmholtz/.env`
- **hellm-setup CLI**: Easy one-time setup script for user-level configuration
- **hellm-config CLI**: Alternative configuration management script
- **Configuration Precedence**: Project `.env` overrides user config for per-project overrides
- **User Config Tests**: Comprehensive test coverage for user-level configuration

### Changed

- Configuration system now loads user config first, then project config
- Improved error handling for missing API key configuration

### Documentation

- Added comprehensive [Configuration Guide](docs/configuration.md)
- Updated README with user-level configuration instructions
- Documented configuration precedence and troubleshooting

## [0.3.0] - 2026-03-18

### Fixed

- Fixed type annotations in benchmark scripts (`generate_comprehensive_report.py`, `generate_chart.py`)
- Fixed blanket noqa comments in monitoring module
- Corrected Poetry build command in GitHub Actions workflow (removed invalid `--no-directory` flag)
- Resolved mypy type checking discrepancies between local and CI runs

## [0.2.0] - 2026-03-18

### Added

- **Unified LLM Client**: Single interface for OpenAI, Google, Anthropic, Ollama, and Helmholtz Blablador models
- **CLI Tool**: Command-line interface `hellm` with subcommands for chat, benchmarking, monitoring, and reporting
- **Benchmarking System**: Compare model performance across temperatures, replications, and prompt categories
- **LLM-as-a-Judge Evaluation**: Automated evaluation with comprehensive statistical analysis
- **Interactive Reports**: HTML reports with Chart.js visualizations and Markdown summaries
- **Model Monitoring**: Track Blablador model availability and configuration consistency
- **Throughput Testing**: Performance benchmarking for high-throughput scenarios
- **LM Evaluation Harness Integration**: Support for running academic benchmarks (HellaSwag, Winogrande, MMLU, etc.)
- **LiteLLM Proxy**: Built-in proxy server for model routing and load balancing
- **Flexible Prompt System**: Support for both simple text files and structured JSON prompt collections
- **Token Usage Tracking**: Automatic tracking of input/output tokens in benchmark results
- **GitHub Actions Workflow**: Automated weekly benchmarking with report generation and updates

### Changed

- Updated pyproject.toml with comprehensive project metadata and documentation
- Improved error handling and timeout configuration across all providers
- Enhanced configuration management with environment-based settings

### Documentation

- Comprehensive README with installation, usage, and feature documentation
- Split documentation into organized sections (Installation, Configuration, Usage, Models, Monitoring)
- Added usage examples for both CLI and Python API
- Documented token limits for all supported models
- Added monitoring documentation with health check examples

### Configuration

- Added BLABLADOR_API_KEY and BLABLADOR_API_BASE environment variables
- Added HELMHOLTZ_TIMEOUT_SECONDS configuration
- Added AISUITE_DEFAULT_MODELS for default model selection
- Updated .env.example with comprehensive configuration options

### Dependencies

- Base dependency on aisuite for unified LLM access
- Optional dependencies:
  - `eval`: lm-eval for academic benchmarking
  - `proxy`: litellm for proxy server functionality
  - `reporting`: matplotlib, scipy, seaborn for visualization

## [0.1.0] - 2026-01-12

### Initial Release

- Basic LLM client functionality
- Simple chat interface
- Minimal benchmarking support
- Basic monitoring capabilities
