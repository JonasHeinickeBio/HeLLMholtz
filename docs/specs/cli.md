Status: as built on main (d1a07f7), taken from the code.

# CLI

## Purpose

`src/hellmholtz/cli/` builds the Typer application behind the `hellm` command. Each module registers one command group and calls into the library.

## Public interface

Entry points `hellm` and `hellm-setup` both point to `hellmholtz.cli:main` (`pyproject.toml`). `main()` configures INFO logging and runs the app.

```python
# cli/__init__.py
def create_app() -> typer.Typer
def main() -> None

# cli/common.py
def parse_tasks(tasks_str: str | None) -> list[str] | None
def handle_error(error: Exception, context: str, exit_code: int = 1) -> NoReturn
def load_prompts_from_file(prompts_file: Path) -> list[Prompt]
def format_token_limit(token_limit: int | None) -> str
```

In the tables, `-` means no default (option left unset). A boolean written `--x/--no-x` takes both forms.

### chat, anonymize

`hellm chat MESSAGE`

| Flag | Type | Default |
| --- | --- | --- |
| `--model` | str | required |
| `--temperature` | float | - (0.7 is used) |
| `--max-tokens` | int | - |
| `--fallback`, `-f` | str, repeatable | - |

`hellm anonymize [PATH]` (reads stdin without PATH)

| Flag | Type | Default |
| --- | --- | --- |
| `--model` | str | `blablador:alias-anonymizer` |
| `--prompt` | str | `default` |
| `--temperature` | float | 0.0 |
| `--validate/--no-validate` | bool | on |
| `--fuzzy/--no-fuzzy` | bool | on |
| `--max-chunk-chars` | int | 20000 |
| `--write/--no-write` | bool | off |
| `--out` | path | - (implies `--write`) |
| `--json` | flag | off |
| `--show-entities/--no-show-entities` | bool | off |

`hellm anonymize-benchmark INPUTS...` (files or directories)

| Flag | Type | Default |
| --- | --- | --- |
| `--model` | str | `blablador:alias-anonymizer` |
| `--prompt`, `-p` | str, comma-separated | all variants |
| `--iterations` | int | 1 |
| `--ground-truth` | path | - |
| `--report-dir` | path | `reports/anonymizer` |
| `--validate/--no-validate` | bool | on |

### bench, report, chart, analyze

`hellm bench`

| Flag | Type | Default |
| --- | --- | --- |
| `--tasks` | str | - |
| `--models` | str | `AISUITE_DEFAULT_MODELS` plus the first 3 Blablador models |
| `--prompts-file` | path | - |
| `--prompts-category` | str | - |
| `--all-prompts/--no-all-prompts` | bool | off |
| `--temperatures` | str | `0.1,0.7,1.0` |
| `--max-tokens` | int | - |
| `--replications` | int | 3 |
| `--evaluate-with` | str | - (`default` selects the built-in judge panel) |
| `--quick` | flag | off (20 prompts) |
| `--hard` | flag | off |
| `--judge-workers` | int | 6 |
| `--resume` | path | - |
| `--speed-probe/--no-speed-probe` | bool | on |
| `--concurrency` | int | 1 |
| `--system-prompt` | str | - |

Prompt selection priority: file, category, `--hard`, `--quick`, `--all-prompts`, then the reasoning category.

| Command | Argument or flag | Type | Default |
| --- | --- | --- | --- |
| `report` | `RESULTS_FILE` | path | required |
| `report` | `--format` | `markdown`, `html`, `html-simple`, `html-detailed`, `html-full` | `markdown` |
| `report` | `--output` | path | - |
| `chart` | `RESULTS_FILE` | path | required |
| `chart` | `--output` | path | - |
| `analyze` | `RESULTS_FILE` | path | required |
| `analyze` | `--html-report` | path | - |

### models

| Command | Flags (type, default) |
| --- | --- |
| `models list` | none |
| `models available` | none |
| `models check MODEL` | none |
| `models monitor` | `--test-accessibility/--no-test-accessibility` (bool, off), `--save-report/--no-save-report` (bool, on), `--auto-sync` (flag, off) |
| `models agent` | `--test-accessibility/--no-test-accessibility` (bool, on) |
| `models sync` | `--dry-run/--no-dry-run` (bool, off), `--test-accessibility/--no-test-accessibility` (bool, off) |

### integrations, mcp, doctor

| Command | Argument or flag | Type | Default |
| --- | --- | --- | --- |
| `lm-eval MODEL TASKS` | `--num-fewshot` | int | - |
| | `--limit` | float | - |
| `proxy MODEL` | `--port` | int | 4000 |
| | `--host` | str | `127.0.0.1` |
| | `--name` | str | - |
| | `--master-key` | str (secret, no default) | - |
| | `--config` | str | - |
| | `--claude-code` | flag | off |
| | `--print-claude-settings` | flag | off |
| | `--debug/--no-debug` | bool | off |
| `bench-throughput MODEL` | `--prompt` | str | `Write a long story about a space adventure.` |
| | `--max-tokens` | int | 100 |
| `mcp` | `--model` | str | - |
| | `--transport` | str | `stdio` |
| | `--host` | str | `127.0.0.1` |
| | `--port` | int | 8765 |
| | `--print-config` | flag | off |
| `doctor` | `--model` | str | resolved default model |
| | `--skip-chat` | flag | off |
| | `--timeout` | float | 5.0 |

### manager

| Command | Argument or flag | Type | Default |
| --- | --- | --- | --- |
| `manager list` | `--search`, `-s` | str | - |
| `manager search QUERY` | | | |
| `manager info MODEL_ID` | | | |
| `manager list`, `search`, `info`, `export` | `--api-base` | str | - |
| `manager list`, `search`, `info`, `export` | `--api-key` | str (secret, no default) | - |
| `manager export TOOL` | `--models`, `-m` | str | `alias-code` |
| | `--output`, `-o` | str | - |
| | `--no-merge` | flag | off |
| `manager tools` | | | |

`TOOL` is one of `opencode`, `claude-code`, `continue`, `aider`, `cursor`, `generic-openai`, `hermes`, `jan`, `langchain`, `gpt4all`, `pi`.

### ollama, setup, systemone

| Command | Argument or flag | Type | Default |
| --- | --- | --- | --- |
| `ollama status` | none | | |
| `ollama models` | none | | |
| `ollama chat MESSAGE` | `--model` | str | `HELLM_OLLAMA_MODEL`, then first installed |
| | `--temperature` | float | 0.7 |
| `setup setup` | `--api-key` | str (secret, no default) | - |
| | `--base-url` | str | - |
| | `--default-models` | str | - |
| | `--show/--no-show` | bool | off |
| `systemone route STATE` | `--question`, `-q` | str, repeatable | at least one required |
| | `--choice`, `-c` | str, repeatable | - |
| | `--type`, `-t` | str, repeatable | - |
| | `--model`, `-m` | str | `alias-laya` |
| | `--timeout` | float | 300.0 |
| | `--json` | flag | off |
| `systemone benchmark` | `--model`, `-m` | str | `alias-laya` |
| | `--replications` | int | 3 |
| | `--scenarios`, `-s` | str | built-in set |
| | `--output-dir`, `-o` | str | `reports/systemone` |
| | `--timeout` | float | 300.0 |
| | `--no-progress` | flag | off |

The root command also has Typer's `--install-completion` and `--show-completion`.

```mermaid
flowchart LR
    M["hellm"] --> C["chat, anonymize, anonymize-benchmark"]
    M --> B["bench, report, chart, analyze"]
    M --> I["lm-eval, proxy, bench-throughput, mcp, doctor"]
    M --> G["models, manager, ollama, setup, systemone"]
```

## Inputs and outputs

| Command | Reads | Writes |
| --- | --- | --- |
| `bench` | prompts, `--resume` file | two JSON files under `results/`: `benchmark_<t1>.json` from the runner, then `benchmark_<t2>.json` or `benchmark_<t2>_evaluated.json` with speed probes and judge scores |
| `report`, `chart`, `analyze` | results JSON | report, image or HTML at the given path |
| `anonymize` | file or stdin | stdout, optionally `<stem>.anonymized<suffix>` |
| `manager export` | model list | the tool's config file or `--output` |
| `setup setup` | existing user config | `~/.config/hellmholtz/.env` |
| `systemone benchmark` | scenarios JSON | Markdown and JSON in `--output-dir` |

A plain-text `--prompts-file` gives one prompt per line with ids `custom_{i}`; a `.json` file holds prompt objects.

## Invariants and error behaviour

- `handle_error` logs the error, prints `Error: ...` to stderr and exits 1.
- `doctor` exits 1 when a non-warning check fails, else 0.
- `ollama status` exits 1 when the server cannot be reached.
- `setup setup` keeps existing values for the three keys it manages when a flag is omitted.
- `systemone route` and `benchmark` stop before any request when no API key is set.
- HTTP status handling is in the called components, not in the CLI.

## Limits and measured figures

| Figure | Value | Source |
| --- | --- | --- |
| Time estimate printed by `bench` | 3 s per test | `cli/benchmark.py` |
| `bench --models` default additions | 3 Blablador models | `cli/benchmark.py` |

Command start-up time: not measured.

## Tests

| File in `tests/cli/` | Checks |
| --- | --- |
| `test_cli.py` | top-level commands |
| `test_cli_benchmark.py` | `bench`, `report` and related |
| `test_cli_common.py` | shared helpers |
| `test_cli_doctor.py` | `doctor` |
| `test_cli_model_manager.py` | `manager` commands |
| `test_cli_models.py` | `models` commands |
| `test_cli_modules.py` | module registration and smaller commands |
| `test_cli_ollama.py` | `ollama` commands |

No file in `tests/cli/` is dedicated to `anonymize`, `systemone`, `setup` or `mcp`. Coverage per flag was not established.

## Known gaps

- `hellm setup` is a group, so configuring needs `hellm setup setup`; `doctor` tells users to run `hellm setup` (`cli/setup.py:69`, `cli/doctor.py:36`).
- `setup setup --show` prints the config file including the API key (`cli/setup.py`).
- `setup setup` drops any other lines in the config file when it rewrites it (`cli/setup.py:30`).
- `models sync --test-accessibility` is accepted and ignored (`cli/models.py`, `_sync_impl`).
- `models sync` without `--dry-run` prints "Run with --dry-run to preview changes" after it has applied them (`cli/models.py`, `_sync_impl`).
- `models check` on an unavailable model raises `typer.Exit` inside `try ... except Exception`, so an extra empty error is logged; the exit code stays 1 (`cli/models.py`, `_check_impl`).
- `bench-throughput` exits 0 when the benchmark fails (`cli/integrations.py`, `_bench_throughput_impl`).
- `report` with an unknown `--format` writes Markdown without saying so (`cli/benchmark.py`, `_report_impl`).
- `chart` without `--output` builds a `.md` path, and matplotlib rejects it (`cli/benchmark.py`).
- `--prompts-category` help names 4 of the 11 categories (`cli/common.py:23`).
- The `anonymize` help text names "ShinrAI PII 1.3"; the default model id is `alias-anonymizer` (`cli/anonymize.py`).

Documentation that does not match the code:

| Documented | Code | Where |
| --- | --- | --- |
| `hellm monitor` | `hellm models monitor` | `README.md:294`, `docs/usage.md:55`, `docs/monitoring.md:75`, `docs/index.md:37` |
| `monitor --check-config`, `--json` | no such flags | `docs/monitoring.md:81`, `docs/monitoring.md:128` |
| `chat --interactive`, `--system` | no such flags | `README.md:247-250`, `docs/COMPREHENSIVE_GUIDE.md:189-192` |
| `models --details` | no such flag | `docs/COMPREHENSIVE_GUIDE.md:219` |
| `bench-throughput --model/--requests/--concurrency` | model is positional; the other two do not exist | `README.md:272`, `docs/COMPREHENSIVE_GUIDE.md:290`, `docs/usage.md:130` |
| `report --input-file/--output-file/--results-file` | file is positional; `--output` | `README.md:284`, `docs/usage.md:143`, `docs/COMPREHENSIVE_GUIDE.md:298` |
| `lm-eval --model/--tasks` | both positional | `docs/usage.md:151`, `docs/COMPREHENSIVE_GUIDE.md:641` |
