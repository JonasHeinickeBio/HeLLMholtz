Status: as built on main (d1a07f7), taken from the code.

# Integrations: lm-eval and LiteLLM proxy

## Purpose

Two thin wrappers in `src/hellmholtz/integrations/`: one passes a model and task list to the lm-evaluation-harness, the other starts a LiteLLM proxy, optionally with a Claude Code setup snippet. Both depend on optional extras.

## Public interface

### `src/hellmholtz/integrations/lm_eval.py`

```python
def run_lm_eval(model: str, tasks: list[str], *, num_fewshot: int | None = None, batch_size: str | None = "auto", device: str | None = None, limit: float | None = None) -> None
```

### `src/hellmholtz/integrations/litellm.py`

```python
MASTER_KEY_ENV_VAR = "LITELLM_MASTER_KEY"

def generate_master_key() -> str
def build_proxy_config(model: str, model_name: str, master_key: str | None = None) -> str
def claude_code_snippet(host: str, port: int, model_name: str, master_key: str, key_from_env: bool = False) -> str
def claude_code_settings(host: str, port: int, model_name: str, master_key: str, key_from_env: bool = False) -> str
def start_proxy(model: str, port: int = 4000, config_path: str | None = None, debug: bool = False, host: str = "127.0.0.1", model_name: str | None = None, master_key: str | None = None, claude_code: bool = False) -> None
```

### CLI (`src/hellmholtz/cli/integrations.py`)

| Command | Argument or flag | Type | Default |
| --- | --- | --- | --- |
| `hellm lm-eval` | `MODEL` | str | required |
| | `TASKS` (comma separated) | str | required |
| | `--num-fewshot` | int | none |
| | `--limit` | float | none |
| `hellm proxy` | `MODEL` | str | required |
| | `--port` | int | `4000` |
| | `--host` | str | `127.0.0.1` |
| | `--name` | str | none |
| | `--master-key` | str | secret, no default |
| | `--config` | str | none |
| | `--claude-code` | flag | off |
| | `--print-claude-settings` | flag | off |
| | `--debug` / `--no-debug` | bool | `False` |

`hellm bench-throughput` is registered in the same file; see [cli.md](cli.md).

### Configuration

| Key | Default | Use |
| --- | --- | --- |
| `LITELLM_MASTER_KEY` | secret, no default | proxy key when `--master-key` is absent |
| extra `eval` | `lm-eval>=0.4.13,<0.5` | `pyproject.toml` |
| extra `proxy` | `litellm[proxy]>=1.103.2,<2` | `pyproject.toml` |

## Inputs and outputs

`run_lm_eval` maps `openai:`, `anthropic:`, `google:`, `ollama:` and `blablador:` models to `model="openai-chat-completions"` with `model_args="model=<name>"`. Any other string is passed as the lm-eval model type with empty arguments. It prints the lm-eval results table and returns nothing.

`start_proxy` runs the `litellm` executable as a subprocess. Generated YAML:

| Key | Value |
| --- | --- |
| `model_list[0].model_name` | alias (`--name`, else the model string) |
| `model_list[0].litellm_params.model` | `provider:name` rewritten to `provider/name` |
| `general_settings.master_key` | only when a key applies |

It prints the OpenAI URL (`/v1/chat/completions`), the Anthropic URL (`/v1/messages`) and, in Claude Code mode, a shell snippet and a `settings.json` fragment (`env.ANTHROPIC_BASE_URL`, `env.ANTHROPIC_MODEL`, `apiKeyHelper`).

```mermaid
flowchart TD
    A["hellm proxy"] --> B{"--config given?"}
    B -->|yes| C["litellm --config FILE"]
    B -->|no| D{"alias or master key?"}
    D -->|yes| E["temporary YAML, litellm --config"]
    D -->|no| F["litellm --model MODEL"]
```

## Invariants and error behaviour

- Key order: argument, then `LITELLM_MASTER_KEY`, then a generated `sk-hellm-...` key in Claude Code mode only. Without any key the proxy is open and a warning line is printed. The default bind address is loopback.
- With a key from the environment the printed snippet refers to `$LITELLM_MASTER_KEY`. A key passed as argument or generated is printed literally in Claude Code mode.
- `build_proxy_config` raises `ValueError` on empty values or control characters.
- The generated config lives in a temporary directory removed after the proxy exits.
- A missing `litellm` executable gives a message and exit code 1. Ctrl-C and signal termination count as a clean stop; a positive exit code raises `CalledProcessError`.
- A missing `lm_eval` package prints an install hint and exits 1. Other errors reach the CLI `handle_error`.
- No retries, timeouts or HTTP status handling are written here.

## Limits and measured figures

| Figure | Value | Source |
| --- | --- | --- |
| Default port | 4000 | `litellm.py` |
| Random part of a generated key | 24 bytes (`token_urlsafe(24)`) | `litellm.py` |

Performance: not measured.

## Tests

| File | Checks |
| --- | --- |
| `tests/integrations/test_integrations.py` | `run_lm_eval` and `start_proxy` with mocks |
| `tests/integrations/test_proxy_claude_code.py` | key generation, YAML, snippet, command line |
| `tests/integrations/test_cli_integrations.py` | CLI implementation functions |
| `tests/providers/test_litellm.py` | `start_proxy` |

No test runs a real proxy or a real lm-eval task.

## Known gaps

- `run_lm_eval` sends `blablador:`, `anthropic:`, `google:` and `ollama:` models to the OpenAI chat completions type without a base URL or key setting, so the provider prefix is dropped (`lm_eval.py:43-50`).
- The comments in `lm_eval.py:32-41` describe the mapping as a simple pass-through that is still open.
- `batch_size` and `device` cannot be set from the CLI.
- `_to_config_model` turns `blablador:x` into `blablador/x`; the code adds no LiteLLM settings for Blablador (`litellm.py:50`).
- `--config` makes `--name` and `--master-key` ignored, with a printed warning (`litellm.py:234`).
