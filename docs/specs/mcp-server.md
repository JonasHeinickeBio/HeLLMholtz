Status: as built on main (d1a07f7), taken from the code.

# MCP server

## Purpose

`src/hellmholtz/mcp/` exposes Blablador models to MCP clients as tools, resources and prompts. `tools.py` holds the logic without importing `mcp`; `server.py` binds it to `MCPServer` (needs the `mcp` extra, `mcp>=2.2.0,<3`).

## Public interface

Start with `hellm mcp` (flags in [cli.md](cli.md)) or `python -m hellmholtz.mcp`.

```python
# mcp/server.py
def create_server(default_model: str | None = None) -> Any
def run_server(default_model: str | None = None, transport: str = "stdio", host: str = "127.0.0.1", port: int = 8765) -> None

# mcp/tools.py
def resolve_default_model(model: str | None = None) -> str
def claude_desktop_config(model: str | None = None, command: str = "hellm", args: list[str] | None = None) -> str
def prompt_summarize(text: str, style: str | None = None) -> list[dict[str, str]]
def prompt_translate(text: str, target_language: str) -> list[dict[str, str]]
def prompt_explain(text: str, audience: str | None = None) -> list[dict[str, str]]
DEFAULT_MODEL_ENV_VAR = "HELLM_MCP_MODEL"

class HellmTools:
    def __init__(self, default_model: str | None = None) -> None
    def models_json(self) -> str
```

Tools. Every tool returns a string.

| Tool | Required | Optional (type, default) | Returns |
| --- | --- | --- | --- |
| `ask_external` | `prompt: string` | `system: string`, `model: string`, `temperature: number`, `max_tokens: integer` (all null) | model answer |
| `chat_external` | `messages: string` (JSON array) | `model`, `temperature`, `max_tokens` (null) | model answer |
| `check_model` | | `model: string` (null) | one-line availability verdict |
| `run_doctor` | | `model: string` (null), `skip_chat: boolean` (false) | check lines and verdict |
| `list_models` | | | one `blablador:<name>` per line |
| `get_info` | | | default model and whether key and URL are set |

| Resource | MIME type | Content |
| --- | --- | --- |
| `hellm://info` | `text/plain` | same text as `get_info` |
| `hellm://models` | `application/json` | model catalogue |

| Prompt | Required | Optional |
| --- | --- | --- |
| `summarize` | `text` | `style` |
| `translate` | `text`, `target_language` | |
| `explain` | `text` | `audience` |

| Environment variable | Default | Used by |
| --- | --- | --- |
| `HELLM_MCP_MODEL` | - | model resolution |
| `HELLM_MCP_TRANSPORT` | `stdio` | `python -m hellmholtz.mcp` only |
| `HELLM_MCP_HOST` | `127.0.0.1` | `python -m hellmholtz.mcp` only |
| `HELLM_MCP_PORT` | `8765` | `python -m hellmholtz.mcp` only |
| `BLABLADOR_API_KEY` | secret, no default | model calls |
| `BLABLADOR_API_BASE` | see [core.md](core.md) | model calls |

## Inputs and outputs

`chat_external` accepts `[{"role": "system|user|assistant", "content": "..."}]`, non-empty, with string content.

`hellm://models` returns `{"object": "list", "models": [{"id", "name", "upstream_id"}]}`, or `{"error": ..., "models": []}`.

`hellm mcp --print-config` prints `{"mcpServers": {"hellmholtz": {"command": "hellm", "args": ["mcp", ...]}}}`.

```mermaid
flowchart LR
    C["MCP client"] --> S["server.py (MCPServer)"]
    S --> T["HellmTools"]
    T --> H["client.chat"]
    T --> B["providers.blablador.list_models"]
    T --> D["diagnostics"]
```

## Invariants and error behaviour

- Model order: argument, server `--model`, `HELLM_MCP_MODEL`, first configured default model, `blablador:alias-large`.
- `ask_external`, `chat_external`, `check_model`, `list_models` and `models_json` turn exceptions into returned text or an error object; they do not raise to the client.
- `run_doctor` has no surrounding `try` in `tools.py`.
- An empty prompt or invalid `messages` returns a string starting `Error:` without a model call.
- With `stdio`, the start banner goes to stderr so stdout carries only the protocol.
- A missing `mcp` package raises `RuntimeError` with an install hint; the CLI exits 1.
- Importing `hellmholtz.mcp` does not require `mcp`; `create_server` and `run_server` are loaded lazily.
- No authentication on the HTTP transport; it binds to `127.0.0.1` by default.
- Model calls go through `client.chat`: no fallback, only the OpenAI SDK default retries (see [client.md](client.md)); the tools set no timeout.

## Limits and measured figures

| Figure | Value | Source |
| --- | --- | --- |
| HTTP port | 8765 | `mcp/server.py` |
| `run_doctor` network timeout | 5.0 s | `mcp/tools.py` |

Latency and concurrency: not measured.

## Tests

| File | Checks |
| --- | --- |
| `tests/mcp/test_mcp_server.py` | model resolution, desktop config, each tool with a faked client, resources payload, `run_doctor`, prompt builders |

Not covered by a live client: the HTTP transport was not checked here.

## Known gaps

- `run_server` with `stdio` ignores `host` and `port` (`mcp/server.py:122`).
- `hellm mcp` does not read `HELLM_MCP_TRANSPORT`, `HELLM_MCP_HOST` or `HELLM_MCP_PORT`; only the module entry point does (`cli/mcp.py`, `mcp/__main__.py`).
- `hellm mcp --model` wins over `HELLM_MCP_MODEL`.
- `create_server` logs "default model:" followed by the whole `get_info` text (`mcp/server.py:102`).
- `list_models` and `hellm://models` depend on a live catalogue call; there is no cached fallback in `tools.py`.
