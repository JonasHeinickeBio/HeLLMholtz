# Connections for desktop apps and Claude Code

Status: to build. Nothing here exists on main, except the MCP server, the LiteLLM proxy and the parts of `docs/connect-your-client.md` for Jan, Cherry Studio over MCP, Claude Desktop and Claude Code. The proxy does not reach Blablador models today, see T44.

Tasks: T37, T38, T44. Issue: #40.

## Purpose

#40 asks for a documented and checked way to use Blablador models in each client that the project supports.

## Public interface

### T37 Client sections

Issue: #92

`docs/connect-your-client.md` gets one section per client chosen in D10. #40 names Cherry Studio, Chatbox, Msty, LibreChat, Open WebUI, Jan and LM Studio, plus Claude Code and Claude Desktop. Every section has the same parts:

1. what is needed (app version, key, `hellm proxy` or `hellm mcp` running)
2. settings: address, key as a placeholder, model name
3. a file or snippet to copy, if the app has a configuration file
4. a check: what to type and what to expect
5. known limits
6. "Checked with VERSION on DATE", filled in by T38

No new command. The existing ones are `hellm mcp --print-config`, `hellm proxy --print-claude-settings` and `hellm doctor`.

### T38 Checks with real apps

Issue: #40

The owner follows each section on a real installation and fills in part 6.

### T44 Proxy to Blablador

Issue: #97

`hellm proxy blablador:NAME` keeps its options. In `integrations/litellm.py`:

```python
def build_proxy_config(model: str, model_name: str, master_key: str | None = None) -> str: ...
```

`model` may be a list separated by commas. A `blablador:` entry becomes an OpenAI-compatible one:

```yaml
model_list:
  - model_name: alias-fast
    litellm_params:
      model: openai/alias-fast
      api_base: https://api.blablador.fz-juelich.de/v1
      api_key: os.environ/BLABLADOR_API_KEY
```

The address comes from `BLABLADOR_API_BASE` in the settings. A generated config is always used when an entry starts with `blablador:`, also without `--name` and `--master-key`. Without `--name` such a model gets its bare name. `--name` with more than one model is an error.

## Inputs and outputs

The page starts with a table: client, path (direct, proxy, MCP), checked on.

## Invariants and error behaviour

- The generated proxy config never contains the Blablador key, only the reference to the variable. The `litellm` process inherits the variable.
- `hellm proxy blablador:NAME` without a key ends with exit code 1 and names the variable.
- `openai:`, `anthropic:`, `google:` and `ollama:` names are passed on as today.
- Snippets contain `YOUR_KEY` as a placeholder and never a real key.
- Addresses and model names are those of the registry and of `docs/blablador-api.md`.
- The MCP section says that the HTTP transport has no login, that it listens on `127.0.0.1`, and that it must not be opened to a network. If D10 wants network use, a login is a new task.
- A client that was not checked says "not checked yet". The page never claims more.
- LM Studio serves models itself. If it cannot use another server, the section says so.

## Limits

None.

## Tests to write

A test in `tests/` that reads the page and checks that the JSON and YAML snippets can be parsed, that no snippet contains a key pattern, and that every `hellm` command on the page exists in the Typer app.

T44, in `tests/integrations/test_proxy_claude_code.py`: `test_blablador_config`, `test_two_models`, `test_no_key_in_config`, `test_missing_key`, `test_other_providers_unchanged`. They check the generated text and need no `proxy` extra.

## Acceptance criteria

1. Each client from D10 has a section with the six parts.
2. The snippet test passes.
3. T38, desktop app: every section has a version and a date, or #40 names the client as descoped.
4. T44: `build_proxy_config("blablador:alias-fast,blablador:alias-large", ...)` gives two entries with `openai/` models and the Blablador address, and the text does not contain the key.
5. T44: every `hellm proxy` command in `docs/connect-your-client.md` and `examples/one-api/README.md` gives a config with the Blablador address and without the key.
6. T38, desktop app: Claude Desktop answers a question through `ask_external`. The pull request has a screenshot without a key.

## Non-goals

Installing the apps, a gateway of its own in the package, a login for the MCP server.

## Open questions

- D10: which clients, LiteLLM proxy or Anthropic's gateway protocol for Claude Code, network use of the MCP server.
