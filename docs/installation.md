# Installation

HeLLMholtz requires Python 3.12, 3.13 or 3.14.

## Basic Installation

To install the core package:

```bash
pip install -e .
```

## With Optional Dependencies

HeLLMholtz has optional dependencies for advanced features:

- **`eval`**: For running LM Evaluation Harness benchmarks.
- **`proxy`**: For running the LiteLLM proxy.
- **`dev`**: For development tools (testing, linting).

To install with specific extras:

```bash
# For evaluation support
pip install -e ".[eval]"

# For proxy support
pip install -e ".[proxy]"

# For MCP server support
pip install -e ".[mcp]"

# For charts and reports
pip install -e ".[reporting]"

# For everything
pip install -e ".[eval,proxy,mcp,reporting]"
```

## Using Poetry

If you are developing HeLLMholtz, you can use Poetry:

```bash
poetry install --extras "eval proxy mcp"
```
