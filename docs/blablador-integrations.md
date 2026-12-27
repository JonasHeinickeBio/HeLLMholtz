# Blablador Integrations Guide

This guide covers how to connect [Helmholtz Blablador](https://blablador.fz-juelich.de) to various AI coding tools and frameworks. All tools are open-source and work with Blablador's private models.

Not sure which route fits your tool? See [Connect Your Client](connect-your-client.md) for the decision guide, or run `hellm doctor` to diagnose connectivity.

## Quick Setup

Use `hellm setup setup` for one-time configuration:

```bash
# Set your API key once
hellm setup setup --api-key YOUR_TOKEN

# Export config to any supported tool
hellm manager export opencode
hellm manager export hermes
hellm manager export continue
# ... etc
```

List all supported tools:

```bash
hellm manager tools
```

---

## Supported Tools

### 1. OpenCode

**Type:** CLI AI coding assistant (like Claude Code, but open-source and private)

**Config location:** `~/.config/opencode/opencode.json`

**Setup:**
1. Install OpenCode from [opencode.ai](https://opencode.ai)
2. Run it once to generate config files, then close
3. Export config:

```bash
hellm manager export opencode
```

**Or manually add to `~/.config/opencode/opencode.json`:**

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugin": ["@tarquinen/opencode-dcp@latest"],
  "model": "blablador/alias-fast",
  "small_model": "blablador/alias-fast",
  "compaction": {
    "auto": true,
    "prune": true,
    "reserved": 10000
  },
  "provider": {
    "blablador": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Blablador",
      "options": {
        "baseURL": "https://api.blablador.fz-juelich.de/v1",
        "apiKey": "YOUR_BLABLADOR_API_KEY_HERE"
      },
      "models": {
        "alias-code": {
          "name": "Blablador Code (alias-code)",
          "limit": { "context": 98304, "output": 32768 }
        },
        "alias-huge": {
          "name": "Blablador Minimax (alias-huge)",
          "limit": { "context": 98304, "output": 32768 }
        },
        "alias-fast": {
          "name": "Blablador Fast (alias-fast)",
          "limit": { "context": 98304, "output": 32768 }
        },
        "alias-large": {
          "name": "Blablador Large (alias-large)",
          "limit": { "context": 98304, "output": 32768 }
        }
      }
    }
  }
}
```

---

### 2. Hermes Agent

**Type:** Full-featured CLI AI agent with memory, skills, and subagent delegation

**Config location:** `~/.hermes/config.json`

**Setup:**
1. Install Hermes from [hermes-agent.nousresearch.com](https://hermes-agent.nousresearch.com)
2. During setup, choose "Custom Endpoint" and enter:
   - Base URL: `https://api.blablador.fz-juelich.de/v1`
   - API Key: your Blablador token
   - Model alias: `alias-code`
3. Export config:

```bash
hellm manager export hermes
```

**Optional:** Set up web search skill by pasting in chat:
```
Add a new skill for web search. It will use the searxng search engine with the following URL: https://search.blablador.fz-juelich.de - and this will be your MAIN AND ONLY web search.
```

---

### 3. Continue.dev (VSCode / Sublime Text)

**Type:** AI code assistant extension for VSCode and Sublime Text

**Config location:** `~/.continue/config.yaml`

**Setup:**
1. Install the Continue.dev extension in VSCode
2. Click the Continue icon → Gear → Open Config file
3. Export config:

```bash
hellm manager export continue
```

**Or manually fill `config.yaml`:**

```yaml
name: Blablador Helmholtz
version: 1.0.0
schema: v1
models:
  - name: Blablador
    provider: openai
    model: AUTODETECT
    apiKey: YOUR_BLABLADOR_TOKEN
    apiBase: https://api.blablador.fz-juelich.de/v1
context:
  - provider: code
  - provider: docs
  - provider: diff
  - provider: terminal
  - provider: problems
  - provider: folder
  - provider: codebase
```

---

### 4. Jan.AI

**Type:** Private desktop AI assistant with local + cloud model support

**Config location:** Jan UI (Settings → Model Providers)

**Setup:**
1. Download [Jan.AI](https://jan.ai)
2. Open Settings → Model Providers → Add Provider
3. Enter:
   - Name: `Blablador`
   - Base URL: `https://api.blablador.fz-juelich.de/v1`
   - API Key: your Blablador token
4. Click "Refresh" to load models
5. Or export config:

```bash
hellm manager export jan
```

---

### 5. LangChain

**Type:** Python framework for RAG and document-based Q&A

**Config:** Environment variables

**Setup:**
```bash
# Create environment
uv venv langchain
source langchain/bin/activate
uv pip install langchain_openai langchain_community langchain chromadb
```

**Export env vars:**
```bash
hellm manager export langchain
source ~/.config/hellmholtz/langchain.env
```

**Or set manually:**
```python
import os
os.environ["OPENAI_API_KEY"] = "YOUR_BLABLADOR_TOKEN"
os.environ["OPENAI_API_BASE"] = "https://api.blablador.fz-juelich.de/v1"
```

**Example RAG script:**
```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_classic.indexes import VectorstoreIndexCreator

embedding = OpenAIEmbeddings(model="text-embedding-ada-002")
loader = TextLoader("your_document.txt")
index = VectorstoreIndexCreator(embedding=embedding).from_loaders([loader])
llm = ChatOpenAI(model="alias-fast")

answer = index.query("Your question here", llm=llm)
print(answer)
```

---

### 6. GPT4All

**Type:** Private local chatbot with document support (LocalDocs)

**Config:** GUI setup (reference config available)

**Setup:**
1. Download [GPT4All](https://www.nomic.ai/gpt4all)
2. Go to Models → Add Model → OpenAI Compatible
3. Enter:
   - API Key: your Blablador token
   - Base URL: `https://api.blablador.fz-juelich.de/v1`
   - Model Name: `alias-fast`
4. Or export reference config:

```bash
hellm manager export gpt4all
cat ~/.config/hellmholtz/gpt4all-reference.json
```

**Tip:** Use the LocalDocs feature to chat with your PDF files privately.

---

### 7. Pi Agent

**Type:** Minimal terminal coding harness

**Config location:** `~/.pi/agent/models.json`

**Setup:**
1. Install Pi from [pi.dev](https://pi.dev/)
2. Edit `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "blablador": {
      "baseUrl": "https://api.blablador.fz-juelich.de/v1",
      "api": "openai-completions",
      "apiKey": "YOUR_BLABLADOR_API_TOKEN",
      "models": [
        { "id": "alias-code" },
        { "id": "alias-huge" },
        { "id": "alias-fast" },
        { "id": "alias-large" }
      ]
    }
  }
}
```

3. Or export config:

```bash
hellm manager export pi
```

4. Start Pi and use `/model` to select Blablador models

**Extend Pi:** Install packages like `pi-web-access` for web browsing:
```bash
pi install npm:pi-web-access
```

---

### 8. Aider

**Type:** AI pair programming in your terminal

**Config location:** `~/.aider.conf.yml`

**Setup:**
```bash
hellm manager export aider
```

**Or manually create `~/.aider.conf.yml`:**
```yaml
model: openai/alias-code
openai-api-key: YOUR_BLABLADOR_TOKEN
openai-api-base: https://api.blablador.fz-juelich.de/v1
```

---

### 9. Cursor

**Type:** AI-first code editor

**Config location:** `~/.cursor/.env`

**Setup:**
```bash
hellm manager export cursor
```

**Or manually set in `~/.cursor/.env`:**
```
OPENAI_API_KEY=YOUR_BLABLADOR_TOKEN
OPENAI_BASE_URL=https://api.blablador.fz-juelich.de/v1
```

---

### 10. MCP Clients (Claude Desktop, Claude Code, Cherry Studio, ...)

**Type:** Model Context Protocol server shipped with HeLLMholtz

**Install the extra:**
```bash
pip install "hellmholtz[mcp]"        # or: poetry install --extras mcp
```

**Setup:**
```bash
# Print a ready-to-paste Claude Desktop config (uses your default model):
hellm mcp --print-config

# Or with an explicit default model:
hellm mcp --print-config --model blablador:alias-large
```

Paste the output into Claude Desktop's `claude_desktop_config.json`
(Settings > Developer > Edit Config), then restart Claude Desktop.

The server exposes six tools, two resources and three prompts:

| Tool | Purpose |
|------|---------|
| `ask_external` | Offload a single heavy task (summarize, draft, translate) to Blablador |
| `chat_external` | Continue a full conversation (JSON message array) on Blablador |
| `check_model` | Check whether a model is available at the configured endpoint |
| `run_doctor` | Run connectivity diagnostics (endpoint, auth, models, optional chat round-trip) |
| `list_models` | List usable `blablador:...` model identifiers |
| `get_info` | Show server default model and endpoint status |

| Resource | Purpose |
|----------|---------|
| `hellm://info` | Server status text: default model and endpoint state |
| `hellm://models` | Catalog of model identifiers served by the endpoint (JSON) |

| Prompt | Purpose |
|--------|---------|
| `summarize` | Summarize a text (optional style/audience hint) |
| `translate` | Translate a text into a target language |
| `explain` | Explain a text in plain language (optional audience) |

**Manual run / other options:**
```bash
hellm mcp --model blablador:alias-large              # stdio (Claude Desktop)
hellm mcp --transport streamable-http --port 8765    # HTTP for remote clients
HELLM_MCP_MODEL=blablador:alias-code hellm mcp       # env-var default model
python -m hellmholtz.mcp                             # from a source checkout
```

Blablador credentials (`BLABLADOR_API_KEY`, `BLABLADOR_API_BASE`) are read
from the same environment/`.env` files as the rest of the CLI.

---

## Available Blablador Models

| Alias | Description | Context | Max Output |
|-------|-------------|---------|------------|
| `alias-fast` | GPT-OSS-120B, high throughput, tool calling | 131,072 | - |
| `alias-code` | Qwen3.8-27B-FP8, coding and agents, multimodal | 262,144 | - |
| `alias-large` | Qwen3.8-Flash-Next (NVFP4), accuracy/speed balance | 262,144 | - |
| `alias-huge` | MiMo-V2.6-Pro-RL, highest quality, slowest | 1,048,576 | - |
| `alias-embeddings` | Qwen3-Embedding-8B (`/v1/embeddings`) | 8,192 | - |

Models change every few months, the stable aliases above do not. Use an alias rather than a
descriptive name: rate limits are looked up on the exact model string (see
[Blablador API](blablador-api.md#rate-limits)). The live list is `GET /v1/models`; this
repository mirrors it in [Available Models](models.md) and refreshes it with `hellm models sync`.

## Getting Your Blablador Token

1. Open the [Token Generator](https://token.blablador.fz-juelich.de) and click **Login with JSC**
   (the first sign-in creates your account).
2. Enter a name that says where the key is used (for example `laptop scripts` or `CI pipeline`),
   pick an expiry (at most 365 days) and click **Create Token**.
3. Copy the key (`blablador-` plus 64 hex characters) immediately: only a keyed hash is stored.
   Lost keys can be rotated, expired ones renewed.
4. Use it as `BLABLADOR_API_KEY` in any tool above.

The native Blablador apps and `bla` fetch a key for you through an "Approve" page, so nothing needs
copying. Old Helmholtz Codebase personal access tokens (scope `read_user`) keep working until
October 2027; see [Blablador API](blablador-api.md) for the limits and error codes.

## Need Help?

- [Blablador API Access Guide](https://sdlaml.pages.jsc.fz-juelich.de/ai/guides/blablador_api_access/)
- [AI@JSC Documentation](https://sdlaml.pages.jsc.fz-juelich.de/)
