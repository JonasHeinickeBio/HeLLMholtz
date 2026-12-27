# Usage

HeLLMholtz provides both a Python API and a Command-Line Interface (CLI).

## Command-Line Interface (`hellm`)

The `hellm` command is the main entry point.

### Chat

Chat with an LLM directly from the terminal:

```bash
hellm chat --model openai:gpt-4o "Explain quantum computing in one sentence."
```

### JSON Output from a Schema

`--json-schema` reads a JSON Schema file and prints an answer that matches it:

```json
{
  "title": "city",
  "type": "object",
  "properties": {"name": {"type": "string"}, "population": {"type": "integer"}},
  "required": ["name", "population"],
  "additionalProperties": false
}
```

```bash
hellm chat --model openai:gpt-4o --json-schema city.json "Largest city in Germany?"
```

The option cannot be combined with `--fallback`. See
[Structured Output](#structured-output) for the modes and what gets validated.

### Interactive chat

`hellm chat-interactive` keeps a conversation going and stores it:

```bash
hellm chat-interactive --model openai:gpt-4o
hellm chat-interactive --model openai:gpt-4o --session thesis --system "Answer briefly."
```

Options: `--session NAME`, `--system TEXT`, `--temperature` (default `0.7`), `--max-tokens`,
`--plain` and `--no-cache` (skip the [response cache](#response-caching)). Answers are
rendered as Markdown with highlighted code blocks; with `--plain`, or when output is not a
terminal, they are printed as raw text.

**Multi-line input.** End a line with a backslash to continue on the next one, or type a
line containing only `"""`, then your text, then `"""` again. Ctrl-C cancels the current
input or request and keeps the conversation. Ctrl-D on an empty prompt leaves.

**Sessions.** Each session is a JSON file in `$XDG_DATA_HOME/hellmholtz/chats/`
(default `~/.local/share/hellmholtz/chats/`); set `HELLM_CHAT_DIR` to use another
directory. Files are readable by you only and are saved after every answer. Without
`--session` a new one is named after the current time; `--session NAME` resumes it if it
exists. Names may contain letters, digits, `-`, `_` and `.`.

| Command | Effect |
| ------- | ------ |
| `/help` | List the commands |
| `/clear` | Drop the conversation, keep the system message |
| `/save [PATH] [--force]` | Export as Markdown (default `<session>.md` in the current directory); `--force` overwrites |
| `/config` | Show model, temperature, max tokens, session file and message count |
| `/model NAME` | Use another model for the next turns |
| `/system TEXT` | Set or replace the system message |
| `/history` | List the turns, shortened |
| `/sessions` | List stored sessions with date and size |
| `/exit` | Leave |

A message starting with `/` is read as a command. Start it with `//` to send text that
begins with a single `/`.

### Ollama and Fallback

Use a local [Ollama](https://ollama.com) server directly, or as a safety net when a hosted
model is down. No extra dependency is needed; Ollama is served through aisuite.

```bash
hellm ollama status                       # is a local server reachable?
hellm ollama models                       # installed models, as ollama:<name>
hellm ollama chat "Hello" --model llama3.2:3b

# Manage models (names work with or without the ollama: prefix)
hellm ollama pull llama3.2:3b             # download, with progress
hellm ollama show llama3.2:3b             # family, size, quantisation, context length
hellm ollama rm llama3.2:3b               # asks first; --yes skips the question

# Benchmark every installed model; --models adds others to compare against
hellm bench --local --quick
hellm bench --local --models blablador:alias-fast --evaluate-with default

# Try Blablador first; if it fails, answer with a local model
hellm chat --model blablador:alias-fast --fallback ollama "Hello"
# Chain several fallbacks (bare names are Ollama models)
hellm chat --model blablador:alias-fast -f openai:gpt-4o -f llama3.2:3b "Hello"
```

A fallback entry is a `provider:model` id, a bare Ollama name (`llama3.2:3b`), or `ollama`
for "the preferred local model": `HELLM_OLLAMA_MODEL` if set, otherwise the first installed
one. When a fallback answers, the CLI notes which model on stderr.

A bare name without a colon, such as `mistral`, is always an Ollama model. With a colon, a
leading provider prefix always wins (any provider aisuite supports, such as `groq:` or
`mistral:`). A name like `mistral:7b` therefore means the Mistral API; write
`ollama:mistral:7b` to use the local model of that name.

A pull has no overall time limit; it fails if the server sends nothing for 5 minutes.
`bench --local` includes every installed model, embedding models too (they fail the chat
prompts). Each request times out after `HELLM_REQUEST_TIMEOUT` seconds (default 120), so
raise it if a large model is slow to load.

### List Models

List available models from the Blablador API:

```bash
hellm models available
```

### Monitor Models

Monitor model availability and test accessibility:

```bash
# Basic monitoring
hellm models monitor

# Test actual model accessibility
hellm models monitor --test-accessibility
```

### Benchmarking

Run benchmarks across models and prompts. HeLLMholtz supports multiple ways to specify prompts and automatically tracks token usage when available from the API.

**Token Usage Tracking:**

Benchmark results automatically include:
- Input tokens (prompt tokens)
- Output tokens (completion tokens)
- Token usage information when provided by the API
- Estimated tokens when API doesn't provide usage data

#### Using Built-in Prompt Categories

Use predefined prompts organized by category:

```bash
# Use reasoning prompts (default)
hellm bench --models openai:gpt-4o --prompts-category reasoning

# Use all available categories
hellm bench --models openai:gpt-4o --all-prompts

# Available categories: reasoning, coding, creative, knowledge
```

#### Using Custom Prompt Files

Load prompts from external files:

```bash
# Simple text file (one prompt per line)
hellm bench --models openai:gpt-4o --prompts-file prompts.txt

# Structured JSON file with full prompt metadata
hellm bench --models openai:gpt-4o --prompts-file custom_prompts.json
```

**Prompt File Formats:**

- **Text files (.txt)**: Simple format with one prompt per line
- **JSON files (.json)**: Structured format supporting categories, descriptions, and expected outputs

**Example JSON prompts file:**
```json
[
  {
    "id": "custom_reasoning_001",
    "category": "reasoning",
    "messages": [
      {
        "role": "user",
        "content": "If a plane crashes on the border of the US and Canada, where do they bury the survivors?"
      }
    ],
    "description": "Classic lateral thinking puzzle",
    "expected_output": "Answer to riddle"
  }
]
```

#### Using Registry Prompts

`--prompt-ref` adds a prompt from the [prompt registry](#prompt-registry) to a run:

```bash
# Only the registry prompts
hellm bench --models openai:gpt-4o --prompts-dir examples/prompts \
  --prompt-ref explain-term@1 --prompt-var term=entropy --prompt-var audience="a nurse"

# Registry prompts in addition to a category
hellm bench --models openai:gpt-4o --prompts-category reasoning --prompts-dir examples/prompts \
  --prompt-ref explain-term --prompt-var term=entropy --prompt-var audience="a nurse"
```

The option can be repeated. Without `--prompts-file`, `--prompts-category`, `--all-prompts`,
`--quick` or `--hard`, only the referenced prompts run. `--prompt-var` values go to every
referenced prompt that uses the variable; a variable that none of them uses is an error.
The prompt id in the results is `name@version`, also when the reference had no version.
The content hash is printed at the start of the run and is part of the prompt description.
The results file stores neither the hash nor the variable values, so keep the command with
the results if you need to repeat a run.

### Prompt Registry

A registry is a directory with one YAML file per prompt, committed to git with the project
that uses it. The directory is `--dir` (`--prompts-dir` for `hellm bench`), else
`HELLM_PROMPTS_DIR`, else `./prompts`. Two examples are in `examples/prompts/`.

`summarize-abstract.yaml`:

```yaml
name: summarize-abstract # must equal the file name; lowercase letters, digits, - and _
description: Summarise a paper abstract
category: summarization # optional, default "registry"
versions:
  1:
    messages:
      - role: system
        content: You are a careful scientific editor.
      - role: user
        content: "Summarise in {{ sentences }} sentences:\n\n{{ abstract }}"
  2:
    notes: Shorter instruction # optional
    messages:
      - role: user
        content: "Summarise briefly:\n\n{{ abstract }}"
```

**References.** `summarize-abstract` is the highest version, `summarize-abstract@1` is
version 1.

**Templates.** Messages are [Jinja2](https://jinja.palletsprojects.com/) templates,
rendered in a sandbox without HTML escaping. Every variable in the template must be given,
including ones that are only used in an `if` or have a `default` filter, and no others.
Values from the command line are strings. Leading and trailing whitespace of each message
is removed.

**Versions and hashes.** Do not edit a version that has been used; add a new one. The code
cannot enforce this across git history, so every version has a content hash: the first 12
hex digits of the SHA-256 of its unrendered messages as canonical JSON. If the hash of
`name@version` differs from the one you noted, the version was edited.
`hellm bench --resume` matches earlier results by `name@version` and variable values are not
compared, so resume only with unchanged files and variables.

**Commands.**

```bash
hellm prompts list --dir examples/prompts
hellm prompts show summarize-abstract@1 --dir examples/prompts
hellm prompts render explain-term --var term=entropy --var audience="a nurse" \
  --dir examples/prompts          # add --json for machine-readable output
hellm prompts run explain-term --model openai:gpt-4o --var term=entropy \
  --var audience="a nurse" --temperature 0.2 --max-tokens 300 --dir examples/prompts
```

`show` prints the unrendered messages, the variables, the hash and all versions.
`run --no-cache` skips the [response cache](#response-caching).

### Throughput Benchmarking

Measure the throughput (tokens/sec) of a model. Results include both token counts and timing information:

```bash
hellm bench-throughput ollama:llama3.2
```

The throughput benchmark now tracks:
- Input and output token counts
- Whether tokens came from API usage data or estimation
- Tokens per second calculation

### Reporting

Generate a Markdown report from benchmark results:

```bash
hellm report results/benchmark_20241214_120000.json --output report.md
```

### LM Evaluation Harness

Run academic benchmarks (requires `[eval]` extra):

```bash
hellm lm-eval openai:gpt-4o mmlu --limit 10
```

A model written as `provider:model` (`blablador:`, `openai:`, `anthropic:`, `google:`,
`ollama:`) is asked through the package's own client, with the same keys and base URLs as
`hellm chat`. Requests to Blablador are spaced to stay within its rate limits. Such a model
only runs tasks of type `generate_until`; a task that needs token probabilities stops with a
message. Other names, such as `hf`, are passed to lm-eval unchanged.

#### Science tasks

The package ships two tasks and a group that runs both:

| Name | Data | Answer |
| ---- | ---- | ------ |
| `hellm_pubmedqa` | PubMedQA, 1000 expert-labelled biomedical questions | yes, no or maybe |
| `hellm_sciq` | SciQ test split, 1000 science questions | letter A to D |
| `helmholtz_science` | both | unweighted mean of the two scores |

lm-eval's own `pubmedqa` and `sciq` tasks compare log-likelihoods of the answer options,
which chat-completion APIs such as Blablador do not return. These variants ask the model to
write a short answer, extract it with a regular expression and score exact match. Their
scores are therefore not comparable with published log-likelihood results.

```bash
hellm lm-eval blablador:alias-code helmholtz_science --limit 50 --output results/science
```

`--output` writes `results/science.json` and `results/science.md` with one row per task and
the group score. A trailing `.json` or `.md` in the name is dropped first, other dots are kept.

To show the scores in the dashboard, `reports/leaderboard.md` and the generated
[performance page](performance.md), pass the files to the dashboard build and then rebuild the
docs pages:

```bash
python scripts/build_dashboard.py results/benchmark_X.judged.json \
    --science results/science_*.json
python scripts/build_docs.py
```

A new file replaces the stored scores of its own model and task. The scores are kept for later
runs and do not change the benchmark score or rank.

### LiteLLM Proxy

Start a local proxy server that exposes a model through both an
OpenAI-compatible (`POST /v1/chat/completions`) and an Anthropic-compatible
(`POST /v1/messages`) endpoint (requires `[proxy]` extra):

```bash
# Simple proxy
hellm proxy ollama:llama3.2 --port 4000

# Expose a model under an alias and point Claude Code at it
hellm proxy openai:gpt-4o --name claude --claude-code
```

| Flag | Description |
| ---- | ----------- |
| `--port` | Port to listen on (default `4000`) |
| `--host` | Host to bind the proxy to (default `127.0.0.1`) |
| `--name` | Alias to expose the model under |
| `--master-key` | Proxy auth key (or set `LITELLM_MASTER_KEY`) |
| `--config` | Use an existing LiteLLM config file |
| `--claude-code` | Print the Claude Code snippet; auto-generates a master key |
| `--debug` | Run the proxy in debug mode |

See [Claude Code](claude-code.md) for the full guide on using the proxy with
Claude Code.

## Python API

### Chat

```python
from hellmholtz.client import chat

# Simple chat - token usage is logged automatically at debug level
response = chat("openai:gpt-4o", [{"role": "user", "content": "Hello!"}])
print(response)
```

### Structured Output

`chat_structured` returns a validated Pydantic instance, or the parsed JSON if the
schema is a dict.

```python
from pydantic import BaseModel, ConfigDict

from hellmholtz.core.structured import StructuredOutputError, chat_structured


class City(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    population: int


try:
    city = chat_structured(
        "openai:gpt-4o",
        [{"role": "user", "content": "Largest city in Germany?"}],
        City,
        max_tokens=500,
    )
    print(city.name, city.population)
except StructuredOutputError as e:
    print(e, e.raw_text)
```

| `mode` | Request |
| ------ | ------- |
| `auto` (default) | `json_schema`; repeated once in `prompt` mode if the server rejects `response_format` with HTTP 400 or 422 |
| `json_schema` | `response_format` with the schema and `strict: true` |
| `json_object` | `response_format` `json_object`, schema added to the system message |
| `prompt` | schema added to the system message, no `response_format` |

Whether `json_schema` is supported depends on the provider and on the model behind it.
OpenAI's strict mode requires `additionalProperties: false` and every property listed as
required (`extra="forbid"` and no defaults in Pydantic); other schemas are rejected, and
`auto` then uses `prompt` mode. A server that ignores `response_format` never sees the
schema, and Anthropic models do not accept the argument; pass `mode="prompt"` for those.

The answer must be a JSON document, optionally inside a Markdown code fence. An invalid
answer is sent back with the error up to `max_retries` times (default 1), after which
`StructuredOutputError` is raised. An answer cut off by the token limit raises it at once.

Pydantic schemas are validated with `model_validate`. Dict schemas are validated in full
only if the `jsonschema` package is installed (it is not a dependency of HeLLMholtz);
without it, only that the answer is a JSON object with the top-level `required` keys.

### Ollama and Fallback

```python
from hellmholtz.client import chat_with_fallback, chat_with_fallback_detailed, ollama_chat
from hellmholtz.providers import ollama

messages = [{"role": "user", "content": "Hello!"}]

# Primary model, then local Ollama (or HELLM_FALLBACK_MODELS if set)
text = chat_with_fallback("blablador:alias-fast", messages)

# Explicit chain, and find out who answered
result = chat_with_fallback_detailed(
    "blablador:alias-fast", messages, fallbacks=["openai:gpt-4o", "llama3.2:3b"]
)
print(result.model, result.used_fallback, result.attempts)

# Local model only
ollama_chat("Hello!", model="llama3.2:3b")

# Discovery
if ollama.is_available():
    print(ollama.list_models())
```

Any exception from a model moves on to the next one. If every model fails,
`FallbackError` is raised with the per-model errors in `.attempts`.

### Response Caching

`chat()` can store answers in a SQLite file and return the stored text when the
same request is made again. It is off by default.

| Variable | Description | Default |
|----------|-------------|---------|
| `HELLM_CACHE` | `1`, `true`, `yes` or `on` enables the cache | off |
| `HELLM_CACHE_TTL` | Lifetime of an entry in seconds; `0` means no expiry | `86400` |
| `HELLM_CACHE_MAX_ENTRIES` | Above this number the oldest entries are removed | `10000` |
| `HELLM_CACHE_DIR` | Directory of the cache file | `$XDG_CACHE_HOME/hellmholtz`, else `~/.cache/hellmholtz` |

A value that is not a valid number raises `ValueError`.

```python
chat("blablador:alias-fast", messages, cache=True)   # use it even if HELLM_CACHE is unset
chat("blablador:alias-fast", messages, cache=False)  # skip it for this call
```

```bash
hellm chat --model blablador:alias-fast --no-cache "Hello"
hellm cache stats
hellm cache clear
```

Two requests match when the model, the messages and the arguments such as
`temperature` or `max_tokens` are identical; `timeout` is ignored. While an entry
is cached, a model called with temperature above 0 keeps giving that one answer.
The endpoint URL is not part of the key, so run `hellm cache clear` after
pointing a model name at another server. The answers are stored unencrypted.

`chat()`, `chat_with_fallback*()`, `ollama_chat()`, `hellm chat` and the MCP chat
tools use the cache. These are never cached: `chat_raw()` (used by the
benchmark), availability checks and monitoring, the anonymizer (its responses
contain the original personal data), failed calls, empty answers, and calls with
arguments that cannot be written as JSON.

Semantic caching, which would also match similar but not identical requests, is
not implemented.

### Token Limits

Check token limits for models:

```python
from hellmholtz.providers.blablador_config import get_token_limit, get_model_by_name

# Get token limit
limit = get_token_limit("Ministral-3-14B-Instruct-2512")
print(f"Max tokens: {limit}")  # Output: Max tokens: 131072

# Get full model info
model = get_model_by_name("Qwen3 235")
if model:
    print(f"Model: {model.name}")
    print(f"Context: {model.max_context_tokens} tokens")
```

### Benchmarking

```python
from hellmholtz.benchmark import run_throughput_benchmark

stats = run_throughput_benchmark("ollama:llama3.2")
print(f"Tokens/sec: {stats['tokens_per_sec']}")
```
