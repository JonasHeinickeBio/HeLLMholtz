# Configuration

HeLLMholtz supports both project-level and user-level configuration.

## Project-Level Configuration (`.env`)

The project `.env` is looked for in the directory you run `hellm` in, then in its parents. The search
stops at the first directory that contains `.git` or `pyproject.toml`, and at your home directory. A
directory outside your home with neither marker is searched up to the filesystem root. Only the first
`.env` found is read.

Set `HELLM_ENV_FILE` to the path of a file to read that file instead of searching. An empty value
leaves the search on.

`hellm doctor` prints the path of each `.env` file that was read.

The project file can set any variable, including the API address, and it wins over your shell and
your user file. Check the `.env` of a directory you did not write before running `hellm` in it.

Create a `.env` file in your project directory:

```bash
cp .env.example .env
```

Configure your API keys:

```bash
# OpenAI
OPENAI_API_KEY=your_openai_key

# Anthropic
ANTHROPIC_API_KEY=your_anthropic_key

# Google
GOOGLE_API_KEY=your_google_key

# Helmholtz Blablador
BLABLADOR_API_KEY=your_blablador_key
BLABLADOR_API_BASE=https://api.blablador.fz-juelich.de/v1

# Optional: Default models
AISUITE_DEFAULT_MODELS="openai:gpt-4o,anthropic:claude-3-haiku"

# Optional: local Ollama (defaults to http://localhost:11434)
OLLAMA_API_URL=http://localhost:11434
# Preferred local model for the "ollama" fallback (default: first installed)
HELLM_OLLAMA_MODEL=llama3.2:3b
# Comma-separated chat fallback chain (default: local Ollama)
HELLM_FALLBACK_MODELS=ollama
# Longest total wait of one chat() call on rate limits and restarts (0: no retries)
HELLM_MAX_RETRY_WAIT=30
```

## User-Level Configuration (Recommended)

For persistent configuration across all projects (especially useful for `pipx` installations), use the `hellm setup setup` command:

### Quick Setup

```bash
# Configure once (works globally for all projects)
hellm setup setup --api-key "your-blablador-key" \
                  --base-url "https://api.blablador.fz-juelich.de/v1" \
                  --default-models "meta-llama/Meta-Llama-3.1-8B-Instruct,gpt-4"
```

### Manual Setup

The configuration is stored in: `~/.config/hellmholtz/.env`

Create the directory and file:

```bash
mkdir -p ~/.config/hellmholtz
cat > ~/.config/hellmholtz/.env << EOF
BLABLADOR_API_KEY="your-blablador-api-key"
BLABLADOR_API_BASE="https://api.blablador.fz-juelich.de/v1"
AISUITE_DEFAULT_MODELS="meta-llama/Meta-Llama-3.1-8B-Instruct,gpt-4"
HELMHOLTZ_TIMEOUT_SECONDS=30.0
EOF
```

### CLI Configuration Options

| Option | Description |
|--------|-------------|
| `--api-key <key>` | Set Blablador API key |
| `--base-url <url>` | Set Blablador Base URL |
| `--default-models <list>` | Set default models (comma-separated) |
| `--show` | Show current configuration |

### Configuration Precedence

For each variable the first of these that sets it wins:

1. **Project `.env`** (highest priority)
2. **Environment variables** of the shell
3. **User config** (`~/.config/hellmholtz/.env`)
4. **Defaults** in the code

Empty values: an empty entry in the project `.env` does not replace a shell variable that has a
value, but it does hide the value from the user config. A shell variable that is set but empty also
hides the user config value.

## Configuration Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `BLABLADOR_API_KEY` | Your Blablador API key | Yes (for Blablador models) |
| `BLABLADOR_API_BASE` | Base URL for the API (default `https://api.blablador.fz-juelich.de/v1`) | No |
| `AISUITE_DEFAULT_MODELS` | Comma-separated list of default models | No |
| `HELMHOLTZ_TIMEOUT_SECONDS` | API request timeout in seconds | No (default: 30.0) |
| `HELLM_CACHE` and `HELLM_CACHE_*` | Response cache, see [Response Caching](usage.md#response-caching) | No (default: off) |
| `HELLM_USAGE_LOG` | JSONL file for the [usage log](monitoring.md#usage-log) | No (default: off) |
| `OPENAI_API_KEY` | OpenAI API key | No |
| `ANTHROPIC_API_KEY` | Anthropic API key | No |
| `GOOGLE_API_KEY` | Google API key | No |
| `HELLM_ENV_FILE` | Path of the project `.env`; replaces the search | No |

## Verifying Configuration

After setup, verify your configuration:

```bash
# Show current configuration
hellm setup setup --show

# Test the CLI
hellm models available
```

## Troubleshooting

### "Blablador API key and Base URL must be set"

1. Verify the config file exists: `ls -la ~/.config/hellmholtz/.env`
2. Check file contents: `cat ~/.config/hellmholtz/.env`
3. Ensure API key and base URL are set (not commented out)

### Environment variables not loading

Make sure your shell is loading the environment. Add to your `~/.zshrc`:

```bash
# Load hellmholtz user configuration
if [[ -f "$HOME/.config/hellmholtz/.env" ]]; then
    export $(grep -v '^#' "$HOME/.config/hellmholtz/.env" | xargs)
fi
```

## Example: Complete Setup

```bash
# 1. Navigate to your project
cd ~/projects/my-project

# 2. Run setup (one-time)
hellm setup setup --api-key "sk-blablador-xyz" \
                  --base-url "https://api.blablador.fz-juelich.de/v1" \
                  --default-models "meta-llama/Meta-Llama-3.1-8B-Instruct,gpt-4"

# 3. Verify configuration
hellm setup setup --show

# 4. Test models list (should work without needing .env in project)
hellm models available
```
