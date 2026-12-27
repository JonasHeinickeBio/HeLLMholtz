Status: as built on main (d1a07f7), taken from the code.

# Core

## Purpose

Shared pieces under `src/hellmholtz/core/`: environment settings, logging helpers, the prompt data model and loader, a small Blablador model manager and exporters that write tool configuration files.

## Public interface

`hellmholtz.core` re-exports `Message`, `Prompt`, `BlabladorManager`, `Model`, `ModelConfig` and the eleven exporter classes.

### `src/hellmholtz/core/config.py`

```python
USER_CONFIG_DIR = Path.home() / ".config" / "hellmholtz"
USER_CONFIG_FILE = USER_CONFIG_DIR / ".env"

@dataclass
class Settings:
    default_models: list[str] = field(default_factory=list)
    blablador_api_key: str | None = None
    blablador_base_url: str | None = None
    systemone_endpoint: str | None = None
    timeout_seconds: float = 30.0
    ollama_base_url: str | None = None
    ollama_model: str | None = None
    fallback_models: list[str] = field(default_factory=list)
    openai_api_key: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    anthropic_api_key: str | None = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    google_api_key: str | None = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY"))

def get_settings() -> Settings
```

| Settings field | Environment key | Default |
| --- | --- | --- |
| `default_models` | `AISUITE_DEFAULT_MODELS` | empty list |
| `blablador_api_key` | `BLABLADOR_API_KEY` | secret, no default |
| `blablador_base_url` | `BLABLADOR_API_BASE` | `https://api.blablador.fz-juelich.de/v1` |
| `systemone_endpoint` | `SYSTEMONE_ENDPOINT` | `None` |
| `timeout_seconds` | `HELMHOLTZ_TIMEOUT_SECONDS` | `30.0` (also on a non-number) |
| `ollama_base_url` | `OLLAMA_API_URL` | `None` |
| `ollama_model` | `HELLM_OLLAMA_MODEL` | `None` |
| `fallback_models` | `HELLM_FALLBACK_MODELS` | empty list |
| `openai_api_key`, `anthropic_api_key`, `google_api_key` | same name in upper case | secret, no default |

### `src/hellmholtz/core/logging_utils.py`

```python
@contextmanager
def failures_handled_downstream() -> Iterator[None]
def log_failure(logger: logging.Logger, message: str) -> None
def short(error: object, limit: int = 160) -> str
```

### `src/hellmholtz/core/prompts.py`

```python
class Message(BaseModel):
    role: str = Field(..., description="Message role (system, user, assistant)")
    content: str = Field(min_length=1, description="Message content")
    name: str | None = Field(None, description="Optional name for the message")

class Prompt(BaseModel):
    @property
    def user_message(self) -> str
    @property
    def system_message(self) -> str | None
    def to_openai_format(self) -> list[dict[str, Any]]
    def to_dict(self) -> dict[str, Any]
    def to_json(self, indent: int = 2) -> str
    def to_yaml(self) -> str
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Prompt"
    @classmethod
    def from_json(cls, json_str: str) -> "Prompt"
    @classmethod
    def from_yaml(cls, yaml_str: str) -> "Prompt"

def load_prompts(file_path: str | Path, category: str | None = None, file_format: str | None = None) -> list["Prompt"]
```

### `src/hellmholtz/core/model_manager.py`

```python
@dataclass
class Model:
    id: str
    name: str
    description: str = ""
    context_length: int | None = None
    max_output_tokens: int | None = None
    provider: str = ""
    pricing: dict[str, float] = field(default_factory=dict)
    def to_dict(self) -> dict[str, Any]

@dataclass
class ModelConfig:
    name: str
    provider: str = "blablador"
    model: str = ""
    api_base: str = ""
    api_key: str = ""
    context_length: int | None = None
    max_tokens: int | None = None
    roles: list[str] = field(default_factory=lambda: ["chat"])
    def to_dict(self) -> dict[str, Any]

class BlabladorManager:
    def __init__(self, api_base: str | None = None, api_key: str | None = None)
    def fetch_models(self, use_cache: bool = True) -> list[Model]
    def search_models(self, query: str) -> list[Model]
    def get_model(self, model_id: str) -> Model | None
    def create_model_config(self, model: Model, api_key: str | None = None, roles: list[str] | None = None) -> ModelConfig
```

### `src/hellmholtz/core/exporters.py`

```python
class ConfigExporter(ABC):
    @property
    def tool_name(self) -> str
    @property
    def config_path(self) -> Path
    def export(self, models: list[ModelConfig], output_path: Path | None = None, merge: bool = True) -> Path

def get_exporter(tool_name: str) -> ConfigExporter
def list_exporters() -> list[str]
```

## Inputs and outputs

### `.env` loading (on import of `core/config.py`)

1. `~/.config/hellmholtz/.env` is loaded without overriding the environment.
2. The first `.env` found walking up from the package directory (the repo root in a source checkout), not from the working directory, is then loaded with `override=True`, so it replaces both the user file and real environment variables.
3. A variable that was non-empty before and is now empty gets its earlier value back.

### Prompt fields

| Field | Type | Default | Validation |
| --- | --- | --- | --- |
| `id` | `str` | required | non-blank, stripped |
| `category` | `str` | required | non-blank, stripped |
| `messages` | `list[Message]` | required | at least one with role `user` |
| `description`, `expected_output`, `reference` | `str \| None` | `None` | none |
| `rubric` | `list[str]` | `[]` | none |
| `checks` | `list[dict]` | `[]` | `weight` finite and not negative |
| `difficulty` | `int` | `2` | 1 to 3 |
| `quick` | `bool` | `False` | none |

Message `role` is `system`, `user` or `assistant`; `content` must not be blank and is stripped; a blank `name` becomes `None`.

`load_prompts` reads `.json` (one object or a list; `category` filters) or `.txt`/`.md` (one prompt per non-blank line, ids `prompt_000`..., category `custom` unless given).

### Exporter output files (default paths)

| `get_exporter` name | Path | Written content |
| --- | --- | --- |
| `opencode` | `~/.config/opencode/opencode.json` | `provider.blablador` with `options.baseURL`, `options.apiKey`, `models` |
| `claude-code` | `~/.claude/settings.json` | `env.ANTHROPIC_BASE_URL`, `env.ANTHROPIC_API_KEY`; `model` if one model |
| `continue` | `~/.continue/config.yaml` | `name`, `version`, `schema`, `models` (list replaced) |
| `aider` | `~/.aider.conf.yml` | `model`, `openai-api-key`, `openai-api-base`, `alias`, `weak-model` |
| `cursor` | `~/.cursor/.env` | `OPENAI_API_KEY`, `OPENAI_BASE_URL` |
| `generic-openai` | `~/.config/hellmholtz/openai-compatible.json` | `api_base`, `api_key`, `models` |
| `hermes` | `~/.hermes/config.json` | `provider`, `base_url`, `api_key`, `model`, `display_name`, `models` |
| `jan` | `~/.config/jan/models/blablador.json` | `id`, `type`, `name`, `base_url`, `api_key`, `models` |
| `langchain` | `~/.config/hellmholtz/langchain.env` | `OPENAI_API_KEY`, `OPENAI_API_BASE`, a comment with the model |
| `gpt4all` | `~/.config/hellmholtz/gpt4all-reference.json` | reference values and manual setup steps |
| `pi` | `~/.pi/agent/models.json` | `providers.blablador` |

Every exporter writes the API key into its file in clear text; `gpt4all` also repeats it in `setup_instructions.step_3`.

`BlabladorManager` caches the model list in `~/.cache/hellmholtz/models.json` as `{"api_base", "models"}`.

```mermaid
classDiagram
    ConfigExporter <|-- OpenCodeExporter
    ConfigExporter <|-- ClaudeCodeExporter
    ConfigExporter <|-- ContinueExporter
    ConfigExporter <|-- AiderExporter
    ConfigExporter <|-- CursorExporter
    ConfigExporter <|-- GenericOpenAIExporter
    ConfigExporter <|-- HermesAgentExporter
    ConfigExporter <|-- JanAIExporter
    ConfigExporter <|-- LangChainExporter
    ConfigExporter <|-- GPT4AllExporter
    ConfigExporter <|-- PiAgentExporter
    BlabladorManager --> Model
    BlabladorManager --> ModelConfig
    ConfigExporter ..> ModelConfig
    Prompt *-- Message
```

## Invariants and error behaviour

- `load_prompts` raises `FileNotFoundError` for a missing file and `ValueError` for an unknown extension, format or invalid JSON. Field errors surface as pydantic validation errors.
- `to_yaml` and `from_yaml` raise `ImportError` without PyYAML.
- `get_exporter` raises `ValueError` for an unknown name.
- With `merge=True` an exporter reads the existing file first. A JSON or YAML file that cannot be parsed is treated as absent, so it is overwritten.
- `BlabladorManager.fetch_models` catches `requests.RequestException`, prints it and returns the previous list (empty at start), including on 401, 429 and 5xx. Request timeout 10 s. A cache file is used, with no expiry, when its `api_base` matches.
- `log_failure` logs at ERROR, or DEBUG inside `failures_handled_downstream()`; the flag is a `ContextVar`.

## Limits and measured figures

| Figure | Value | Source |
| --- | --- | --- |
| Model list request timeout | 10 s | `src/hellmholtz/core/model_manager.py` |
| OpenCode fallback limits | context 98304, output 32768 | `src/hellmholtz/core/exporters.py` |
| Continue fallback `maxTokens` | 4096 | `src/hellmholtz/core/exporters.py` |
| `short` default length | 160 | `src/hellmholtz/core/logging_utils.py` |

Performance: not measured.

## Tests

| File | Checks |
| --- | --- |
| `tests/core/test_config.py` | settings parsing, user config loading, Ollama settings |
| `tests/core/test_logging_utils.py` | log levels and `short` |
| `tests/core/test_prompts_core.py` | `Message`, `Prompt`, serialisation, `load_prompts` |
| `tests/core/test_prompts.py` | prompt file loading |
| `tests/benchmark/test_exporters.py` | every exporter, merge, registry |
| `tests/benchmark/test_model_manager_core.py` | `Model`, `ModelConfig`, `BlabladorManager` |

`tests/core/test_client*.py` belong to [client.md](client.md), `tests/core/test_diagnostics.py` to [monitoring.md](monitoring.md).

## Known gaps

- The `.env` found from the package directory (the working directory only in interactive sessions, under a debugger or when frozen) overrides variables exported in the shell, although the comment at `config.py:16` says real environment variables take precedence; only empty replacements are undone.
- `BlabladorManager` ignores `BLABLADOR_API_BASE`: without `api_base` it uses the built-in default (`model_manager.py:79`).
- The model cache never expires (`model_manager.py:96`).
- `HermesAgentExporter` and the others take base URL and key from the first model only; `ContinueExporter` is the exception and writes `apiBase` and `apiKey` per model.
- `ClaudeCodeExporter` writes the model's OpenAI base URL into `ANTHROPIC_BASE_URL` (`exporters.py:192`), while `anthropic_base_url()` says the Anthropic base has no `/v1`.
- `ContinueExporter` replaces the whole `models` list even with `merge=True` (`exporters.py:214`).
- `Prompt.reference` and `rubric` are only used by the judge; `load_prompts` text mode sets none of them (`prompts.py:175`).
