Status: as built on main (d1a07f7), taken from the code.

# Client and providers

## Purpose

Python entry point for chat requests. It routes `provider:model` strings through aisuite, adds a Blablador provider, a fallback chain ending at a local Ollama server, the System-One decision endpoint and a registry of known Blablador models.

## Public interface

### `src/hellmholtz/client.py`

```python
class ClientManager:
    @classmethod
    def get_client(cls, model: str) -> tuple[ai.Client, str]

def chat(model: str, messages: Sequence[Mapping[str, Any]], *, temperature: float | None = None, max_tokens: int | None = None, **kwargs: Any) -> str

DEFAULT_REQUEST_TIMEOUT = float(os.environ.get("HELLM_REQUEST_TIMEOUT", "120"))

def chat_raw(model: str, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> Any

KNOWN_PROVIDERS = ("blablador", "openai", "anthropic", "google", "ollama")
AUTO_OLLAMA = "ollama"

class FallbackError(RuntimeError):
    def __init__(self, attempts: Sequence[tuple[str, str]]) -> None

@dataclass
class FallbackResult:
    text: str
    model: str
    attempts: list[tuple[str, str]] = field(default_factory=list)
    @property
    def used_fallback(self) -> bool

def chat_with_fallback_detailed(model: str, messages: Sequence[Mapping[str, Any]], *, fallbacks: str | Sequence[str] | None = None, **kwargs: Any) -> FallbackResult

def chat_with_fallback(model: str, messages: Sequence[Mapping[str, Any]], *, fallbacks: str | Sequence[str] | None = None, **kwargs: Any) -> str

def ollama_chat(prompt: str | Sequence[Mapping[str, Any]], *, model: str | None = None, **kwargs: Any) -> str

def check_model_availability(model: str) -> bool
```

### `src/hellmholtz/providers/blablador_provider.py`

```python
class BlabladorProvider(Provider):
    def __init__(self, **config: Any) -> None
    def check_model_availability(self, model: str) -> bool
    def stream_chat(self, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any
    def chat_completions_create(self, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> object
```

### `src/hellmholtz/providers/blablador.py` and `blablador_api.py`

```python
def parse_api_model_ids(raw_model_ids: list[str]) -> list[BlabladorModel]
def list_models() -> list[BlabladorModel]

DEFAULT_API_BASE = "https://api.blablador.fz-juelich.de/v1"
KEY_PORTAL_URL = "https://token.blablador.fz-juelich.de"
RATE_LIMIT_TIERS = ("external", "internal", "elevated")

def resolve_api_base(explicit: str | None = None) -> str
def anthropic_base_url(api_base: str | None = None) -> str
def rate_limit_per_minute(model: str, tier: str = "external") -> int
def in_default_rate_bucket(model: str) -> bool
```

### `src/hellmholtz/providers/ollama.py`

```python
DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_TIMEOUT = 3.0

class OllamaUnavailableError(RuntimeError):

def get_base_url() -> str
def qualify(model: str) -> str
def list_models(timeout: float = DEFAULT_TIMEOUT) -> list[str]
def is_available(timeout: float = DEFAULT_TIMEOUT) -> bool
def resolve_model(preferred: str | None = None, timeout: float = DEFAULT_TIMEOUT) -> str
```

### `src/hellmholtz/providers/systemone.py`

```python
DEFAULT_SYSTEMONE_MODEL = "alias-laya"
DEFAULT_BASE_URL = "https://laya.blablador.fz-juelich.de/v1"
SYSTEMONE_PATH = "/systemone"
QUESTION_TYPES: tuple[str, ...] = ("choice", "score", "noul")

class SystemOneError(RuntimeError):

def get_endpoint() -> str
def get_api_key() -> str | None
def validate_question_type(question_type: str) -> str
def route(state: str, questions: dict[str, SystemOneQuestion], model: str = DEFAULT_SYSTEMONE_MODEL, timeout: float | None = None) -> SystemOneResponse
def check_availability(model: str = DEFAULT_SYSTEMONE_MODEL) -> bool
def parse_criteria(raw: str) -> dict[str, str]
def parse_question(raw: str) -> tuple[str, str]
def parse_kv(raw: str) -> tuple[str, str]
```

The System-One benchmark in `providers/systemone_benchmark.py` is described in [benchmark.md](benchmark.md).

### Model registry: `providers/blablador_config.py` and `providers/models/blablador_models.py`

```python
DEFAULT_TOKEN_LIMIT = 32768

def infer_model_kind(name: str) -> str

@dataclass
class BlabladorModel(BaseModel):
    id: str = ""
    original_api_id: str | None = None
    description_separator: str = " - "
    max_context_tokens: int = DEFAULT_TOKEN_LIMIT
    available: bool = True
    model_kind: str = "chat"

def sync_models(api_key: str | None = None, api_base: str | None = None, auto_update: bool = False, dry_run: bool = False) -> dict[str, Any]
def get_available_models(api_key: str | None = None, api_base: str | None = None) -> list[str]
def get_models_dict() -> dict[str, BlabladorModel]
def get_model_by_name(model_name: str) -> BlabladorModel | None
def get_model_display_string(model_name: str) -> str | None
def get_model_api_id(model_name: str) -> str | None
def get_available_models_from_config() -> list[BlabladorModel]
def get_token_limit(model_name: str) -> int
def get_model_availability(model_name: str) -> bool
def get_all_online_availability() -> dict[str, bool]
def get_all_provider_token_limits(include_online: bool = False) -> dict[str, dict[str, int]]
def clear_online_token_cache() -> None
```

`BaseModel` (same file) holds `name: str`, `alias: str | None = None`, `description: str = ""`, `source: str = ""`. `BlabladorModel` adds the properties `is_chat_capable`, `endpoint`, `display_string` and `api_id`.

### Environment

| Key | Default | Used by |
| --- | --- | --- |
| `BLABLADOR_API_KEY` | secret, no default | provider, model listing, System-One |
| `BLABLADOR_API_BASE` | `https://api.blablador.fz-juelich.de/v1` | provider, model listing |
| `SYSTEMONE_API_KEY` | secret, no default | overrides `BLABLADOR_API_KEY` for System-One |
| `SYSTEMONE_ENDPOINT` | `https://laya.blablador.fz-juelich.de/v1/systemone` | System-One URL |
| `HELLM_REQUEST_TIMEOUT` | `120` (seconds, read at import) | `chat_raw` |
| `HELMHOLTZ_TIMEOUT_SECONDS` | `30.0` | model listing, System-One |
| `OLLAMA_API_URL` | `http://localhost:11434` | Ollama |
| `HELLM_OLLAMA_MODEL` | none | preferred local model |
| `HELLM_FALLBACK_MODELS` | empty (comma separated) | fallback chain |

Loading of `.env` files is described in [core.md](core.md).

## Inputs and outputs

Messages are OpenAI-style: a sequence of mappings `{"role": ..., "content": ...}`. The client does not validate them.

| Call | Returns |
| --- | --- |
| `chat` | `response.choices[0].message.content` as `str`, `""` if it is `None` |
| `chat_raw` | the response object unchanged |
| `chat_with_fallback_detailed` | `FallbackResult(text, model, attempts)`, `attempts` being `(model, error)` pairs that failed |

System-One request: `POST` with JSON `{"model", "state", "questions": {name: {"type", "instructions", "criteria"}}}`. Response models (all ignore unknown keys):

| Model | Fields (defaults) |
| --- | --- |
| `SystemOneQuestion` | `type="choice"`, `instructions=""`, `criteria={}` |
| `SystemOneResponse` | `model`, `answers`, `usage`, `routing` |
| `SystemOneAnswer` | `type="choice"`, `choice=None`, `probabilities={}`, `confidence=None`, `action=None` |
| `SystemOneAction` | `act_probability=None` |
| `SystemOneUsage` | `input_tokens=0`, `output_tokens=0` |
| `SystemOneRouting` | `model`, `repo`, `reason`, `detection` (`script`, `language`) |

Raw model ids from `/models` are parsed as `"<number> - <name> - <description>"`, `"<number> - <name>"` or a bare string, then merged with the registry entry of the same id or name.

```mermaid
flowchart TD
    A["chat_with_fallback"] --> B["primary model"]
    B -->|any exception| C["fallbacks argument, else HELLM_FALLBACK_MODELS, else 'ollama'"]
    B --> D["chat"]
    C --> D
    D --> E["aisuite Client"]
    E --> F["BlabladorProvider"]
    E --> G["ollama, openai, anthropic, google"]
    F --> H["OpenAI SDK to BLABLADOR_API_BASE"]
```

## Invariants and error behaviour

- One aisuite `Client` is built per process on first use. It is registered with a patched `ProviderFactory.get_supported_providers` that adds `blablador`; later environment changes do not affect it.
- `chat` and `chat_raw` log and re-raise every exception. `chat` sets no timeout of its own; `chat_raw` sets `timeout` to `DEFAULT_REQUEST_TIMEOUT` unless the caller passes one.
- No retry or backoff is written in these modules, and `max_retries` is not set, so the OpenAI SDK default applies.
- `BlabladorProvider.__init__` raises `ValueError` without an API key.
- `chat_completions_create` checks the model against the `/models` listing (cached 300 s; on listing failure the registry ids are used) and raises `LLMError` if it is missing or not chat capable. `openai.APIConnectionError` and `APIStatusError` become `LLMError`. HTTP 400 gives `Bad Request: ...`; other status codes, including 401, 429 and 5xx, give `API Error (<code>): ...`. Messages mentioning localhost are reported as a server misconfiguration.
- `stream_chat` does not check the listing and does not wrap errors.
- Fallback: any exception moves to the next entry; duplicates and the primary are removed; `FallbackError` carries all attempts. An entry whose prefix before the first colon is a known provider (every aisuite provider plus `KNOWN_PROVIDERS`, so `mistral:7b` goes to the Mistral API) is used as is, anything else gets `ollama:`. `ollama` means `resolve_model()`.
- In `chat_with_fallback*` and `ollama_chat`, an `ollama:` failure with no reachable server is re-raised as `OllamaUnavailableError`; `chat` and `chat_raw` re-raise the original error.
- `ollama.list_models` raises `OllamaUnavailableError` for connection errors and malformed responses; `is_available` returns `False` instead.
- `systemone.route` raises `SystemOneError` when the key is missing, `state` is blank, `questions` is empty, on transport errors, on 404, 401 and any other status of 400 or above (429 and 5xx included), and on unparseable bodies. `check_availability` turns that into `False`.
- `client.check_model_availability` and `BlabladorProvider.check_model_availability` never raise. Both probe System-One models through `route` and chat models with a one-token chat. For other non-chat kinds the client function returns `False` without sending a request, and the provider method uses the listing.
- `get_token_limit` returns 32768 when no limit is found. A name without `:` is treated as Blablador.
- `list_models` raises `ValueError` without key or base URL, `RuntimeError` on any fetch failure.
- `sync_models` does not raise on fetch failure; it returns a dict with an `error` key. With `auto_update` and no `dry_run` it rewrites `providers/models/blablador_models.py` in place: adds new entries, sets `available=False` on removed ones, removes that marker on returning ones and updates `max_context_tokens`.

## Limits and measured figures

| Figure | Value | Source |
| --- | --- | --- |
| Registry entries (`KNOWN_MODELS`) | 132 (102 of kind `chat`) | `src/hellmholtz/providers/models/blablador_models.py` |
| Model list cache | 300 s | `src/hellmholtz/providers/blablador_provider.py` |
| `sync_models` HTTP timeout | 30 s | `src/hellmholtz/providers/blablador_config.py` |
| Hugging Face lookups timeout | 8 to 10 s | `src/hellmholtz/providers/blablador_config.py` |
| Ollama probe timeout | 3.0 s | `src/hellmholtz/providers/ollama.py` |

Requests per 60 s from `RATE_LIMITS` in `src/hellmholtz/providers/blablador_api.py` (external, internal, elevated):

| Model string | Limits |
| --- | --- |
| `alias-clef` | 1000, 1000, 1000 |
| `deepseek-v4.1-flash-at-hzdr`, `alias-fast` | 60, 100, 120 |
| `faster-whisper-large-v3` | 60, 60, 60 |
| `alias-code` | 40, 60, 120 |
| `alias-large` | 40, 60, 80 |
| `alias-huge` | 30, 40, 80 |
| `alias-embeddings`, `alias-qwen3-8b-embeddings` | 200, 240, 360 |
| `alias-eve` | 60, 100, 1000 |
| `alias-ocr` | 10, 20, 40 |
| anything else | 20, 40, 140 |

Latency and throughput of the client: not measured.

## Tests

| File | Checks |
| --- | --- |
| `tests/core/test_client.py` | client helper functions |
| `tests/core/test_client_fallback.py` | fallback chain, prefix detection, Ollama wrappers, no network |
| `tests/benchmark/test_blablador_provider.py` | provider init, listing cache, availability, error mapping, log levels |
| `tests/benchmark/test_blablador.py` | raw id parsing, enrichment, `list_models` |
| `tests/benchmark/test_blablador_config.py` | registry dataclasses, lookups, token limits, Hugging Face helpers |
| `tests/providers/test_providers.py` | provider and Blablador API behaviour |
| `tests/providers/test_blablador_api.py` | base URL, rate-limit buckets, model kinds, pacing |
| `tests/providers/test_ollama.py` | Ollama discovery, no network |
| `tests/providers/test_token_limits.py`, `test_token_limits_fetch.py` | token limits and the online cache |
| `tests/providers/test_models_file_sync.py` | rewriting of the model registry file |

No test file targets `providers/systemone.py` itself (HTTP status handling, parsers); only `tests/providers/test_systemone_benchmark.py` imports it, with a fake route function.

## Known gaps

- `ClientManager.get_client` ignores its `model` argument except to return it (`client.py:22`).
- `chat` has no default timeout, unlike `chat_raw` (`client.py:75`, `client.py:119`).
- `LLMError` raised inside `chat_completions_create` (unavailable or non-chat model) is caught by the final `except Exception` and wrapped again as `An error occurred: ...` (`blablador_provider.py:148`).
- The "not currently available" message joins its sentences without spaces (`blablador_provider.py`, `chat_completions_create`).
- For registry models of a non-chat, non-System-One kind, `client.check_model_availability` always returns `False`: `_require_chat` raises before any request. `BlabladorProvider.check_model_availability` returns `True` for such a model if it is listed (`client.py:331`, `blablador_provider.py:108-112`).
- `get_available_models_from_config` says it filters unavailable models, but `get_token_limit` never returns a value of 0 or less, and the `available` flag is not read, so it returns the whole registry (`blablador_config.py:763`).
- `_update_config_file` has no caller in `src/` or `scripts/` (`blablador_config.py:275`).
- `rate_limit_per_minute` raises a plain `ValueError` from `tuple.index` for an unknown tier (`blablador_api.py:48`).
