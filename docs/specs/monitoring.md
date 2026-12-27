Status: as built on main (d1a07f7), taken from the code.

# Monitoring, diagnostics, model sync and availability

## Purpose

Three separate mechanisms: `ModelAvailabilityMonitor` compares the API listing with the registry and writes `models_status.yaml`; `diagnostics.py` backs `hellm doctor`; `scripts/check_availability.py` probes chat aliases hourly and publishes status files. Registry sync (`sync_models`) is described in [client.md](client.md).

## Public interface

### `src/hellmholtz/monitoring.py`

```python
class ModelAvailabilityMonitor:
    def __init__(self, api_key: str | None = None, api_base: str | None = None)
    def get_api_models(self) -> list[dict[str, Any]]
    def get_configured_models(self) -> dict[str, BlabladorModel]
    def test_model_accessibility(self, model_name: str, timeout: float = 10.0) -> tuple[bool, float]
    def analyze_availability(self, test_accessibility: bool = False) -> dict[str, Any]
    def generate_report(self, analysis: dict[str, Any], test_accessibility: bool = False) -> str
    def load_model_status(self) -> dict[str, Any]
    def save_model_status(self, status_data: dict[str, Any]) -> None
    def check_all_models_automatically(self) -> dict[str, Any]
    def generate_enhanced_report(self, include_yaml_status: bool = True) -> str
    def save_report(self, report: str, filename: str | None = None) -> str
    def run_auto_config_agent(self, test_accessibility: bool = True) -> dict[str, Any]

def monitor_models(test_accessibility: bool = False, save_report: bool = True, api_key: str | None = None, api_base: str | None = None, update_yaml: bool = False, enhanced_report: bool = False, auto_sync: bool = False) -> str
```

### `src/hellmholtz/diagnostics.py`

```python
DEFAULT_TIMEOUT = 10.0

@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str
    warn: bool = False
    @property
    def status(self) -> str

def api_paths(base_url: str) -> tuple[str, str]
def probe_model_name(model: str) -> str
def check_model_available(models_body: str, model: str) -> CheckResult
def check_python(min_version: tuple[int, int] = (3, 12)) -> CheckResult
def check_version() -> CheckResult
def check_mcp_extra() -> CheckResult
def check_credentials(api_key: str | None) -> CheckResult
def check_endpoint(base_url: str | None, opener: Callable[[str, float], str] | None = None, timeout: float = DEFAULT_TIMEOUT, api_key: str | None = None) -> CheckResult
def check_chat(api_key: str | None, base_url: str | None, model: str, poster: Callable[[str, dict[str, str], str, float], str] | None = None, timeout: float = DEFAULT_TIMEOUT) -> CheckResult
```

### `scripts/check_availability.py`

| Flag | Type | Default |
| --- | --- | --- |
| `--out` | path | `status-out` |
| `--previous` | path | none |
| `--workers` | int | `4` |

It uses the standard library only and loads two provider files by path.

CLI commands `hellm models list|available|check|monitor|agent|sync` and `hellm doctor` are in [cli.md](cli.md).

### Environment

| Key | Default | Note |
| --- | --- | --- |
| `BLABLADOR_API_KEY` | secret, no default | monitor and probe require it |
| `BLABLADOR_API_BASE` | monitor: `https://api.blablador.example.com/v1`; probe: `https://api.blablador.fz-juelich.de/v1` | see Known gaps |

## Inputs and outputs

| Output | Written by | Content |
| --- | --- | --- |
| `./models_status.yaml` | `save_model_status` | `models: {name: entry}` plus metadata keys starting with `#` |
| `reports/model_availability_report_<stamp>.txt` | `save_report` | text report |
| `reports/model_search_config_latest.yaml` and `_<stamp>.yaml` | `run_auto_config_agent` | limits, accessibility, latency per model |
| `reports/model_agent_report_<stamp>.txt` | `run_auto_config_agent` | summary |
| `status-out/availability.json` | probe | `checked_at`, `api_base`, `prompt`, `summary`, `models`, `history` |
| `status-out/badge.json` | probe | shields.io endpoint badge |
| `status-out/availability.svg` | probe | one chip per model |

Status entry keys: `name`, `description`, `tokens`, `available`, `latency`, `category` (`alias`, `legacy`, `base_model`, `instruction_tuned`, `other`), `provider`, `api_id`, `last_checked`, `last_checked_datetime`. The agent adds `hf_tokens`, `configured_tokens`, `accessible`.

Probe: `summary` has `api_reachable`, `listed`, `probed`, `up`, `limited`, `down`, `median_latency_s`; each model has `status` (`up`, `limited`, `down`, `gone`), `http`, `latency_s`, `kind`; `history` holds `{t, up, probed}`.

```mermaid
flowchart TD
    API["/v1/models"] --> M["check_all_models_automatically"]
    M -->|"5-token chat per listed chat model"| Y["models_status.yaml"]
    API --> P["check_availability.py"]
    P -->|"8-token chat per alias"| S["availability.json, badge.json, svg"]
    API --> D["hellm doctor"]
```

## Invariants and error behaviour

- The monitor raises `ValueError` without a key. `get_api_models` raises `RuntimeError` on any failure (its docstring names `requests.RequestException`), timeout 30 s.
- `check_all_models_automatically` returns the old status unchanged when the listing fails. `available` means "present in the listing"; the chat test only decides whether `latency` is set.
- `test_model_accessibility` returns `(False, 0.0)` on any error or empty answer. No retry of its own and no rate pacing, but the OpenAI SDK retries twice by default, so the 10 s timeout applies per attempt. Non-chat models get no request.
- `save_model_status` logs write errors and does not raise.
- Probe: HTTP 200 with choices is `up`, 429 is `limited`, everything else (401, 5xx, timeouts) is `down`. A model missing from a successful listing becomes `gone`; if the listing fails, the previous models are probed and none is delisted. Probes not finished by the deadline are `down`. Exit code 1 without a key.
- Probed models: no space in the name and a chat-capable kind.
- Diagnostics checks do not raise. `check_chat`: 401 or 403 fail, 404 warns, any other HTTP status (429 and 5xx included) counts as passed, "endpoint answered". `check_endpoint` fails on any HTTP error.
- `hellm doctor` exits 1 only if a non-warning check fails.

## Limits and measured figures

| Figure | Value | Source |
| --- | --- | --- |
| Monitor listing / chat test timeout | 30 s / 10 s | `monitoring.py` |
| Probe per request / listing / all probes | 90 s / 60 s / 360 s | `scripts/check_availability.py` |
| Probe history | 168 points | same |
| Badge colour | at least 90 % green, at least 70 % yellow, else orange | same |
| `doctor` timeout | 5.0 s (CLI), 10.0 s (library) | `cli/doctor.py`, `diagnostics.py` |
| Committed status file | 132 entries, 77 available | `models_status.yaml` |

## Tests

| File | Checks |
| --- | --- |
| `tests/providers/test_monitoring_core.py` | monitor methods, YAML handling, reports, agent, `monitor_models` |
| `tests/providers/test_monitoring.py` | monitor basics |
| `tests/providers/test_check_availability.py` | probe classification, delisting, artefacts, deadline |
| `tests/core/test_diagnostics.py` | check functions with fakes |
| `tests/cli/test_cli_doctor.py`, `tests/cli/test_cli_models.py` | the CLI commands |

No test calls the real service.

## Known gaps

- Without `BLABLADOR_API_BASE` the monitor uses the placeholder host `api.blablador.example.com`, not the public default (`monitoring.py:41`).
- `check_all_models_automatically` does not store an `accessible` flag, although the daily workflow step is labelled as testing which models are up; its final count is of listed models (`monitoring.py:321`, `.github/workflows/daily-model-check.yml`).
- The committed `models_status.yaml` also has model entries at the top level next to `models:`; the monitor reads only `models`.
- `monitor_models` options `update_yaml` and `enhanced_report` have no CLI flag (`monitoring.py:695`, `cli/models.py`).
- `test_model_accessibility` tests by registry name, not by `api_id` (`monitoring.py:78`).
- `hellm doctor` imports private helpers from `diagnostics` (`cli/doctor.py`).
- The probe counts `limited` models as up in `summary.up` (`scripts/check_availability.py`, `build`).
