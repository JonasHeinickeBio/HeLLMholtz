Status: as built on main (d1a07f7), taken from the code.

# Anonymizer

## Purpose

`src/hellmholtz/anonymizer/` replaces personal data in documents with fictitious values by asking the `alias-anonymizer` model, then checks the output for surviving originals. It keeps an original to replacement map and includes a prompt comparison benchmark.

## Public interface

```python
DEFAULT_MODEL = "blablador:alias-anonymizer"
DEFAULT_MAX_CHUNK_CHARS = 20000
DEFAULT_PROMPT = "default"
ENTITY_TYPES: tuple[str, ...]  # PERSON, STREET, CITY, CARD, IBAN, PHONE, EMAIL, ORG, DATE
ChatFn = Callable[[Sequence[Mapping[str, str]]], str]

class Anonymizer:
    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.0, max_retries: int = 2, validate: bool = True, fuzzy: bool = True, fuzzy_threshold: float = 0.85, max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS, prompt: str = DEFAULT_PROMPT, chat_fn: ChatFn | None = None) -> None
    def anonymize(self, text: str) -> AnonymizationResult
    def anonymize_dict(self, text: str) -> dict[str, Any]

# convenience.py
def anonymize_text(text: str, *, model: str = DEFAULT_MODEL, **kwargs: Any) -> AnonymizationResult
def anonymize_file(path: str | Path, *, out_path: str | Path | None = None, write: bool = False, encoding: str = "utf-8", model: str = DEFAULT_MODEL, **kwargs: Any) -> AnonymizationResult
def anonymize_files(paths: Iterable[str | Path], *, out_dir: str | Path | None = None, write: bool = True, encoding: str = "utf-8", model: str = DEFAULT_MODEL, **kwargs: Any) -> list[tuple[Path | None, AnonymizationResult]]
def anonymize_documents(documents: Mapping[str, str], *, model: str = DEFAULT_MODEL, **kwargs: Any) -> dict[str, AnonymizationResult]

# chunking.py, parser.py, validation.py, prompts.py
def split_document(text: str, max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS) -> list[str]
def strip_code_fences(text: str) -> str
def parse_model_response(text: str) -> ParsedResponse
def validate_anonymity(original: str, anonymized: str, entities: Iterable[AnonymizedEntity], *, fuzzy: bool = True, fuzzy_threshold: float = _DEFAULT_FUZZY_THRESHOLD) -> ValidationResult
def get_prompt(name: str) -> PromptVariant

# benchmark.py
DEFAULT_REPORT_DIR = "reports/anonymizer"
def is_consistent(result: AnonymizationResult) -> bool
def evaluate_accuracy(result: AnonymizationResult, ground_truth: list[dict[str, str]]) -> AccuracyReport
def run_benchmark(texts: dict[str, str], *, iterations: int = 3, model: str = DEFAULT_MODEL, prompt: str = "default", collect_results: dict[str, AnonymizationResult] | None = None, **anonymizer_kwargs: Any) -> dict[str, BenchmarkRun]
def compare_prompts(texts: dict[str, str], prompt_names: list[str] | None = None, *, iterations: int = 1, model: str = DEFAULT_MODEL, ground_truth: dict[str, list[dict[str, str]]] | None = None, **anonymizer_kwargs: Any) -> dict[str, dict[str, Any]]
def write_reports(comparison: dict[str, dict[str, Any]], *, out_dir: str | Path = DEFAULT_REPORT_DIR, title: str = "Anonymizer prompt comparison") -> tuple[Path, Path]
```

Prompt variants: `default`, `framed`, `strict`, `multilingual`, `footer_off`. CLI commands `hellm anonymize` and `anonymize-benchmark` are in [cli.md](cli.md).

## Inputs and outputs

`AnonymizationResult`: `text`, `entities`, `original`, `model`, `duration_ms`, `model_reported_ms`, `validation`, `raw_response`, with `mapping()`, `restore()` and `to_dict()`.

Other result types: `Leak` (`original`, `matched_text`, `match_type`, `entity_type`, `position`, `context`), `ValidationResult` (`is_anonymous`, `leaks`, `checked_entities`, `fuzzy`), `BenchmarkRun` (`label`, `total_chars`, `n_iterations`, `latencies_ms`, `model_reported_ms`, `entity_counts`, `validation_ok`, `consistent`), `AccuracyReport` (`expected_entities`, `detected_entities`, `leaked_entities`, `consistent`).

`to_dict()` keys: `text`, `entities` (`entity_type`, `original`, `replacement`, `source`, `confidence`), `model`, `duration_ms`, `model_reported_ms`, `validation` (`is_anonymous`, `checked_entities`, `leaks`), `n_entities`. It contains the original values, so it is as sensitive as the input.

Expected model response: the anonymized text, a footer line `— N entities (T ms) —`, then one line `• TYPE: original → replacement (source, confidence)` per value.

| File | When |
| --- | --- |
| `<stem>.anonymized<suffix>` | `write=True` or CLI `--write` / `--out` |
| output path with suffix `.json` (sidecar with originals) | library `anonymize_file(s)` only |
| `reports/anonymizer/prompt-comparison-<YYYYmmdd-HHMMSS>.md` and `.json` | `write_reports` |

Ground truth file: `{text_name: [{"type": ..., "value": ...}]}`.

```mermaid
flowchart TD
    T["text"] --> S["split_document"]
    S --> R["replace already known originals"]
    R --> M["chat call (retries)"]
    M --> P["parse_model_response"]
    P -->|"add to mapping"| R
    P --> J["join chunk bodies"]
    J --> V["validate_anonymity"]
    V --> O["AnonymizationResult"]
```

## Invariants and error behaviour

- Blank input returns an empty result without a model call.
- Each chunk is tried `max_retries + 1` times on any exception, without delay; the last exception is raised. HTTP status codes are not distinguished.
- Chunks split at paragraphs, then sentences, then words; a single longer word gets its own chunk. `split_document` raises `ValueError` for a limit of 0 or less.
- The first replacement seen for an original (case-folded) wins; later chunks have known originals substituted before sending, and up to 100 pairs are listed in the prompt.
- Without a footer the whole response is the body and no entities are recorded; a warning is logged if the variant expects a footer.
- Validation checks each distinct original: case- and diacritic-folded substring; for CARD, IBAN, PHONE and DATE a digit match (at least 6 digits); otherwise a fuzzy token window (2 or more words, ratio 0.85). Leaks are reported, not raised.
- `get_prompt` raises `KeyError` for an unknown variant.
- No timeout is set: calls go through `client.chat`.
- `anonymize_file(s)` writes the text first and then the sidecar to `target.with_suffix(".json")`. For a `.json` input, or an `out_path` ending in `.json`, both paths are the same, so the file ends up holding `to_dict()`, originals included, instead of the anonymized text. `anonymize_files` writes by default.

## Limits and measured figures

| Figure | Value | Source |
| --- | --- | --- |
| Chunk size | 20000 characters | `chunking.py` |
| Retries per chunk | 2 | `anonymizer.py` |
| `alias-anonymizer` rate limit | default bucket (20/min external) | `providers/blablador_api.py` |

A committed prompt comparison is in `reports/anonymizer/prompt-comparison-20260923-131346.md` and `.json`; see those files for latency and pass rates.

## Tests

| File in `tests/anonymizer/` | Checks |
| --- | --- |
| `test_anonymizer.py` | engine with a fake model |
| `test_benchmark.py` | metrics, accuracy, reports |
| `test_chunking.py` | splitting |
| `test_convenience.py` | file and batch helpers |
| `test_integration_anonymizer.py` | integration path (see its markers) |
| `test_models.py` | result types, `restore`, `to_dict` |
| `test_parser.py` | footer and entity parsing |
| `test_prompts.py` | variants and messages |
| `test_validation.py` | leak detection |

No CLI test for `anonymize` was found under `tests/anonymizer/`.

## Known gaps

- Data exposure: with `.json` input (or a `.json` `out_path`) the sidecar overwrites the anonymized output, and `<stem>.anonymized.json` contains the original values (`anonymizer/convenience.py:80-84`, `anonymizer/convenience.py:123-127`).
- Validation only covers values the model itself reported. PII the model missed, or a response without a footer, passes as anonymous with 0 values checked (`anonymizer.py:116`, `validation.py:101`).
- `footer_off` therefore always validates as anonymous (`anonymizer/prompts.py:152`).
- `validate_anonymity` documents `original` as needed but does not use it (`validation.py:101`).
- `restore()` replaces substitutes globally, so a substitute that also occurs naturally is changed too (`anonymizer/models.py:148`).
- With the validation warning the CLI still writes the output and exits 0 (`cli/anonymize.py`).
- `--out` or `--write` with stdin input writes no file and says nothing (`cli/anonymize.py`).
- `anonymize-benchmark` keys texts by file stem, so same-named files overwrite each other (`cli/anonymize.py`).
- Chunk bodies are re-joined with a blank line, whatever the original separator was (`anonymizer.py`, `anonymize`).
