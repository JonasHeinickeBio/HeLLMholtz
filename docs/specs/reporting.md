Status: as built on main (d1a07f7), taken from the code.

# Reporting and export

## Purpose

Turns benchmark result files into Markdown, HTML, CSV and PNG output (`src/hellmholtz/reporting/`) and picks a model from stored results (`src/hellmholtz/export.py`). The published leaderboard and docs pages are built by scripts, see [workflows.md](workflows.md).

## Public interface

`hellmholtz.reporting` exports `generate_markdown_report`, `generate_html_report`, `generate_html_report_simple`, `generate_html_report_detailed`, `generate_html_report_full`, `summarize_results`, `export_to_csv`, `load_results`, `analyze_performance_trends`, `generate_insights`.

```python
# reporting/utils.py
def export_to_csv(results: list[BenchmarkResult], filepath: str) -> None
def load_results(path: str) -> list[BenchmarkResult]

# reporting/markdown.py
def generate_markdown_report(results: list[BenchmarkResult]) -> str
def summarize_results(results: list[BenchmarkResult]) -> str

# reporting/html.py
def generate_html_report_simple(results: list[BenchmarkResult]) -> str
def generate_html_report_detailed(results: list[BenchmarkResult]) -> str
def generate_html_report(results: list[BenchmarkResult]) -> str
def generate_html_report_full(results: list[BenchmarkResult]) -> str

# reporting/stats.py
def calculate_confidence_interval(data: list[float]) -> tuple[float, float]
def calculate_statistical_significance(group1: list[float], group2: list[float]) -> dict[str, Any]
def detect_outliers(data: list[float], method: str = "iqr") -> list[int]
def analyze_performance_trends(results: list[BenchmarkResult]) -> dict[str, Any]
def calculate_model_stats(results: list[BenchmarkResult]) -> dict[str, dict[str, Any]]
def calculate_overall_stats(results: list[BenchmarkResult]) -> dict[str, Any]
def generate_insights(results: list[BenchmarkResult]) -> list[str]

# reporting/chart.py (also: python -m hellmholtz.reporting.chart <results_file> <output_image>)
def load_results(results_file: str) -> list[dict[str, Any]]
def calculate_stats(data: list[float]) -> dict[str, float]
def generate_performance_chart(results_file: str, output_path: str) -> None
def main() -> None

# export.py
def select_best_model(results_path: str, criterion: Literal["latency", "success_rate"] = "latency") -> dict[str, Any]
def get_default_model_config(results_dir: str = "results") -> dict[str, Any]
```

`chart.py` needs the `reporting` extra (matplotlib, numpy, scipy, seaborn). CLI commands `report` and `chart` are listed in [cli.md](cli.md).

## Inputs and outputs

Input is the JSON list written by the benchmark (see [benchmark.md](benchmark.md)). `reporting.load_results` builds `BenchmarkResult(**item)` for each object; `chart.load_results` returns plain dicts and wraps a single object in a list.

| Function | Output |
| --- | --- |
| `generate_markdown_report` | table per model: success rate, average latency, average input and output tokens, tokens/s, average rating |
| `export_to_csv` | columns `model`, `prompt_id`, `latency_seconds`, `success`, `timestamp`, `input_tokens`, `output_tokens`, `error_message`, `temperature`, `max_tokens`, `run_id` |
| `generate_html_report_simple` / `_detailed` | HTML from `templates/simple.html` / `detailed.html`; loads Chart.js 4.4.1 from jsDelivr with an integrity hash |
| `generate_html_report_full` | a one-line "not yet implemented" paragraph |
| `generate_performance_chart` | image file at 150 dpi: success rates, latency, token throughput, request counts, summary table |
| `select_best_model` | `{"model": <name>}` |

Default CLI paths: `reports/benchmark_report_<timestamp>.md` and `reports/html/benchmark_report_<format>_<timestamp>.html`, where the timestamp is the first record's, with `:` and `.` replaced by `-`.

`analyze_performance_trends` returns `temp_latency_correlation`, `model_comparisons` (pairs with at least 3 successful runs each), `outlier_count`, `outlier_percentage`, each only when data allows.

```mermaid
flowchart LR
    F["results JSON"] --> L["load_results"]
    L --> M["markdown"]
    L --> H["HTML (simple, detailed)"]
    L --> C["CSV"]
    L --> X["select_best_model"]
    F --> P["chart.py (PNG)"]
```

## Invariants and error behaviour

- `load_results` raises `ValueError` when the file is not a list of objects and `TypeError` for unknown keys in a record.
- Empty input: Markdown returns "No results to summarize.", HTML returns that in a `<p>`.
- `select_best_model` raises `ValueError` for an unknown criterion or an empty file. If no model qualifies it returns an arbitrary one. `latency` averages successful runs only.
- `get_default_model_config` takes the newest `benchmark_*.json` by ctime and returns `{"model": "openai:gpt-4o"}` when there is none or on any error.
- `calculate_confidence_interval` returns `(nan, nan)` below 2 values. Significance uses a normal approximation with `p < 0.05`.
- No network access or HTTP handling in these modules.

## Limits and measured figures

| Figure | Value | Source |
| --- | --- | --- |
| Outlier rule | 1.5 IQR, or 3 standard deviations | `stats.py` |
| Confidence z value | 1.96 | `stats.py` |

Committed sample outputs are under `reports/` (for example `reports/benchmark_report.md`). Rendering time: not measured.

## Tests

| File | Checks |
| --- | --- |
| `tests/reporting/test_reporting.py` | Markdown, statistics, HTML generation, utils |
| `tests/reporting/test_reporting_chart.py` | chart loading, statistics, plotting, `main` |
| `tests/benchmark/test_stats.py` | `stats.py` |
| `tests/benchmark/test_export.py`, `test_export_module.py` | export and model selection |

The HTML tests did not catch the two template faults listed below.

## Known gaps

- `templates/detailed.html` uses `$name` placeholders while `html.py` renders it with Jinja, so the detailed report (also `--format html`) ships with `$model_stats_table`, `$model_labels` and the rest unreplaced. Confirmed by rendering (`templates/detailed.html:193-299`, `html.py:75`).
- The simple report passes JSON strings through `|tojson`, so chart labels and data arrive in the script as strings, not arrays (`html.py:22`, `templates/simple.html:139-149`). Confirmed by rendering.
- `html-full` is a placeholder (`html.py:301`).
- `hellm chart` without `--output` builds a `.md` path and matplotlib rejects it (`cli/common.py`, `generate_output_path`). Confirmed by running it.
- The CSV omits response text, scores, ratings and speed fields (`utils.py:10`).
- `export.py` has no caller in `src/` or `scripts/`.
- `generate_insights` raises on empty input at `min()` of an empty mapping (`stats.py:187`).
