Status: as built on main (d1a07f7), taken from the code.

# Benchmark

## Purpose

Runs a fixed prompt suite against models, scores answers with deterministic checks and an optional LLM judge panel, probes streaming speed, and aggregates a leaderboard. Also covers the older rating analysis (`evaluation_analysis.py`) and the System-One reliability benchmark. CLI flags are in [cli.md](cli.md).

## Public interface

`hellmholtz.benchmark` exports `BenchmarkResult`, `run_benchmarks`, `run_throughput_benchmark`, `save_results`, `Prompt`, `Message`, `PROMPTS`, `get_all_prompts`, `get_prompts_by_category`, `get_prompt_by_id`.

### `src/hellmholtz/benchmark/runner.py`

```python
@dataclass
class BenchmarkResult:

def run_benchmarks(models: Iterable[str], prompts: Iterable[Prompt], *, system_prompt: str | None = None, repeat: int = 1, results_dir: str = "results", max_concurrent: int = 1, temperatures: list[float] | None = None, max_tokens: int | None = None, replications: int = 1, resume_from: Path | None = None, _partial_path: Path | None = None, _save: bool = True, _resume: dict[tuple[str, str, float, int], BenchmarkResult] | None = None, _streaks: "_FailureStreaks | None" = None) -> list[BenchmarkResult]
def count_reasoning_tokens(response: Any) -> int | None
def run_throughput_benchmark(model: str, prompt: str = "Write a long story about a space adventure.", max_tokens: int = 100) -> dict[str, Any]
def print_summary_stats(stats: dict[str, Any], results: list[BenchmarkResult]) -> None
def save_results(results: list[BenchmarkResult], directory: Path, timestamp: str) -> None
```

`temperatures=None` means `[0.1, 0.7, 1.0]`.

### `evaluator.py`, `speed.py`, `pacing.py`

```python
DEFAULT_JUDGES = ["blablador:alias-huge", "blablador:alias-deepseek-v41-flash-booster"]

def build_judge_prompt(prompt: Prompt, response: str) -> str
def parse_verdict(text: str, n_rubric: int = 0) -> dict[str, Any] | None
def judge_one(prompt: Prompt, response: str, judge_model: str, max_tokens: int = 1500) -> dict[str, Any] | None
def judge_panel(prompt: Prompt, response: str, evaluated_model: str, judges: list[str]) -> dict[str, Any] | None
def needs_judge(prompt: Prompt) -> bool
def evaluate_responses(results: list[BenchmarkResult], judge_model: str | list[str], prompts: list[Prompt], workers: int = 4, checkpoint: Callable[[], None] | None = None, checkpoint_every: int = 25) -> list[BenchmarkResult]

SPEED_PROMPT_ID = "speed_probe"
SPEED_CATEGORY = "speed"
PROBE_MAX_TOKENS = 400

def is_speed_record(record: Any) -> bool
def probe_once(model: str, max_tokens: int = PROBE_MAX_TOKENS) -> BenchmarkResult
def probe_models(models: Iterable[str], runs: int = 2, workers: int = 4) -> list[BenchmarkResult]

HEADROOM = 0.8
MIN_SCALE = 0.125

def min_interval(model: str, tier: str | None = None) -> float
def wait_turn(model: str) -> float
def cool_down(model: str, seconds: float) -> None
```

### `checks.py` and `scoring.py`

```python
@dataclass
class CheckResult:
    name: str
    passed: bool
    weight: float = 1.0
    detail: str = ""
    def as_dict(self) -> dict[str, Any]

def strip_reasoning(text: str) -> str
def extract_code(text: str, lang: str | None = None) -> str
def normalize_for_match(text: str) -> str
def sandbox_available() -> bool
def run_checks(checks: list[dict[str, Any]], response: str | None) -> list[CheckResult]
def auto_score(results: list[CheckResult]) -> float | None

def prompt_information(prompt_means: dict[str, list[float]]) -> dict[str, float]
def strict_judge(score: float) -> float
def judge_score(verdict: dict[str, Any]) -> float | None
def rating_from_score(score: float) -> float
def final_score(auto: float | None, judge: float | None, success: bool = True, empty: bool = False, needs_judge: bool = False) -> float | None
def dedupe_attempts(records: list[dict[str, Any]]) -> list[dict[str, Any]]
def speed_score(ttft: float | None, tokens_per_sec: float | None) -> float | None
def model_key(record: dict[str, Any]) -> str
def leaderboard(records: list[dict[str, Any]], categories: dict[str, str] | None = None, difficulties: dict[str, int] | None = None) -> list[dict[str, Any]]
```

### `prompts.py`

```python
PROMPTS: list[Prompt]
def get_hard_prompts() -> list[Prompt]
def get_quick_prompts() -> list[Prompt]
def get_all_prompts() -> list[Prompt]
def get_prompts_by_category(category: str) -> list[Prompt]
def get_prompt_by_id(prompt_id: str) -> Prompt | None
```

### `evaluation_analysis.py`

```python
class EvaluationAnalyzer:
    def __init__(self) -> None
    def load_results(self, results_file: str) -> list[dict[str, Any]]
    def analyze_evaluation_results(self, results_file: str) -> dict[str, Any]
    def create_enhanced_html_report(self, analysis: dict[str, Any], output_file: str) -> None
    def print_analysis_summary(self, analysis: dict[str, Any]) -> None

def analyze_evaluations_cli(results_file: str, output_file: str | None = None) -> dict[str, Any]
```

### `providers/systemone_benchmark.py`

```python
DEFAULT_REPORT_DIR = "reports/systemone"

def load_scenarios(path: str | Path) -> list[DecisionScenario]
def run_systemone_benchmark(scenarios: list[DecisionScenario], *, model: str = DEFAULT_SYSTEMONE_MODEL, replications: int = 3, route_fn: RouteFn = route, timeout: float | None = None, endpoint: str | None = None, progress: bool = True) -> SystemOneBenchmarkReport
def format_summary(report: SystemOneBenchmarkReport) -> str
def write_reports(report: SystemOneBenchmarkReport, *, out_dir: str | Path = DEFAULT_REPORT_DIR, title: str = "System-One reliability benchmark") -> tuple[Path, Path]
```

Data classes: `DecisionScenario`, `QuestionStats`, `ScenarioBenchmark`, `SystemOneBenchmarkReport`; `DEFAULT_SCENARIOS` is used when no file is given.

### Environment

| Key | Default | Effect |
| --- | --- | --- |
| `BLABLADOR_RATE_TIER` | `external` | pacing tier; unknown values fall back to `external` |
| `HELLM_NO_PACING` | unset | any non-empty value turns pacing off |
| `HELLM_REQUEST_TIMEOUT` | `120` | request timeout for benchmark, judge and probe calls |

## Inputs and outputs

Result records (`BenchmarkResult`, written with `dataclasses.asdict`):

| Fields | Default |
| --- | --- |
| `model`, `prompt_id`, `latency_seconds`, `success`, `timestamp` | required |
| `input_tokens`, `output_tokens`, `error_message`, `response_text`, `rating`, `critique` | `None` |
| `temperature`, `max_tokens`, `run_id`, `tokens_per_sec`, `finish_reason`, `category` | `None` |
| `auto_score`, `check_results`, `judge_score`, `judge_spread`, `judge_details`, `final_score` | `None` |
| `ttft_seconds`, `reasoning_tokens` | `None` |

| File | Content |
| --- | --- |
| `<results_dir>/benchmark_<ISO time, ':' as '-'>.json` | JSON list of records, written by `run_benchmarks` at the end |
| `results/benchmark_<later time>.json` or `..._evaluated.json` | second file written by `hellm bench`, with speed probes and, when judged, judge scores; the first has neither |
| `<results_dir>/benchmark_<...>.partial.jsonl` | one record per line, appended after each test |
| `reports/systemone/systemone-benchmark-<YYYYmmdd-HHMMSS>.json` and `.md` | System-One report |

`run_throughput_benchmark` returns `model`, `latency`, `input_tokens`, `output_tokens`, `tokens_from_usage`, `tokens_per_sec`, `success`; on failure `model`, `success`, `error`. Without usage data it estimates 4 characters per token.

Check types: `contains`, `contains_any`, `not_contains`, `regex`, `not_regex`, `final_number`, `any_number`, `json_valid`, `max_words`, `min_words`, `max_lines`, `min_lines`, `sentence_count`, `max_sentence_words`, `ends_with`, `python_tests`, `language`. Each accepts `weight` (1) and `name`.

Leaderboard row keys: `rank`, `model`, `score`, `ci95`, `raw_score`, `hard_score`, `hard_prompts`, `categories`, `reliability`, `runs`, `prompts`, `auto_score`, `judge_score`, `median_latency_s`, `tokens_per_sec`, `ttft_s`, `decode_tps`, `speed_score`, `reasoning_share`, `truncated_pct`, `avg_output_tokens`.

`evaluation_analysis` reads a JSON list of records and uses `model`, `prompt_id`, `success`, `latency_seconds`, `rating`, `response_text`, `critique`. It returns `model_analysis`, `prompt_analysis`, `total_evaluations`, `models_tested`, `prompts_tested`, `summary`.

System-One scenario file: a JSON list of `{"name", "state", "questions": {name: {"type", "instructions", "criteria"}}}`.

```mermaid
flowchart LR
    P["prompts"] --> R["run_benchmarks"]
    R -->|"wait_turn, chat_raw"| API["model API"]
    R --> C["run_checks"]
    C --> J["evaluate_responses (judge panel)"]
    J --> S["final_score"]
    S --> L["leaderboard"]
    SP["probe_models"] --> L
    R --> F["JSON and partial JSONL"]
```

## Invariants and error behaviour

Running:
- A run fails when the call raises, the answer is blank, there are no choices, or `finish_reason` is `length`.
- Errors are retried if their text contains one of `500`, `502`, `503`, `504`, `429`, `rate limit`, `proxy error`, `bad gateway`, `service unavailable`, `gateway timeout`, `internal server error`, `connection`, `timeout`, `network`. Others, 401 included unless the text matches, are not retried.
- Normal errors: up to 3 retries, delays 1, 2, 4 s (cap 30) plus up to 10 % jitter.
- 429: 2 extra retries (5 in total by default); wait `Retry-After` + 1 (cap 180 s), else 61 s, then 121 s for each further retry; the model is also cooled down for all workers and its rate halved once per lockout.
- 503 or "temporarily unavailable": 2 extra retries (5 in total by default); waits 10, 30, 90, 90, 90 s.
- After 5 consecutive transport failures the rest of a model is skipped. Empty or truncated answers reset the count.
- With `max_concurrent > 1`, work is split per model into up to 4 prompt chunks.
- `resume_from` reuses successful records keyed by (model, prompt id, temperature, run id); torn lines are ignored and checks are re-run.
- Pacing applies only to model strings starting with `blablador:`, at 80 % of the documented limit.

Scoring:
- Failed or empty run: 0. Prompt with a rubric or without checks: `None` until judged.
- Both signals: `0.6 * auto + 0.4 * judge^1.8`, times 100. One signal: that one.
- Judge score: weighted dimensions correctness 0.40, completeness 0.20, instruction_following 0.25, clarity 0.15; 40 % comes from the rubric when present.
- A judge that is the evaluated deployment is left out. `judge_one` returns `None` on a request failure and asks up to 3 times for a parsable verdict. A verdict missing any dimension is rejected.
- Leaderboard: prompts weighted by difficulty (0.4, 1.0, 2.5) and by `4p(1-p)` (floor 0.15, from 6 models), then categories macro-averaged. Speed records only feed speed fields.

`python_tests` runs model-written code. With bubblewrap: no network, only a scratch directory writable. Without it: `python -I`, a reduced environment and resource limits only (a warning is logged). CPU limit is timeout + 2 s, address space 1 GiB, file size 10 MiB.

System-One: a `SystemOneError` counts as an error and as "no answer" for each question; it is not retried. `load_scenarios` raises `ValueError`.

## Limits and measured figures

| Figure | Value | Source |
| --- | --- | --- |
| Prompts | 73 (reasoning 16, math 12, coding 12, instruction 7, knowledge 7, medical 4, safety 4, extraction 3, multilingual 3, longcontext 3, creative 2) | `src/hellmholtz/benchmark/prompts.py` |
| Quick tier / difficulty 3 | 20 / 25 | same |
| Check-only prompts | 37 | same |
| Published run of 2026-12-14 | 1863 runs, 709 judged, 28 models | `docs/benchmark/data.json` |
| Judge `max_tokens` | 1500 | `evaluator.py` |
| Probe `max_tokens` / runs / workers | 400 / 2 / 4 | `speed.py` |
| `speed_score` scale | 10 to 200 tokens/s, TTFT 10 s to 0.3 s | `scoring.py` |

Duration and cost of a full run: not measured here.

## Tests

| File in `tests/benchmark/` | Checks |
| --- | --- |
| `test_benchmark.py` | runner, prompts, evaluator |
| `test_checks_and_scoring.py` | gold and bad answers for prompts, verdict parsing, scoring, leaderboard |
| `test_resume_and_parallel.py` | resume and parallel runs |
| `test_review_fixes.py` | judge aliasing, partial verdicts, sandbox file access, dedupe |
| `test_speed_and_reasoning.py` | speed probe, reasoning tokens, speed fields |
| `test_throughput.py` | throughput benchmark |
| `test_evaluation_analysis.py` | analyzer |

System-One benchmark: `tests/providers/test_systemone_benchmark.py`. `pacing.py` is touched by `tests/providers/test_blablador_api.py`.

## Known gaps

- `repeat` is accepted and documented but never used; `replications` does the repeating (`runner.py:167`).
- `latency_seconds` subtracts pacing waits but includes retry sleeps and failed attempts (`runner.py`, main loop); the speed probe excludes them.
- `print_summary_stats` divides by `stats['total']`, so an empty model or prompt list in a serial run raises `ZeroDivisionError` (`runner.py:710`).
- The parallel path always reports `skipped_models` as empty (`runner.py:584`).
- Retry detection is substring matching, so any error text containing `500` counts (`runner.py:25`).
- Rating buckets count only the exact values 6 to 10 plus `<6`; ratings from `rating_from_score` are fractions and mostly fall in no bucket (`evaluation_analysis.py`, `_calculate_rating_distribution`).
- `EvaluationAnalyzer.settings` is set and not used (`evaluation_analysis.py:20`).
- `src/hellmholtz/benchmark/prompts.json` and `prompts.txt` are not referenced by any code in `src/` or `scripts/`.
