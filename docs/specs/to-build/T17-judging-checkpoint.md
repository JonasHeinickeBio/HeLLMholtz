# T17 Judging checkpoint and one result file

Issue: #79

Status: to build. Nothing here exists on main. `evaluate_responses()` on main already accepts a `checkpoint` callback, and `scripts/run_llm_judge.py` uses it; `hellm bench` does not.

## Purpose

Judging takes a large part of a benchmark run. If it is interrupted, all verdicts are lost and `--resume` only restores the answers. Every `hellm bench` run, judged or not, also leaves two JSON files with different timestamps: `run_benchmarks()` saves one, and `_bench_impl()` saves a second with the speed probe and, if there are judges, the scores. It is not clear which one to use.

## Public interface

No new option. `hellm bench --resume FILE.partial.jsonl` also restores verdicts.

```python
# benchmark/runner.py
def append_partial(path: Path, result: BenchmarkResult) -> None: ...
def run_benchmarks(..., run_id: str | None = None, save: bool = True) -> list[BenchmarkResult]: ...
    # run_id comes from T09. `hellm bench` passes save=False and writes the only file itself.
    # save replaces the private `_save`, so Python callers still get a file.

# benchmark/evaluator.py
def evaluate_responses(..., on_result: Callable[[BenchmarkResult], None] | None = None) -> list[BenchmarkResult]: ...
```

`checkpoint` and `checkpoint_every` stay, because `scripts/run_llm_judge.py` uses them.

## Inputs and outputs

- `results/benchmark_RUN.partial.jsonl`: one line per answer, and a second line for the same answer when its verdict is known. The key is model, prompt id, temperature and `run_id` of the replication. The last line of a key wins.
- `results/benchmark_RUN.json`: the final file, with or without verdicts. `RUN` is the start time of the run, the same in both names.

## Invariants and error behaviour

- After a run there is exactly one `benchmark_RUN.json`. While judging is under way, the answers are only in the partial file.
- If no judge is available, the file is written without verdicts and the present warning is shown.
- If judging stops with an error or Ctrl-C, the final file is still written from what is there, and the command prints the `--resume` call. The exit code is not 0.
- A resumed answer with a verdict is not judged again.
- A partial file written before this change can still be resumed.
- A last line that was cut off is ignored, as on main.
- The final file is written to a temporary name and then renamed.
- `.github/workflows/weekly-benchmark.yml` looks for `results/benchmark_*_evaluated.json` today. It is changed in the same pull request, and still stops if the newest file has no verdicts.

## Limits

Target: an interruption loses at most the verdicts of the answers that are being judged at that moment, which is `--judge-workers` answers.

## Tests to write

In `tests/benchmark/` and `tests/cli/`: `test_resume_skips_judged_results`, `test_interrupt_writes_final_file`, `test_one_result_file_per_run`, `test_last_line_wins`, `test_old_partial_file_loads`.

## Acceptance criteria

1. With a fake judge that raises after 3 of 10 verdicts, a second call with `--resume` asks the judge exactly 7 times.
2. After a run `results/` has one new `benchmark_*.json`, with and without `--evaluate-with`. It has the speed probe records.
3. `hellm report` and `scripts/build_dashboard.py` read that file.
4. `git grep -n "_evaluated" .github src scripts` shows no reader that still expects the second file.

## Non-goals

- Resuming the speed probe.
- Removing old result files.

## Open questions

None.
