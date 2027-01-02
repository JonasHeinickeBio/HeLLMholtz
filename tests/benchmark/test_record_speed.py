import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from record_speed import append, summarize  # noqa: E402

from hellmholtz.benchmark.runner import BenchmarkResult  # noqa: E402


def _run(model, ok, tps=None, ttft=None):
    return BenchmarkResult(
        model=model,
        prompt_id="speed_probe",
        latency_seconds=1.0,
        success=ok,
        timestamp="t",
        tokens_per_sec=tps,
        ttft_seconds=ttft,
    )


def test_history_keeps_one_median_row_per_model_and_appends(tmp_path):
    results = [
        _run("blablador:a", True, 10.0, 0.2),
        _run("blablador:a", True, 20.0, 0.4),
        _run("blablador:b", False),
    ]
    path = tmp_path / "reports" / "speed.csv"
    append(path, summarize(results, "2027-01-02T02:00:00Z"))
    append(path, summarize(results, "2027-01-03T02:00:00Z"))

    rows = list(csv.DictReader(path.open()))
    assert [r["model"] for r in rows] == ["a", "b", "a", "b"]
    assert (rows[0]["tokens_per_sec"], rows[0]["ttft_s"], rows[0]["ok_runs"]) == ("15.0", "0.3", "2")
    assert (rows[1]["tokens_per_sec"], rows[1]["ok_runs"], rows[1]["runs"]) == ("", "0", "1")
