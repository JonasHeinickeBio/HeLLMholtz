#!/usr/bin/env python
"""Probe the speed of each model and append one row per model to a CSV history.

record_speed.py --models blablador:alias-fast,blablador:alias-code
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hellmholtz.benchmark.runner import BenchmarkResult
from hellmholtz.benchmark.speed import probe_models

FIELDS = ["timestamp", "model", "tokens_per_sec", "ttft_s", "ok_runs", "runs"]


def summarize(results: list[BenchmarkResult], timestamp: str) -> list[dict[str, object]]:
    """Median decode speed and time to first token per model; empty when every run failed."""
    by_model: dict[str, list[BenchmarkResult]] = {}
    for result in results:
        by_model.setdefault(result.model, []).append(result)

    def median(values: list[float | None], digits: int) -> float | str:
        found = [v for v in values if v is not None]
        return round(statistics.median(found), digits) if found else ""

    rows: list[dict[str, object]] = []
    for model, runs in sorted(by_model.items()):
        ok = [r for r in runs if r.success]
        rows.append(
            {
                "timestamp": timestamp,
                "model": model.removeprefix("blablador:"),
                "tokens_per_sec": median([r.tokens_per_sec for r in ok], 1),
                "ttft_s": median([r.ttft_seconds for r in ok], 2),
                "ok_runs": len(ok),
                "runs": len(runs),
            }
        )
    return rows


def append(path: Path, rows: list[dict[str, object]]) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--models", required=True, help="comma-separated model identifiers")
    parser.add_argument("--output", type=Path, default=Path("reports/speed_history.csv"))
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        print("no models to probe", file=sys.stderr)
        return 1
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = summarize(probe_models(models), timestamp)
    append(args.output, rows)
    answered = sum(1 for r in rows if r["ok_runs"])
    print(f"{answered}/{len(rows)} models answered; appended to {args.output}")
    return 0 if answered else 1


if __name__ == "__main__":
    raise SystemExit(main())
