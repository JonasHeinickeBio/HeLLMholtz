"""Combine deterministic checks and LLM-judge verdicts into one 0-100 score.

Design notes
------------
* A failed or empty run scores 0 - a model that errors on half the prompts must
  not outrank one that answers all of them. Reliability is reported separately.
* Prompts with checks blend ``CHECK_WEIGHT`` auto score with the judge score;
  open-ended prompts rely on the judge alone, verifiable ones lean on checks.
* The leaderboard macro-averages categories so a category with many prompts
  does not dominate, and averages replications/temperatures per prompt first.
"""

from __future__ import annotations

from collections import defaultdict
import math
import statistics
from typing import Any

# Judge dimension weights (each dimension is scored 1-5).
DIMENSION_WEIGHTS: dict[str, float] = {
    "correctness": 0.40,
    "completeness": 0.20,
    "instruction_following": 0.25,
    "clarity": 0.15,
}
# Share of the judge score taken from the per-prompt rubric when one exists.
RUBRIC_SHARE = 0.4
# Share of the final score from deterministic checks when both signals exist.
CHECK_WEIGHT = 0.6
# LLM judges are lenient: about 70 % of verdicts were a perfect score. The judge score enters
# the final score as ``judge ** JUDGE_STRICTNESS``, so a "minor flaw" (4/5 = 0.75) counts 0.60,
# "partly right" (3/5 = 0.50) counts 0.29 and only a flawless answer keeps full credit.
JUDGE_STRICTNESS = 1.8
# The leaderboard weights prompts by difficulty (1 = easy ... 3 = hard) so that the many easy
# prompts every model solves cannot push the whole field against the ceiling.
DIFFICULTY_WEIGHTS: dict[int, float] = {1: 0.4, 2: 1.0, 3: 2.5}


# Prompts every model solves (or none does) say nothing about who is better. Each prompt's
# weight is also scaled by 4*p*(1-p), where p is the share of models scoring >= SOLVED_AT on
# it, never below INFO_FLOOR and only once enough models were measured on it.
SOLVED_AT = 90.0
INFO_FLOOR = 0.15
MIN_MODELS_FOR_INFO = 6


def prompt_information(prompt_means: dict[str, list[float]]) -> dict[str, float]:
    """Informativeness weight in [INFO_FLOOR, 1] per prompt id from per-model prompt means."""
    out: dict[str, float] = {}
    for pid, means in prompt_means.items():
        if len(means) < MIN_MODELS_FOR_INFO:
            out[pid] = 1.0
            continue
        p = sum(m >= SOLVED_AT for m in means) / len(means)
        out[pid] = max(INFO_FLOOR, 4 * p * (1 - p))
    return out


def strict_judge(score: float) -> float:
    """Judge score as it counts toward the final score (see ``JUDGE_STRICTNESS``)."""
    return float(min(max(score, 0.0), 1.0) ** JUDGE_STRICTNESS)


def judge_score(verdict: dict[str, Any]) -> float | None:
    """Map a parsed judge verdict to [0, 1]; None if it has no usable scores."""
    total = weight = 0.0
    for dim, w in DIMENSION_WEIGHTS.items():
        value = verdict.get(dim)
        if isinstance(value, (int, float)) and 1 <= value <= 5:
            total += w * (float(value) - 1) / 4
            weight += w
    if weight == 0:
        return None
    dims = total / weight
    rubric = verdict.get("rubric_met")
    if isinstance(rubric, list) and rubric and all(isinstance(r, bool) for r in rubric):
        return (1 - RUBRIC_SHARE) * dims + RUBRIC_SHARE * (sum(rubric) / len(rubric))
    return dims


def rating_from_score(score: float) -> float:
    """Legacy 1-10 rating for a [0, 1] judge score."""
    return round(1 + 9 * score, 2)


def final_score(
    auto: float | None,
    judge: float | None,
    success: bool = True,
    empty: bool = False,
    needs_judge: bool = False,
) -> float | None:
    """Final 0-100 score for one run; None while a needed signal is still missing.

    ``needs_judge`` marks prompts whose score blends checks with a judge verdict: until
    the judge has answered they stay unscored instead of counting the checks alone.
    """
    if not success or empty:
        return 0.0
    if needs_judge and judge is None:
        return None
    if judge is not None:
        judge = strict_judge(judge)
    if auto is not None and judge is not None:
        return round(100 * (CHECK_WEIGHT * auto + (1 - CHECK_WEIGHT) * judge), 2)
    if auto is not None:
        return round(100 * auto, 2)
    if judge is not None:
        return round(100 * judge, 2)
    return None


def dedupe_attempts(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the last attempt per (model, prompt, temperature, run).

    Resumed runs append a retry after the earlier failed record for the same key; only
    the final attempt may count, or the failure would be scored and hurt reliability.
    """
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for rec in records:
        key = (
            rec.get("model"),
            rec.get("prompt_id"),
            float(rec.get("temperature") or 0.0),
            int(rec.get("run_id") or 0),
        )
        latest.pop(key, None)  # re-insert so the order follows the final attempt
        latest[key] = rec
    return list(latest.values())


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _pct(values: list[float]) -> float | None:
    return round(100 * sum(values) / len(values), 1) if values else None


def _log_scale(value: float, worst: float, best: float) -> float:
    """Map ``value`` onto 0-100 on a log axis between ``worst`` and ``best``."""
    frac = (math.log(value) - math.log(worst)) / (math.log(best) - math.log(worst))
    return 100.0 * min(1.0, max(0.0, frac))


def speed_score(ttft: float | None, tokens_per_sec: float | None) -> float | None:
    """0-100 speed rating: half time-to-first-token, half decode throughput.

    Log scales: 10 tok/s -> 0 and 200 tok/s -> 100; 10 s TTFT -> 0 and 0.3 s -> 100.
    With only one component available that component is used alone.
    """
    parts = []
    if tokens_per_sec and tokens_per_sec > 0:
        parts.append(_log_scale(tokens_per_sec, 10.0, 200.0))
    if ttft and ttft > 0:
        parts.append(_log_scale(ttft, 10.0, 0.3))
    return round(statistics.fmean(parts), 1) if parts else None


def _ci95(values: list[float]) -> float:
    """Half-width of a normal-approximation 95% CI of the mean (0 for n < 2)."""
    if len(values) < 2:
        return 0.0
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def model_key(record: dict[str, Any]) -> str:
    name = str(record.get("model", ""))
    return name.split(":", 1)[1] if name.startswith("blablador:") else name


def _rescored(rec: dict[str, Any]) -> float | None:
    """Final score under the current policy, recomputed from the stored auto and judge scores.

    Older records carry a final score from an earlier (more lenient) judge mapping; the
    inputs are stored, so every record is put on the same footing here.
    """
    if rec.get("success") and rec.get("judge_score") is not None:
        recomputed = final_score(rec.get("auto_score"), rec["judge_score"])
        if recomputed is not None:
            return recomputed
    score = rec.get("final_score")
    if score is None and not rec.get("success"):
        return 0.0
    return None if score is None else float(score)


def leaderboard(  # noqa: C901
    records: list[dict[str, Any]],
    categories: dict[str, str] | None = None,
    difficulties: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate raw result records into ranked per-model rows.

    ``categories`` maps prompt id -> category for records that predate the
    ``category`` field. Unscored runs (final_score is None) are ignored for the
    score but still count toward coverage.
    """
    categories = categories or {}
    difficulties = difficulties or {}
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_model[model_key(rec)].append(rec)

    per_model_prompts: dict[str, dict[tuple[str, str], list[float]]] = {}
    for model, all_recs in by_model.items():
        per_prompt: dict[tuple[str, str], list[float]] = defaultdict(list)
        for rec in all_recs:
            if rec.get("category") == "speed":
                continue
            score = _rescored(rec)
            if score is None:
                continue
            cat = rec.get("category") or categories.get(rec.get("prompt_id", ""), "other")
            per_prompt[(cat, rec.get("prompt_id", ""))].append(float(score))
        per_model_prompts[model] = per_prompt
    prompt_means: dict[str, list[float]] = defaultdict(list)
    for per_prompt_scores in per_model_prompts.values():
        for (_cat, pid), vals in per_prompt_scores.items():
            prompt_means[pid].append(sum(vals) / len(vals))
    information = prompt_information(prompt_means)

    rows: list[dict[str, Any]] = []
    for model, all_recs in by_model.items():
        # Speed-probe runs measure speed only; they never enter the quality score.
        probes = [r for r in all_recs if r.get("category") == "speed"]
        recs = [r for r in all_recs if r.get("category") != "speed"]
        # per (category, prompt): average over replications / temperatures
        per_prompt = per_model_prompts[model]

        cat_scores: dict[str, list[tuple[float, float]]] = defaultdict(list)
        hard: list[float] = []
        for (cat, pid), vals in per_prompt.items():
            mean = sum(vals) / len(vals)
            level = difficulties.get(pid, 2)
            cat_scores[cat].append(
                (mean, DIFFICULTY_WEIGHTS.get(level, 1.0) * information.get(pid, 1.0))
            )
            if level >= 3:
                hard.append(mean)
        cat_means = {
            c: round(sum(m * w for m, w in v) / sum(w for _, w in v), 2)
            for c, v in cat_scores.items()
        }
        raw_means = [sum(m for m, _ in v) / len(v) for v in cat_scores.values()]
        if not cat_means:
            continue
        flat = [m for v in cat_scores.values() for m, _ in v]

        ok = [r for r in recs if r.get("success")]
        latencies = [r["latency_seconds"] for r in ok if r.get("latency_seconds") is not None]
        tps = [r["tokens_per_sec"] for r in ok if r.get("tokens_per_sec")]
        out_tok = [r["output_tokens"] for r in ok if r.get("output_tokens") is not None]
        auto = [r["auto_score"] for r in recs if r.get("auto_score") is not None]
        judged = [r["judge_score"] for r in recs if r.get("judge_score") is not None]
        probe_ok = [r for r in probes if r.get("success")]
        ttfts = [r["ttft_seconds"] for r in probe_ok if r.get("ttft_seconds")]
        probe_tps = [r["tokens_per_sec"] for r in probe_ok if r.get("tokens_per_sec")]
        ttft = statistics.median(ttfts) if ttfts else None
        decode_tps = (
            statistics.median(probe_tps)
            if probe_tps
            else (statistics.median(tps) if tps else None)
        )
        # Share of output spent thinking, over runs where the API revealed it.
        think = [r for r in ok if r.get("reasoning_tokens") is not None and r.get("output_tokens")]
        think_total = sum(r["reasoning_tokens"] for r in think)
        out_total = sum(r["output_tokens"] for r in think)
        rows.append(
            {
                "model": model,
                "score": round(sum(cat_means.values()) / len(cat_means), 2),
                "ci95": round(_ci95(flat), 2),
                "raw_score": round(sum(raw_means) / len(raw_means), 2) if raw_means else None,
                "hard_score": round(sum(hard) / len(hard), 2) if hard else None,
                "hard_prompts": len(hard),
                "categories": cat_means,
                "reliability": round(100 * len(ok) / len(recs), 1),
                "runs": len(recs),
                "prompts": len(per_prompt),
                "auto_score": _pct(auto),
                "judge_score": _pct(judged),
                "median_latency_s": round(statistics.median(latencies), 2) if latencies else None,
                "tokens_per_sec": round(statistics.median(tps), 1) if tps else None,
                "ttft_s": round(ttft, 2) if ttft is not None else None,
                "decode_tps": round(decode_tps, 1) if decode_tps is not None else None,
                "speed_score": speed_score(ttft, decode_tps),
                "reasoning_share": round(100 * think_total / out_total, 1) if out_total else None,
                "truncated_pct": round(
                    100 * sum(r.get("finish_reason") == "length" for r in recs) / len(recs), 1
                ),
                "avg_output_tokens": round(_mean([float(t) for t in out_tok]) or 0)
                if out_tok
                else None,
            }
        )
    rows.sort(key=lambda r: (-r["score"], r["model"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows
