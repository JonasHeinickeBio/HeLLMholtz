"""Judge verdicts survive an interrupted `hellm bench`, which writes one result file."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hellmholtz.benchmark.runner import BenchmarkResult, _load_resume
from hellmholtz.cli.benchmark import _bench_impl
from hellmholtz.core.prompts import Message, Prompt
from hellmholtz.reporting import load_results

PROMPTS = [
    Prompt(
        id=f"p{i}",
        category="reasoning",
        messages=[Message(role="user", content=f"question {i}")],
        rubric=["answers the question"],
    )
    for i in range(10)
]


class FakeJudge:
    def __init__(self, stop_after: int | None = None, error: type[BaseException] = RuntimeError):
        self.calls = 0
        self.stop_after = stop_after
        self.error = error

    def __call__(self, prompt, response, judge_model):
        self.calls += 1
        if self.stop_after is not None and self.calls > self.stop_after:
            raise self.error("stop")
        scores = ("correctness", "completeness", "instruction_following", "clarity")
        return {**dict.fromkeys(scores, 4), "judge": judge_model}


def _bench(judge: FakeJudge | None, resume: Path | None = None, speed_probe: bool = False) -> None:
    answer = MagicMock()
    answer.choices = [MagicMock()]
    answer.choices[0].message.content = "answer"
    answer.choices[0].finish_reason = "stop"
    answer.usage.prompt_tokens = 5
    answer.usage.completion_tokens = 7
    probe = BenchmarkResult(
        model="openai:a", prompt_id="speed-probe", latency_seconds=1.0, success=True, timestamp="t"
    )
    with (
        patch("hellmholtz.benchmark.runner.chat_raw", return_value=answer),
        patch("hellmholtz.benchmark.prompts.get_prompts_by_category", return_value=PROMPTS),
        patch("hellmholtz.client.check_model_availability", return_value=True),
        patch("hellmholtz.benchmark.evaluator.judge_one", judge),
        patch("hellmholtz.benchmark.speed.probe_models", return_value=[probe]),
    ):
        _bench_impl(
            models="openai:a",
            prompts_file=None,
            prompts_category=None,
            all_prompts=False,
            temperatures="0.2",
            max_tokens=None,
            replications=1,
            evaluate_with="openai:judge" if judge else None,
            system_prompt=None,
            resume=resume,
            judge_workers=1,
            speed_probe=speed_probe,
        )


def _one(pattern: str) -> Path:
    (path,) = Path("results").glob(pattern)
    return path


def _judged(path: Path) -> int:
    return sum(r.judge_score is not None for r in load_results(str(path)))


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_resume_skips_judged_results():
    with pytest.raises(BaseException):  # noqa: B017, PT011
        _bench(FakeJudge(stop_after=3))
    partial = _one("*.partial.jsonl")

    judge = FakeJudge()
    _bench(judge, resume=partial)

    assert judge.calls == 7
    assert _judged(_one("benchmark_*.json")) == 10


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_interrupt_writes_final_file(error, capsys):
    import typer

    with pytest.raises(typer.Exit if error is RuntimeError else error):
        _bench(FakeJudge(stop_after=3, error=error))

    final = _one("benchmark_*.json")
    partial = _one("*.partial.jsonl")
    assert final.name == partial.name.replace(".partial.jsonl", ".json")
    assert len(load_results(str(final))) == 10
    assert _judged(final) == 3
    assert f"--resume {partial}" in capsys.readouterr().err


@pytest.mark.parametrize("judged", [True, False])
def test_one_result_file_per_run(judged):
    _bench(FakeJudge() if judged else None, speed_probe=True)

    results = load_results(str(_one("benchmark_*.json")))
    assert [r.prompt_id for r in results].count("speed-probe") == 1
    assert sum(r.judge_score is not None for r in results) == (10 if judged else 0)


def _line(**changes) -> str:
    record = {
        "model": "openai:a",
        "prompt_id": "p0",
        "latency_seconds": 1.0,
        "success": True,
        "timestamp": "t",
        "temperature": 0.2,
        "run_id": 0,
        "response_text": "answer",
    }
    return json.dumps(record | changes) + "\n"


def test_last_line_wins(tmp_path):
    partial = tmp_path / "x.partial.jsonl"
    partial.write_text(
        _line()
        + _line(judge_score=0.75)
        + _line(prompt_id="p1")
        + _line(prompt_id="p1", success=False)
    )

    reusable = _load_resume(partial)

    assert [(key[1], r.judge_score) for key, r in reusable.items()] == [("p0", 0.75)]


def test_old_partial_file_loads(tmp_path):
    partial = tmp_path / "benchmark_old.partial.jsonl"
    partial.write_text("".join(_line(prompt_id=p.id) for p in PROMPTS) + '{"torn')

    judge = FakeJudge()
    _bench(judge, resume=partial)

    assert judge.calls == 10
    assert _judged(Path("results") / "benchmark_old.json") == 10
