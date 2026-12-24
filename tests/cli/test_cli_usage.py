"""Tests for `hellm usage summary`."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from hellmholtz.cli import app

RECORD = {
    "timestamp": "2026-01-01T00:00:00+00:00",
    "model": "openai:m",
    "operation": "chat",
    "latency_seconds": 1.5,
    "prompt_tokens": 111,
    "completion_tokens": 222,
    "total_tokens": 333,
    "ok": True,
    "error_type": None,
}


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner(env={"COLUMNS": "200"})


@pytest.mark.parametrize("use_option", [True, False])
def test_summary(runner: CliRunner, tmp_path: Path, monkeypatch, use_option: bool) -> None:
    path = tmp_path / "usage.jsonl"
    path.write_text(json.dumps(RECORD) + "\n")
    args = ["usage", "summary"]
    if use_option:
        args += ["--file", str(path)]
    else:
        monkeypatch.setenv("HELLM_USAGE_LOG", str(path))

    result = runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    for expected in ("openai:m", "111", "222", "1.50"):
        assert expected in result.output


def test_no_log_configured(runner: CliRunner) -> None:
    result = runner.invoke(app, ["usage", "summary"])

    assert result.exit_code == 1
    assert "No usage log configured" in result.output


def test_missing_file(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(app, ["usage", "summary", "--file", str(tmp_path / "none.jsonl")])

    assert result.exit_code == 1
    assert "none.jsonl" in result.output
