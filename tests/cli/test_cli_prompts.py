"""Tests for ``hellm prompts`` and ``hellm bench --prompt-ref``."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from hellmholtz.cli import app

runner = CliRunner()

GREET = """
name: greet
description: Greet someone
versions:
  1:
    messages:
      - role: user
        content: "Say hello to {{ who }}"
  2:
    notes: Shorter
    messages:
      - role: user
        content: "Hi {{ who }}"
"""
PLAIN = """
name: plain
description: No variables
versions:
  1:
    messages:
      - role: user
        content: Say ok
"""


@pytest.fixture
def registry(tmp_path: Path) -> Path:
    (tmp_path / "greet.yaml").write_text(GREET)
    (tmp_path / "plain.yaml").write_text(PLAIN)
    return tmp_path


def invoke(*args: str):
    return runner.invoke(app, ["prompts", *args])


def test_list(registry):
    result = invoke("list", "--dir", str(registry))
    assert result.exit_code == 0
    assert "greet" in result.output
    assert "Greet someone" in result.output


def test_list_from_env(registry, monkeypatch):
    monkeypatch.setenv("HELLM_PROMPTS_DIR", str(registry))
    assert "plain" in invoke("list").output


def test_show(registry):
    result = invoke("show", "greet@1", "--dir", str(registry))
    assert result.exit_code == 0
    assert "greet@1  hash " in result.output
    assert "Variables: who" in result.output
    assert "Say hello to {{ who }}" in result.output
    assert "Shorter" in result.output


def test_show_unknown(registry):
    result = invoke("show", "nope", "--dir", str(registry))
    assert result.exit_code == 1
    assert "Available: greet, plain" in result.output


def test_render_json(registry):
    result = invoke("render", "greet", "--var", "who=a=b", "--json", "--dir", str(registry))
    assert result.exit_code == 0
    assert json.loads(result.output) == [{"role": "user", "content": "Hi a=b"}]


@pytest.mark.parametrize("extra", [[], ["--var", "who"], ["--var", "who=a", "--var", "who=b"]])
def test_render_bad_variables(registry, extra):
    result = invoke("render", "greet", *extra, "--dir", str(registry))
    assert result.exit_code == 1


@patch("hellmholtz.client.chat", return_value="hello Ada")
def test_run(mock_chat, registry):
    result = invoke(
        "run",
        "greet@1",
        "--model",
        "openai:gpt-4o",
        "--var",
        "who=Ada",
        "--temperature",
        "0.2",
        "--dir",
        str(registry),
    )
    assert result.exit_code == 0
    assert "hello Ada" in result.output
    mock_chat.assert_called_once_with(
        "openai:gpt-4o",
        [{"role": "user", "content": "Say hello to Ada"}],
        temperature=0.2,
        max_tokens=None,
        cache=None,
    )


@patch("hellmholtz.client.chat", return_value="ok")
def test_run_no_cache(mock_chat, registry):
    result = invoke(
        "run", "plain", "--model", "openai:gpt-4o", "--no-cache", "--dir", str(registry)
    )
    assert result.exit_code == 0, result.output
    assert mock_chat.call_args.kwargs["cache"] is False


def bench(registry: Path, *args: str):
    return runner.invoke(
        app,
        [
            "bench",
            "--models",
            "openai:gpt-4o",
            "--no-speed-probe",
            "--prompts-dir",
            str(registry),
            *args,
        ],
    )


@patch("hellmholtz.benchmark.runner.save_results")
@patch("hellmholtz.benchmark.run_benchmarks", return_value=[])
class TestBenchPromptRef:
    def test_only_registry_prompts(self, mock_bench, mock_save, registry):
        result = bench(
            registry,
            "--prompt-ref",
            "greet@1",
            "--prompt-ref",
            "plain",
            "--prompt-var",
            "who=Ada",
        )
        assert result.exit_code == 0, result.output
        prompts = mock_bench.call_args.args[1]
        assert [p.id for p in prompts] == ["greet@1", "plain@1"]
        assert prompts[0].user_message == "Say hello to Ada"
        assert "(hash " in prompts[0].description

    def test_added_to_selected_prompts(self, mock_bench, mock_save, registry):
        result = bench(registry, "--prompt-ref", "plain", "--prompts-category", "reasoning")
        assert result.exit_code == 0, result.output
        ids = [p.id for p in mock_bench.call_args.args[1]]
        assert len(ids) > 1
        assert ids[-1] == "plain@1"

    @pytest.mark.parametrize(
        "args",
        [
            ["--prompt-ref", "greet"],
            ["--prompt-ref", "plain", "--prompt-var", "who=Ada"],
            ["--prompt-ref", "plain", "--prompt-ref", "plain@1"],
            ["--prompt-var", "who=Ada"],
        ],
    )
    def test_errors_stop_before_the_run(self, mock_bench, mock_save, registry, args):
        result = bench(registry, *args)
        assert result.exit_code == 1
        mock_bench.assert_not_called()
