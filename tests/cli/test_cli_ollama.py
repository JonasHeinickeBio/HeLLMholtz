"""Tests for `hellm ollama` and `hellm chat --fallback`."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from hellmholtz.cli import app
from hellmholtz.client import FallbackError, FallbackResult
from hellmholtz.providers.ollama import OllamaUnavailableError


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


class TestOllamaStatus:
    def test_running(self, runner: CliRunner) -> None:
        with patch("hellmholtz.cli.ollama.ollama.list_models", return_value=["a", "b"]):
            result = runner.invoke(app, ["ollama", "status"])
        assert result.exit_code == 0
        assert "running" in result.output
        assert "2 model(s)" in result.output

    def test_unavailable(self, runner: CliRunner) -> None:
        with patch(
            "hellmholtz.cli.ollama.ollama.list_models",
            side_effect=OllamaUnavailableError("not reachable"),
        ):
            result = runner.invoke(app, ["ollama", "status"])
        assert result.exit_code == 1
        assert "unavailable" in result.output


class TestOllamaModels:
    def test_lists_qualified(self, runner: CliRunner) -> None:
        with patch("hellmholtz.cli.ollama.ollama.list_models", return_value=["llama3.2:3b"]):
            result = runner.invoke(app, ["ollama", "models"])
        assert result.exit_code == 0
        assert "ollama:llama3.2:3b" in result.output

    def test_error(self, runner: CliRunner) -> None:
        with patch(
            "hellmholtz.cli.ollama.ollama.list_models",
            side_effect=OllamaUnavailableError("down"),
        ):
            result = runner.invoke(app, ["ollama", "models"])
        assert result.exit_code == 1
        assert "down" in result.output


class TestOllamaChat:
    def test_chat(self, runner: CliRunner) -> None:
        with patch("hellmholtz.cli.ollama.ollama_chat", return_value="pong") as m:
            result = runner.invoke(app, ["ollama", "chat", "ping", "--model", "llama3.2"])
        assert result.exit_code == 0
        assert "pong" in result.output
        m.assert_called_once_with("ping", model="llama3.2", temperature=0.7)

    def test_chat_error(self, runner: CliRunner) -> None:
        with patch(
            "hellmholtz.cli.ollama.ollama_chat", side_effect=OllamaUnavailableError("down")
        ):
            result = runner.invoke(app, ["ollama", "chat", "ping"])
        assert result.exit_code == 1


class TestOllamaPull:
    @pytest.mark.parametrize("name", ["llama3.2:3b", "ollama:llama3.2:3b"])
    def test_prints_each_step_once(self, runner: CliRunner, name: str) -> None:
        def fake_pull(model: str, on_progress) -> None:
            on_progress("pulling abc", 1, 10)
            on_progress("pulling abc", 10, 10)
            on_progress("success", None, None)

        with patch("hellmholtz.cli.ollama.ollama.pull_model", side_effect=fake_pull) as m:
            result = runner.invoke(app, ["ollama", "pull", name])
        assert result.exit_code == 0
        assert m.call_args.args == ("llama3.2:3b",)
        assert result.output.count("pulling abc") == 1
        assert "Pulled ollama:llama3.2:3b" in result.output

    def test_terminal_progress_bar(self, runner: CliRunner) -> None:
        def fake_pull(model: str, on_progress) -> None:
            on_progress("pulling abc", 5, 10)
            on_progress("success", None, None)

        with (
            patch("hellmholtz.cli.ollama.Console", lambda: Console(force_terminal=True)),
            patch("hellmholtz.cli.ollama.ollama.pull_model", side_effect=fake_pull),
        ):
            result = runner.invoke(app, ["ollama", "pull", "a"])
        assert result.exit_code == 0
        assert "pulling abc" in result.output

    def test_error(self, runner: CliRunner) -> None:
        with patch(
            "hellmholtz.cli.ollama.ollama.pull_model",
            side_effect=OllamaUnavailableError("no such model"),
        ):
            result = runner.invoke(app, ["ollama", "pull", "nope"])
        assert result.exit_code == 1
        assert "no such model" in result.output
        assert "Pulled" not in result.output


class TestOllamaRm:
    def test_declined(self, runner: CliRunner) -> None:
        with patch("hellmholtz.cli.ollama.ollama.delete_model") as m:
            result = runner.invoke(app, ["ollama", "rm", "a:1b"], input="n\n")
        assert result.exit_code == 1
        m.assert_not_called()

    def test_confirmed(self, runner: CliRunner) -> None:
        with patch("hellmholtz.cli.ollama.ollama.delete_model") as m:
            result = runner.invoke(app, ["ollama", "rm", "ollama:a:1b"], input="y\n")
        assert result.exit_code == 0
        m.assert_called_once_with("a:1b")

    def test_yes_skips_question(self, runner: CliRunner) -> None:
        with patch("hellmholtz.cli.ollama.ollama.delete_model") as m:
            result = runner.invoke(app, ["ollama", "rm", "a", "--yes"])
        assert result.exit_code == 0
        assert "?" not in result.output
        m.assert_called_once_with("a")

    def test_not_installed(self, runner: CliRunner) -> None:
        with patch(
            "hellmholtz.cli.ollama.ollama.delete_model",
            side_effect=OllamaUnavailableError("not installed"),
        ):
            result = runner.invoke(app, ["ollama", "rm", "a", "--yes"])
        assert result.exit_code == 1
        assert "not installed" in result.output


class TestOllamaShow:
    def test_show(self, runner: CliRunner) -> None:
        details = {"family": "llama", "context_length": None}
        with patch("hellmholtz.cli.ollama.ollama.show_model", return_value=details) as m:
            result = runner.invoke(app, ["ollama", "show", "ollama:a:1b"])
        assert result.exit_code == 0
        m.assert_called_once_with("a:1b")
        assert "family: llama" in result.output
        assert "context length: unknown" in result.output

    def test_error(self, runner: CliRunner) -> None:
        with patch(
            "hellmholtz.cli.ollama.ollama.show_model",
            side_effect=OllamaUnavailableError("not installed"),
        ):
            result = runner.invoke(app, ["ollama", "show", "a"])
        assert result.exit_code == 1


class TestBenchLocal:
    def _bench(self, runner: CliRunner, *args: str, installed: list[str] | None = None):
        with (
            patch(
                "hellmholtz.providers.ollama.list_models",
                return_value=["a:1b", "b"] if installed is None else installed,
            ),
            patch("hellmholtz.benchmark.run_benchmarks", return_value=[]) as bench,
            patch("hellmholtz.benchmark.runner.save_results"),
        ):
            result = runner.invoke(app, ["bench", "--no-speed-probe", *args])
        return result, bench

    def test_installed_models_only(self, runner: CliRunner) -> None:
        result, bench = self._bench(runner, "--local")
        assert result.exit_code == 0, result.output
        assert bench.call_args.args[0] == ["ollama:a:1b", "ollama:b"]

    def test_combines_with_models(self, runner: CliRunner) -> None:
        result, bench = self._bench(runner, "--local", "--models", "openai:gpt-4o,ollama:b")
        assert result.exit_code == 0, result.output
        assert bench.call_args.args[0] == ["openai:gpt-4o", "ollama:b", "ollama:a:1b"]

    def test_no_models_installed(self, runner: CliRunner) -> None:
        result, bench = self._bench(runner, "--local", installed=[])
        assert result.exit_code == 1
        assert "No models installed" in result.output
        bench.assert_not_called()

    def test_no_server(self, runner: CliRunner) -> None:
        with (
            patch(
                "hellmholtz.providers.ollama.list_models",
                side_effect=OllamaUnavailableError("not reachable"),
            ),
            patch("hellmholtz.benchmark.run_benchmarks") as bench,
        ):
            result = runner.invoke(app, ["bench", "--local", "--models", "openai:gpt-4o"])
        assert result.exit_code == 1
        assert "not reachable" in result.output
        bench.assert_not_called()


class TestChatFallbackFlag:
    def test_without_flag_uses_plain_chat(self, runner: CliRunner) -> None:
        with (
            patch("hellmholtz.cli.chat.chat", return_value="plain") as plain,
            patch("hellmholtz.cli.chat.chat_with_fallback_detailed") as fb,
        ):
            result = runner.invoke(app, ["chat", "--model", "a:b", "hi"])
        assert result.exit_code == 0
        assert "plain" in result.output
        plain.assert_called_once()
        fb.assert_not_called()

    def test_flag_uses_fallback_and_notes_switch(self, runner: CliRunner) -> None:
        res = FallbackResult(text="local", model="ollama:m", attempts=[("a:b", "503")])
        with patch("hellmholtz.cli.chat.chat_with_fallback_detailed", return_value=res) as fb:
            result = runner.invoke(app, ["chat", "--model", "a:b", "-f", "ollama", "-f", "m", "hi"])
        assert result.exit_code == 0
        assert "local" in result.output
        assert "answered by ollama:m" in result.output
        assert fb.call_args.kwargs["fallbacks"] == ["ollama", "m"]

    def test_flag_no_note_when_primary_answers(self, runner: CliRunner) -> None:
        res = FallbackResult(text="primary", model="a:b")
        with patch("hellmholtz.cli.chat.chat_with_fallback_detailed", return_value=res):
            result = runner.invoke(app, ["chat", "--model", "a:b", "--fallback", "ollama", "hi"])
        assert result.exit_code == 0
        assert "answered by" not in result.output

    def test_all_fail_exits_nonzero(self, runner: CliRunner) -> None:
        err = FallbackError([("a:b", "down"), ("ollama", "not reachable")])
        with patch("hellmholtz.cli.chat.chat_with_fallback_detailed", side_effect=err):
            result = runner.invoke(app, ["chat", "--model", "a:b", "-f", "ollama", "hi"])
        assert result.exit_code == 1
        assert "All models failed" in result.output
