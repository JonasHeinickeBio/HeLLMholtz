"""
Tests for integration functionality.

This module contains comprehensive tests for integration modules,
including LM Evaluation Harness and LiteLLM proxy functionality.
"""

import sys
from unittest.mock import MagicMock, patch

import pytest

# Mock lm_eval, if it is not installed, before importing the integration module
try:
    import lm_eval  # noqa: F401
except ImportError:
    sys.modules["lm_eval"] = MagicMock()
    sys.modules["lm_eval.utils"] = MagicMock()

from hellmholtz.integrations.litellm import start_proxy
from hellmholtz.integrations.lm_eval import run_lm_eval


class TestLmEvalIntegration:
    """Test suite for LM Evaluation Harness integration."""

    def test_run_lm_eval_missing_dependency(self) -> None:
        """Test that run_lm_eval raises SystemExit when lm_eval is not available."""
        with patch("hellmholtz.integrations.lm_eval.lm_eval", None), pytest.raises(SystemExit):
            run_lm_eval("openai:gpt-4o", ["mmlu"])

    @pytest.mark.parametrize(
        ("model", "tasks"),
        [
            ("openai:gpt-4o", ["mmlu"]),
            ("anthropic:claude-3-sonnet-20240229", ["mmlu", "hellaswag", "winogrande"]),
            ("google:gemini-pro", ["mmlu"]),
            ("ollama:llama3", []),
        ],
    )
    def test_run_lm_eval_uses_adapter(self, model: str, tasks: list[str]) -> None:
        """A provider model is handed to lm-eval as the package's adapter."""
        evaluate = MagicMock(return_value=None)

        with (
            patch("hellmholtz.integrations.lm_eval.lm_eval", MagicMock()),
            patch("hellmholtz.integrations.lm_eval.simple_evaluate", evaluate),
            patch("hellmholtz.integrations.lm_eval.HellmLM", create=True) as adapter,
        ):
            run_lm_eval(model, tasks)

        adapter.assert_called_once_with(model)
        assert evaluate.call_args.kwargs["model"] is adapter.return_value
        assert evaluate.call_args.kwargs["tasks"] == tasks

    def test_run_lm_eval_without_provider(self) -> None:
        """A name without a provider is passed to lm-eval unchanged."""
        evaluate = MagicMock(return_value=None)

        with (
            patch("hellmholtz.integrations.lm_eval.lm_eval", MagicMock()),
            patch("hellmholtz.integrations.lm_eval.simple_evaluate", evaluate),
        ):
            run_lm_eval("hf", ["mmlu"])

        assert evaluate.call_args.kwargs["model"] == "hf"


class TestLiteLLMIntegration:
    """Test suite for LiteLLM proxy integration."""

    @patch("subprocess.run")
    def test_start_proxy_basic_functionality(self, mock_subprocess: MagicMock) -> None:
        """Test basic proxy start functionality."""
        start_proxy("ollama:llama3", port=5000)

        mock_subprocess.assert_called_once()
        cmd = mock_subprocess.call_args[0][0]

        assert "litellm" in cmd
        assert "--model" in cmd
        assert "ollama:llama3" in cmd
        assert "--port" in cmd
        assert "5000" in cmd

    @patch("subprocess.run")
    def test_start_proxy_different_models(self, mock_subprocess: MagicMock) -> None:
        """Test proxy start with different model specifications."""
        test_cases = [
            ("openai:gpt-4o", 8000),
            ("anthropic:claude-3-sonnet-20240229", 9000),
            ("ollama:llama3.2:3b", 7000),
        ]

        for model_spec, port in test_cases:
            mock_subprocess.reset_mock()
            start_proxy(model_spec, port=port)

            cmd = mock_subprocess.call_args[0][0]
            assert model_spec in cmd
            assert str(port) in cmd

    @patch("subprocess.run")
    def test_start_proxy_default_port(self, mock_subprocess: MagicMock) -> None:
        """Test proxy start with default port."""
        start_proxy("openai:gpt-4o")

        cmd = mock_subprocess.call_args[0][0]
        assert "4000" in cmd  # Default port

    @patch("subprocess.run")
    def test_start_proxy_command_structure(self, mock_subprocess: MagicMock) -> None:
        """Test that the proxy command has the correct structure."""
        start_proxy("ollama:llama3", port=5000)

        cmd = mock_subprocess.call_args[0][0]

        # Command should be a list
        assert isinstance(cmd, list)

        # Should start with litellm
        assert cmd[0] == "litellm"

        # Should contain model and port arguments
        assert "--model" in cmd
        assert "--port" in cmd

        # Find the model argument
        model_idx = cmd.index("--model")
        assert cmd[model_idx + 1] == "ollama:llama3"

        # Find the port argument
        port_idx = cmd.index("--port")
        assert cmd[port_idx + 1] == "5000"

    @patch("subprocess.run")
    @patch("subprocess.Popen")
    def test_start_proxy_background_process(
        self, mock_popen: MagicMock, mock_run: MagicMock
    ) -> None:
        """Test that proxy starts as a background process."""
        # Note: Current implementation uses subprocess.run, not Popen
        # This test documents the current behavior
        start_proxy("ollama:llama3", port=5000)

        mock_run.assert_called_once()
        # Verify it's not using Popen for background execution
        mock_popen.assert_not_called()

    @patch("subprocess.run")
    def test_start_proxy_complex_model_specs(self, mock_subprocess: MagicMock) -> None:
        """Test proxy start with complex model specifications."""
        complex_models = [
            "blablador:Ministral-3-14B-Instruct-2512",
            "openai:gpt-4o-mini",
            "anthropic:claude-3-5-sonnet-20241022",
        ]

        for model_spec in complex_models:
            mock_subprocess.reset_mock()
            start_proxy(model_spec, port=6000)

            cmd = mock_subprocess.call_args[0][0]
            assert model_spec in cmd
