"""
Tests for configuration functionality.

This module contains comprehensive tests for the configuration system,
including environment variable parsing, default values, and settings validation.
"""

from collections.abc import Iterator
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from hellmholtz.core import config
from hellmholtz.core.config import USER_CONFIG_FILE, get_settings, _load_user_config


class TestSettings:
    """Test suite for Settings dataclass and configuration."""

    def test_settings_default_values(self) -> None:
        """Test default values when no environment variables are set."""
        with patch.dict(os.environ, {}, clear=True):
            settings = get_settings()

            assert settings.default_models == []
            assert settings.timeout_seconds == 30.0
            assert settings.blablador_api_key is None
            assert settings.blablador_base_url == "https://api.blablador.fz-juelich.de/v1"

    def test_settings_env_override_default_models(self) -> None:
        """Test overriding default_models via environment variable."""
        env_vars = {
            "AISUITE_DEFAULT_MODELS": "openai:gpt-4o,anthropic:claude-3-sonnet-20240229,ollama:llama3"
        }
        with patch.dict(os.environ, env_vars, clear=True):
            settings = get_settings()
            expected_models = [
                "openai:gpt-4o",
                "anthropic:claude-3-sonnet-20240229",
                "ollama:llama3",
            ]
            assert settings.default_models == expected_models

    def test_settings_env_override_blablador_config(self) -> None:
        """Test overriding Blablador configuration via environment variables."""
        env_vars = {
            "BLABLADOR_API_KEY": "test-api-key-123",
            "BLABLADOR_API_BASE": "https://api.blablador.example.com/v1",
        }
        with patch.dict(os.environ, env_vars, clear=True):
            settings = get_settings()
            assert settings.blablador_api_key == "test-api-key-123"
            assert settings.blablador_base_url == "https://api.blablador.example.com/v1"

    def test_settings_env_override_timeout(self) -> None:
        """Test overriding timeout via environment variable."""
        env_vars = {"HELMHOLTZ_TIMEOUT_SECONDS": "120.5"}
        with patch.dict(os.environ, env_vars, clear=True):
            settings = get_settings()
            assert settings.timeout_seconds == 120.5

    def test_settings_env_override_all_variables(self) -> None:
        """Test overriding all settings via environment variables."""
        env_vars = {
            "AISUITE_DEFAULT_MODELS": "openai:gpt-4o,blablador:test-model",
            "HELMHOLTZ_TIMEOUT_SECONDS": "60.0",
            "BLABLADOR_API_KEY": "secret-key",
            "BLABLADOR_API_BASE": "https://custom.api.com",
        }
        with patch.dict(os.environ, env_vars, clear=True):
            settings = get_settings()

            assert settings.default_models == ["openai:gpt-4o", "blablador:test-model"]
            assert settings.timeout_seconds == 60.0
            assert settings.blablador_api_key == "secret-key"
            assert settings.blablador_base_url == "https://custom.api.com"

    def test_settings_empty_env_values(self) -> None:
        """Test behavior with empty environment variable values."""
        env_vars = {
            "AISUITE_DEFAULT_MODELS": "",
            "BLABLADOR_API_KEY": "",
            "BLABLADOR_API_BASE": "",
        }
        with patch.dict(os.environ, env_vars, clear=True):
            settings = get_settings()

            assert settings.default_models == []
            assert settings.blablador_api_key == ""
            # an empty base URL must not override the public default endpoint
            assert settings.blablador_base_url == "https://api.blablador.fz-juelich.de/v1"

    def test_settings_whitespace_handling(self) -> None:
        """Test that whitespace in environment variables is handled properly."""
        env_vars = {
            "AISUITE_DEFAULT_MODELS": " openai:gpt-4o , anthropic:claude-3-sonnet-20240229 "
        }
        with patch.dict(os.environ, env_vars, clear=True):
            settings = get_settings()
            # Implementation strips whitespace from individual models
            expected = ["openai:gpt-4o", "anthropic:claude-3-sonnet-20240229"]
            assert settings.default_models == expected

    def test_settings_numeric_timeout_conversion(self) -> None:
        """Test that timeout values are properly converted to float."""
        test_cases = [("30", 30.0), ("30.5", 30.5), ("0", 0.0), ("300.99", 300.99)]

        for env_value, expected in test_cases:
            env_vars = {"HELMHOLTZ_TIMEOUT_SECONDS": env_value}
            with patch.dict(os.environ, env_vars, clear=True):
                settings = get_settings()
                assert settings.timeout_seconds == expected

    def test_settings_singleton_behavior(self) -> None:
        """Test that get_settings returns different instances (no caching)."""
        with patch.dict(os.environ, {}, clear=True):
            settings1 = get_settings()
            settings2 = get_settings()

            # Should be different instances since no caching is used
            assert settings1 is not settings2
            # But they should have the same values
            assert settings1.default_models == settings2.default_models

    def test_settings_mutability(self) -> None:
        """Test that Settings instances are mutable."""
        with patch.dict(os.environ, {}, clear=True):
            settings = get_settings()

            # Should be able to modify attributes
            original_timeout = settings.timeout_seconds
            settings.timeout_seconds = 60.0
            assert settings.timeout_seconds == 60.0
            assert settings.timeout_seconds != original_timeout

    @pytest.mark.parametrize(
        "env_var,value,expected",
        [
            ("HELMHOLTZ_TIMEOUT_SECONDS", "30.0", 30.0),
            ("HELMHOLTZ_TIMEOUT_SECONDS", "60", 60.0),
        ],
    )
    def test_settings_timeout_values(self, env_var: str, value: str, expected: float) -> None:
        """Test various timeout value configurations."""
        env_vars = {env_var: value}
        with patch.dict(os.environ, env_vars, clear=True):
            settings = get_settings()

            assert settings.timeout_seconds == expected

    def test_settings_complex_model_list(self) -> None:
        """Test parsing complex model lists with various formats."""
        env_vars = {
            "AISUITE_DEFAULT_MODELS": "openai:gpt-4o,blablador:Ministral-3-14B-Instruct-2512,anthropic:claude-3-5-sonnet-20241022,ollama:llama3.2:3b"
        }
        with patch.dict(os.environ, env_vars, clear=True):
            settings = get_settings()

            expected_models = [
                "openai:gpt-4o",
                "blablador:Ministral-3-14B-Instruct-2512",
                "anthropic:claude-3-5-sonnet-20241022",
                "ollama:llama3.2:3b",
            ]
            assert settings.default_models == expected_models

    def test_user_config_file_path(self) -> None:
        """Test that USER_CONFIG_FILE points to correct location."""
        expected_path = Path.home() / ".config" / "hellmholtz" / ".env"
        assert str(USER_CONFIG_FILE) == str(expected_path)


@pytest.fixture
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """A temporary home, user file and environment; nothing real is read."""
    home = tmp_path / "home"
    home.mkdir()
    # load_dotenv writes to os.environ, so restore all of it afterwards.
    with patch.dict(os.environ):
        for name in ("HELLM_ENV_FILE", "SOME_API_KEY", "SOME_MODEL", "HELLM_OLLAMA_MODEL"):
            os.environ.pop(name, None)
        os.environ["HOME"] = str(home)
        monkeypatch.setattr(config, "USER_CONFIG_FILE", tmp_path / "user.env")
        monkeypatch.setattr(config, "_loaded_env_files", [])
        yield home


@pytest.fixture
def project_dir(monkeypatch: pytest.MonkeyPatch, home: Path) -> Path:
    """A project below the temporary home, used as the working directory."""
    project = home / "project"
    (project / ".git").mkdir(parents=True)
    monkeypatch.chdir(project)
    return project


class TestLoadUserConfig:
    """Test suite for _load_user_config .env loading behavior."""

    def test_empty_env_value_does_not_clobber_real_env(
        self, monkeypatch: pytest.MonkeyPatch, project_dir: Path
    ) -> None:
        """A real (non-empty) environment variable survives an empty .env
        placeholder - e.g. ``OPENAI_API_KEY=""`` must not wipe out a key
        exported in the shell (critical for ``hellm proxy`` upstream keys)."""
        (project_dir / ".env").write_text("SOME_API_KEY=\n")
        monkeypatch.setenv("SOME_API_KEY", "real-key")

        _load_user_config()

        assert os.environ["SOME_API_KEY"] == "real-key"

    def test_nonempty_env_value_still_overrides(
        self, monkeypatch: pytest.MonkeyPatch, project_dir: Path
    ) -> None:
        """A non-empty project .env value still replaces the environment
        value (documented precedence: project .env > user config)."""
        (project_dir / ".env").write_text("SOME_API_KEY=from-dotenv\n")
        monkeypatch.setenv("SOME_API_KEY", "from-shell")

        _load_user_config()

        assert os.environ["SOME_API_KEY"] == "from-dotenv"

    def test_missing_variable_filled_from_env_file(
        self, monkeypatch: pytest.MonkeyPatch, project_dir: Path
    ) -> None:
        """Variables absent from the environment are loaded from the project
        .env as before."""
        (project_dir / ".env").write_text("SOME_MODEL=openai:gpt-4o\n")
        monkeypatch.delenv("SOME_MODEL", raising=False)

        _load_user_config()

        assert os.environ["SOME_MODEL"] == "openai:gpt-4o"


class TestOrder:
    """Each level of the order, as documented in docs/configuration.md."""

    def test_default_when_nothing_is_set(self, project_dir: Path) -> None:
        _load_user_config()

        assert get_settings().ollama_model is None
        assert config.loaded_env_files() == []

    def test_user_file_beats_default(self, project_dir: Path) -> None:
        config.USER_CONFIG_FILE.write_text("HELLM_OLLAMA_MODEL=user\n")

        _load_user_config()

        assert get_settings().ollama_model == "user"

    def test_shell_beats_user_file(self, project_dir: Path) -> None:
        config.USER_CONFIG_FILE.write_text("HELLM_OLLAMA_MODEL=user\n")
        os.environ["HELLM_OLLAMA_MODEL"] = "shell"

        _load_user_config()

        assert get_settings().ollama_model == "shell"

    def test_project_file_beats_shell_and_user_file(self, project_dir: Path) -> None:
        config.USER_CONFIG_FILE.write_text("HELLM_OLLAMA_MODEL=user\n")
        os.environ["HELLM_OLLAMA_MODEL"] = "shell"
        (project_dir / ".env").write_text("HELLM_OLLAMA_MODEL=project\n")

        _load_user_config()

        assert get_settings().ollama_model == "project"
        assert config.loaded_env_files() == [config.USER_CONFIG_FILE, project_dir / ".env"]

    def test_empty_project_value_hides_user_value(self, project_dir: Path) -> None:
        config.USER_CONFIG_FILE.write_text("HELLM_OLLAMA_MODEL=user\n")
        (project_dir / ".env").write_text("HELLM_OLLAMA_MODEL=\n")

        _load_user_config()

        assert get_settings().ollama_model is None

    def test_empty_shell_value_hides_user_value(self, project_dir: Path) -> None:
        config.USER_CONFIG_FILE.write_text("HELLM_OLLAMA_MODEL=user\n")
        os.environ["HELLM_OLLAMA_MODEL"] = ""

        _load_user_config()

        assert get_settings().ollama_model is None


class TestFindProjectEnv:
    def test_found_in_a_parent(self, project_dir: Path) -> None:
        (project_dir / ".env").write_text("")
        nested = project_dir / "a" / "b"
        nested.mkdir(parents=True)

        assert config.find_project_env(nested) == project_dir / ".env"

    @pytest.mark.parametrize("marker", [".git", "pyproject.toml"])
    def test_stops_at_project_root(self, home: Path, marker: str) -> None:
        (home / ".env").write_text("")
        project = home / "project"
        project.mkdir()
        (project / marker).touch()

        assert config.find_project_env(project) is None

    def test_stops_at_home(self, home: Path) -> None:
        (home.parent / ".env").write_text("")
        work = home / "work"
        work.mkdir()

        assert config.find_project_env(work) is None

    def test_env_file_variable_replaces_the_search(self, project_dir: Path) -> None:
        (project_dir / ".env").write_text("HELLM_OLLAMA_MODEL=found\n")
        other = project_dir / "other.env"
        other.write_text("HELLM_OLLAMA_MODEL=named\n")
        os.environ["HELLM_ENV_FILE"] = str(other)

        _load_user_config()

        assert get_settings().ollama_model == "named"
        assert config.loaded_env_files() == [other]

    def test_empty_env_file_variable_keeps_the_search(self, project_dir: Path) -> None:
        (project_dir / ".env").write_text("HELLM_OLLAMA_MODEL=found\n")
        os.environ["HELLM_ENV_FILE"] = ""

        _load_user_config()

        assert get_settings().ollama_model == "found"

    def test_missing_env_file_warns(
        self, project_dir: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        os.environ["HELLM_ENV_FILE"] = str(project_dir / "absent.env")

        _load_user_config()

        assert "absent.env" in caplog.text
        assert config.loaded_env_files() == []

    def test_unreadable_file_warns_without_content(
        self, project_dir: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        (project_dir / ".env").write_bytes(b"SOME_API_KEY=not-utf8-\xff\n")

        _load_user_config()

        assert str(project_dir / ".env") in caplog.text
        assert "not-utf8" not in caplog.text
        assert config.loaded_env_files() == []


def test_installed_package_reads_env_of_working_directory(home: Path, tmp_path: Path) -> None:
    project = home / "project"
    project.mkdir()
    (project / ".env").write_text("HELLM_OLLAMA_MODEL=x\n")
    # A script file, because python-dotenv treats ``python -c`` as interactive.
    script = tmp_path / "show_model.py"
    script.write_text(
        "from hellmholtz.core.config import get_settings\nprint(get_settings().ollama_model)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(config.__file__).parents[2])}

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "x"


class TestOllamaSettings:
    """Ollama and fallback-chain settings."""

    def test_defaults(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = get_settings()
        assert settings.ollama_base_url is None
        assert settings.ollama_model is None
        assert settings.fallback_models == []

    def test_from_env(self) -> None:
        env_vars = {
            "OLLAMA_API_URL": "http://gpu-box:11434",
            "HELLM_OLLAMA_MODEL": "llama3.2:3b",
            "HELLM_FALLBACK_MODELS": " openai:gpt-4o , ollama , ,llama3.2:3b",
        }
        with patch.dict(os.environ, env_vars, clear=True):
            settings = get_settings()
        assert settings.ollama_base_url == "http://gpu-box:11434"
        assert settings.ollama_model == "llama3.2:3b"
        assert settings.fallback_models == ["openai:gpt-4o", "ollama", "llama3.2:3b"]

    def test_empty_values_are_unset(self) -> None:
        env_vars = {"OLLAMA_API_URL": "", "HELLM_OLLAMA_MODEL": ""}
        with patch.dict(os.environ, env_vars, clear=True):
            settings = get_settings()
        assert settings.ollama_base_url is None
        assert settings.ollama_model is None
