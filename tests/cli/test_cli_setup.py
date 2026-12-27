"""Tests for `hellm setup setup`."""

from __future__ import annotations

from pathlib import Path
import stat
import sys

import pytest
from typer.testing import CliRunner

from hellmholtz.cli import app, setup

FAKE_KEY = "test-key-1234567890"

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config_dir = tmp_path / "hellmholtz"
    monkeypatch.setattr(setup, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(setup, "CONFIG_FILE", config_dir / ".env")
    return config_dir / ".env"


def run(*args: str) -> str:
    result = CliRunner().invoke(app, ["setup", "setup", *args])
    assert result.exit_code == 0, result.output
    return result.output


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_show_masks_key(config_file: Path) -> None:
    written = run("--api-key", FAKE_KEY, "--base-url", "https://example.invalid/v1")
    shown = run("--show")

    assert FAKE_KEY not in written + shown
    assert "test-key" not in shown
    assert "123456" not in shown
    assert 'BLABLADOR_API_KEY="***7890"' in shown
    assert 'BLABLADOR_API_BASE="https://example.invalid/v1"' in shown


def test_show_masks_other_values_and_skips_comments(config_file: Path) -> None:
    config_file.parent.mkdir()
    config_file.write_text(
        f"# old: {FAKE_KEY}\n"
        f"# BLABLADOR_API_KEY={FAKE_KEY}\n"
        f"export OPENAI_API_KEY='{FAKE_KEY}'\n"
        "SHORT_TOKEN=abc12345\n"
        f"{FAKE_KEY}\n"
    )

    shown = run("--show")

    assert FAKE_KEY not in shown
    assert 'OPENAI_API_KEY="***7890"' in shown
    assert 'SHORT_TOKEN="***"' in shown


@posix_only
def test_config_file_mode(config_file: Path) -> None:
    run("--api-key", FAKE_KEY)

    assert mode(config_file) == 0o600
    assert mode(config_file.parent) == 0o700


@posix_only
def test_existing_file_mode_is_corrected(config_file: Path) -> None:
    config_file.parent.mkdir()
    config_file.parent.chmod(0o755)
    config_file.write_text("")
    config_file.chmod(0o644)

    run("--api-key", FAKE_KEY)

    assert mode(config_file) == 0o600
    assert mode(config_file.parent) == 0o700


def test_unknown_lines_are_kept(config_file: Path) -> None:
    config_file.parent.mkdir()
    config_file.write_text(
        "# my note\nHELLM_OLLAMA_MODEL=x\nexport BLABLADOR_API_KEY=old\n"
        'AISUITE_DEFAULT_MODELS="a"\n'
    )

    output = run("--api-key", FAKE_KEY)

    assert FAKE_KEY not in output
    assert config_file.read_text() == (
        "# my note\nHELLM_OLLAMA_MODEL=x\n"
        f'BLABLADOR_API_KEY="{FAKE_KEY}"\n'
        'AISUITE_DEFAULT_MODELS="a"\n'
    )


def test_placeholder_is_replaced_by_value(config_file: Path) -> None:
    run()
    run("--api-key", FAKE_KEY)

    text = config_file.read_text()
    assert f'BLABLADOR_API_KEY="{FAKE_KEY}"' in text
    assert "your-api-key-here" not in text
