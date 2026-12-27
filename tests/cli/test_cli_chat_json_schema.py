"""Tests for `hellm chat --json-schema`."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from hellmholtz.cli import app


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def schema_file(tmp_path: Path) -> Path:
    path = tmp_path / "schema.json"
    path.write_text('{"type": "object", "required": ["name"]}', encoding="utf-8")
    return path


def invoke(runner: CliRunner, schema: Path, *extra: str):  # type: ignore[no-untyped-def]
    args = ["chat", "--model", "openai:gpt-4o", "--json-schema", str(schema), *extra, "hi"]
    return runner.invoke(app, args)


def test_prints_json(runner: CliRunner, schema_file: Path) -> None:
    with patch("hellmholtz.cli.chat.chat_structured", return_value={"name": "Köln"}) as m:
        result = invoke(runner, schema_file, "--max-tokens", "50")

    assert result.exit_code == 0
    assert result.output == '{\n  "name": "Köln"\n}\n'
    m.assert_called_once_with(
        "openai:gpt-4o",
        [{"role": "user", "content": "hi"}],
        {"type": "object", "required": ["name"]},
        temperature=0.7,
        max_tokens=50,
    )


@pytest.mark.parametrize(
    ("content", "expected"),
    [(None, "No such file"), ("{broken", "not valid JSON"), ("[1]", "JSON object")],
)
def test_bad_schema_file(
    runner: CliRunner, tmp_path: Path, content: str | None, expected: str
) -> None:
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")

    with patch("hellmholtz.cli.chat.chat_structured") as m:
        result = invoke(runner, path)

    assert result.exit_code == 1
    assert expected in result.output
    m.assert_not_called()


def test_rejects_fallback(runner: CliRunner, schema_file: Path) -> None:
    with patch("hellmholtz.cli.chat.chat_structured") as m:
        result = invoke(runner, schema_file, "--fallback", "ollama")

    assert result.exit_code == 1
    assert "cannot be combined with --fallback" in result.output
    m.assert_not_called()
