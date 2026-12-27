"""Chat command group."""

import json
import logging
from pathlib import Path
from typing import Any

import typer

from hellmholtz.client import chat, chat_with_fallback_detailed
from hellmholtz.core.structured import chat_structured

logger = logging.getLogger(__name__)

# Module-level constant for the typer option (avoid B008 - function calls in defaults)
_FALLBACK_OPTION = typer.Option(
    None,
    "--fallback",
    "-f",
    help=(
        "Model to try if --model fails; repeatable. Use 'ollama' for the "
        "local default or a bare Ollama name such as llama3.2:3b"
    ),
)
_JSON_SCHEMA_OPTION = typer.Option(
    None,
    "--json-schema",
    help="JSON Schema file; print an answer that matches it as JSON",
)


def _load_schema(path: Path) -> dict[str, Any]:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"Schema file {path} is not valid JSON: {e}") from e
    if not isinstance(schema, dict):
        raise ValueError(f"Schema file {path} must contain a JSON object")
    return schema


def register_chat_commands(app: typer.Typer) -> None:
    """Register chat commands to the app."""

    @app.command(name="chat")
    def chat_cmd(
        model: str = typer.Option(..., help="Model name (e.g., openai:gpt-4o)"),
        message: str = typer.Argument(..., help="Message to send"),
        temperature: float | None = typer.Option(None, help="Temperature"),
        max_tokens: int | None = typer.Option(None, help="Max tokens"),
        fallback: list[str] | None = _FALLBACK_OPTION,
        no_cache: bool = typer.Option(
            False, "--no-cache", help="Do not read or write the response cache"
        ),
        json_schema: Path | None = _JSON_SCHEMA_OPTION,
    ) -> None:
        """Chat with an LLM."""
        from hellmholtz.cli.common import handle_error

        # If temperature is not provided, use a default value
        if temperature is None:
            temperature = 0.7

        messages = [{"role": "user", "content": message}]
        cache = False if no_cache else None
        try:
            if json_schema:
                if fallback:
                    raise ValueError("--json-schema cannot be combined with --fallback")
                options: dict[str, Any] = {"temperature": temperature}
                if max_tokens is not None:
                    options["max_tokens"] = max_tokens
                data = chat_structured(model, messages, _load_schema(json_schema), **options)
                typer.echo(json.dumps(data, indent=2, ensure_ascii=False))
                return
            if fallback:
                result = chat_with_fallback_detailed(
                    model,
                    messages,
                    fallbacks=fallback,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    cache=cache,
                )
                if result.used_fallback:
                    typer.echo(f"[{model} failed, answered by {result.model}]", err=True)
                typer.echo(result.text)
                return
            response = chat(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                cache=cache,
            )
            typer.echo(response)
        except Exception as e:
            handle_error(e, "Chat error")
