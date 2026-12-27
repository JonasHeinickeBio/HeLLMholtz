"""Prompt registry command group: hellm prompts list, show, render, run."""

import json
from pathlib import Path

import typer

from hellmholtz.cli.common import MAX_TOKENS_OPTION, handle_error, parse_variables
from hellmholtz.core.prompt_registry import PromptRegistry

DIR_OPTION = typer.Option(
    None, "--dir", help="Prompt directory (default: HELLM_PROMPTS_DIR, else ./prompts)"
)
REF_ARGUMENT = typer.Argument(..., help="Prompt reference: name (latest) or name@version")
VAR_OPTION = typer.Option(None, "--var", help="Template variable as key=value (repeatable)")


def _echo_messages(messages: list[dict[str, str]]) -> None:
    for message in messages:
        typer.echo(f"[{message['role']}]\n{message['content']}\n")


def register_prompts_commands(app: typer.Typer) -> None:  # noqa: C901
    """Register the ``prompts`` command group to the app."""
    prompts_app = typer.Typer(help="List, render and run versioned prompt templates")
    app.add_typer(prompts_app, name="prompts")

    @prompts_app.command("list")
    def list_prompts(directory: Path | None = DIR_OPTION) -> None:
        """List the prompts in the registry."""
        from rich.console import Console
        from rich.markup import escape
        from rich.table import Table

        try:
            registry = PromptRegistry(directory)
            rows = registry.list()
        except ValueError as e:
            handle_error(e, "Prompt listing failed")
        if not rows:
            typer.echo(f"No prompts in {registry.directory}")
            return
        table = Table()
        for column in ("Name", "Latest", "Versions", "Description"):
            table.add_column(column)
        for row in rows:
            table.add_row(
                row["name"],
                str(row["latest"]),
                str(row["versions"]),
                escape(row["description"]),
            )
        Console().print(table)

    @prompts_app.command()
    def show(ref: str = REF_ARGUMENT, directory: Path | None = DIR_OPTION) -> None:
        """Show a prompt's templates, variables, hash and versions."""
        try:
            registry = PromptRegistry(directory)
            selected = registry.get(ref)
            versions = registry.versions(selected.name)
        except ValueError as e:
            handle_error(e, "Cannot show prompt")
        typer.echo(f"{selected.ref}  hash {selected.hash}")
        typer.echo(selected.description)
        typer.echo(f"Category: {selected.category}")
        typer.echo(f"Variables: {', '.join(selected.variables) or 'none'}\n")
        _echo_messages([m.model_dump(exclude_none=True) for m in selected.messages])
        typer.echo("Versions:")
        for version in versions:
            notes = f"  {version.notes}" if version.notes else ""
            typer.echo(f"  {version.version}  {version.hash}{notes}")

    @prompts_app.command()
    def render(
        ref: str = REF_ARGUMENT,
        var: list[str] | None = VAR_OPTION,
        as_json: bool = typer.Option(False, "--json", help="Print the messages as JSON"),
        directory: Path | None = DIR_OPTION,
    ) -> None:
        """Print a prompt with its variables filled in."""
        variables = parse_variables(var)
        try:
            messages = PromptRegistry(directory).get(ref).render(**variables)
        except ValueError as e:
            handle_error(e, "Cannot render prompt")
        if as_json:
            typer.echo(json.dumps(messages, indent=2, ensure_ascii=False))
        else:
            _echo_messages(messages)

    @prompts_app.command()
    def run(
        ref: str = REF_ARGUMENT,
        model: str = typer.Option(..., help="Model to send the prompt to (provider:model)"),
        var: list[str] | None = VAR_OPTION,
        temperature: float | None = typer.Option(None, help="Sampling temperature"),
        max_tokens: int | None = MAX_TOKENS_OPTION,
        directory: Path | None = DIR_OPTION,
        no_cache: bool = typer.Option(
            False, "--no-cache", help="Do not read or write the response cache"
        ),
    ) -> None:
        """Render a prompt, send it to a model and print the answer."""
        from hellmholtz.client import chat

        variables = parse_variables(var)
        try:
            messages = PromptRegistry(directory).get(ref).render(**variables)
            answer = chat(
                model,
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                cache=False if no_cache else None,
            )
        except Exception as e:
            handle_error(e, "Prompt run failed")
        typer.echo(answer)
