"""Ollama command group: local server status, model management, and chat."""

import logging

from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TaskID, TextColumn
import typer

from hellmholtz.client import ollama_chat
from hellmholtz.providers import ollama

logger = logging.getLogger(__name__)

NAME_ARGUMENT = typer.Argument(..., help="Model name, with or without the 'ollama:' prefix")


def _pull_with_progress(name: str) -> None:
    """Pull *name*, with a bar per step on a terminal and a line per step otherwise."""
    console = Console()
    if not console.is_terminal:
        last: str | None = None

        def echo_status(status: str, completed: int | None, total: int | None) -> None:
            nonlocal last
            if status != last:
                typer.echo(status)
                last = status

        ollama.pull_model(name, on_progress=echo_status)
        return

    columns = (TextColumn("{task.description}"), BarColumn(), DownloadColumn())
    with Progress(*columns, console=console) as progress:
        tasks: dict[str, TaskID] = {}

        def update_bar(status: str, completed: int | None, total: int | None) -> None:
            if status not in tasks:
                tasks[status] = progress.add_task(status, total=None)
            progress.update(tasks[status], completed=completed, total=total)

        ollama.pull_model(name, on_progress=update_bar)


def register_ollama_commands(app: typer.Typer) -> None:  # noqa: C901
    """Register the ``hellm ollama`` command group to the app."""
    ollama_app = typer.Typer(help="Use local Ollama models (also the default chat fallback).")
    app.add_typer(ollama_app, name="ollama")

    @ollama_app.command(name="status")
    def status_cmd() -> None:
        """Check whether a local Ollama server is reachable."""
        try:
            models = ollama.list_models()
        except ollama.OllamaUnavailableError as e:
            typer.echo(f"Ollama: unavailable - {e}", err=True)
            raise typer.Exit(code=1) from e
        typer.echo(f"Ollama: running at {ollama.get_base_url()} ({len(models)} model(s))")

    @ollama_app.command(name="models")
    def models_cmd() -> None:
        """List models installed on the local Ollama server."""
        from hellmholtz.cli.common import handle_error

        try:
            for name in ollama.list_models():
                typer.echo(ollama.qualify(name))
        except Exception as e:
            handle_error(e, "Ollama error")

    @ollama_app.command(name="pull")
    def pull_cmd(name: str = NAME_ARGUMENT) -> None:
        """Download a model to the local Ollama server."""
        from hellmholtz.cli.common import handle_error

        name = name.removeprefix(ollama.PROVIDER_PREFIX)
        try:
            _pull_with_progress(name)
        except Exception as e:
            handle_error(e, "Ollama error")
        typer.echo(f"Pulled {ollama.qualify(name)}")

    @ollama_app.command(name="rm")
    def rm_cmd(
        name: str = NAME_ARGUMENT,
        yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation"),
    ) -> None:
        """Delete a model from the local Ollama server."""
        from hellmholtz.cli.common import handle_error

        name = name.removeprefix(ollama.PROVIDER_PREFIX)
        if not yes:
            typer.confirm(f"Delete model {name} on {ollama.get_base_url()}?", abort=True)
        try:
            ollama.delete_model(name)
        except Exception as e:
            handle_error(e, "Ollama error")
        typer.echo(f"Deleted {name}")

    @ollama_app.command(name="show")
    def show_cmd(name: str = NAME_ARGUMENT) -> None:
        """Show family, size, quantisation and context length of an installed model."""
        from hellmholtz.cli.common import handle_error

        try:
            details = ollama.show_model(name.removeprefix(ollama.PROVIDER_PREFIX))
        except Exception as e:
            handle_error(e, "Ollama error")
        for key, value in details.items():
            typer.echo(f"{key.replace('_', ' ')}: {'unknown' if value is None else value}")

    @ollama_app.command(name="chat")
    def chat_cmd(
        message: str = typer.Argument(..., help="Message to send"),
        model: str | None = typer.Option(
            None, help="Ollama model (default: HELLM_OLLAMA_MODEL, then first installed)"
        ),
        temperature: float = typer.Option(0.7, help="Temperature"),
    ) -> None:
        """Chat with a local Ollama model."""
        from hellmholtz.cli.common import handle_error

        try:
            typer.echo(ollama_chat(message, model=model, temperature=temperature))
        except Exception as e:
            handle_error(e, "Ollama error")
