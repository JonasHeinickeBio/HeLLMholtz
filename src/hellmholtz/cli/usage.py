"""Usage command group: summarise the usage log."""

from rich.console import Console
from rich.table import Table
import typer

from hellmholtz.cli.common import handle_error
from hellmholtz.core.config import get_settings
from hellmholtz.core.usage import summarise


def register_usage_commands(app: typer.Typer) -> None:
    """Register the ``hellm usage`` command group to the app."""
    usage_app = typer.Typer(help="Token usage and latency of model calls (HELLM_USAGE_LOG).")
    app.add_typer(usage_app, name="usage")

    # Without a callback typer would fold the single command into `hellm usage`.
    @usage_app.callback()
    def usage_callback() -> None:
        pass

    @usage_app.command(name="summary")
    def summary_cmd(
        file: str | None = typer.Option(None, help="Usage log (default: HELLM_USAGE_LOG)"),
    ) -> None:
        """Show calls, failures, tokens and latency per model."""
        path = file or get_settings().usage_log
        if not path:
            handle_error(
                ValueError("No usage log configured. Set HELLM_USAGE_LOG or pass --file."),
                "Usage summary failed",
            )
        try:
            summaries = summarise(path)
        except (OSError, ValueError) as e:
            handle_error(e, "Usage summary failed")

        table = Table(title="Model usage", show_lines=False)
        table.add_column("Model", style="magenta", overflow="fold")
        for header in ("Calls", "Failed", "Prompt tok", "Compl. tok", "Mean s", "p95 s"):
            table.add_column(header, justify="right")
        for model, s in summaries.items():
            table.add_row(
                model,
                str(s.calls),
                str(s.failures),
                str(s.prompt_tokens),
                str(s.completion_tokens),
                f"{s.mean_latency_seconds:.2f}",
                f"{s.p95_latency_seconds:.2f}",
            )
        Console().print(table)
