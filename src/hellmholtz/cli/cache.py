"""Cache command group: inspect and empty the response cache."""

from datetime import datetime

import typer

from hellmholtz.cli.common import handle_error
from hellmholtz.core.cache import ResponseCache
from hellmholtz.core.config import get_settings


def _open_cache() -> ResponseCache:
    settings = get_settings()
    return ResponseCache(settings.cache_dir, settings.cache_ttl, settings.cache_max_entries)


def _when(timestamp: float | None) -> str:
    if timestamp is None:
        return "-"
    return datetime.fromtimestamp(timestamp).isoformat(sep=" ", timespec="seconds")


def register_cache_commands(app: typer.Typer) -> None:
    """Register the ``hellm cache`` command group to the app."""
    cache_app = typer.Typer(help="Inspect and clear the response cache.")
    app.add_typer(cache_app, name="cache")

    @cache_app.command(name="stats")
    def stats_cmd() -> None:
        """Show the number of cached responses, file size and age."""
        try:
            stats = _open_cache().stats()
        except Exception as e:
            handle_error(e, "Cache error")
        typer.echo(f"File: {stats.path}")
        typer.echo(f"Entries: {stats.entries}")
        typer.echo(f"Size: {stats.size_bytes} bytes")
        typer.echo(f"Oldest: {_when(stats.oldest)}")
        typer.echo(f"Newest: {_when(stats.newest)}")

    @cache_app.command(name="clear")
    def clear_cmd() -> None:
        """Delete all cached responses."""
        try:
            removed = _open_cache().clear()
        except Exception as e:
            handle_error(e, "Cache error")
        typer.echo(f"Removed {removed} cached response(s).")
