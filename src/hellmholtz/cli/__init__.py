"""HeLLMholtz CLI - modularized command groups.

This package organizes CLI commands into logical groups:
- chat: Direct chat interactions
- cache: Response cache statistics and clearing
- interactive: Chat loop with stored sessions (chat-interactive)
- anonymize: PII anonymization (anonymize, anonymize-benchmark)
- benchmark: Benchmarking and reporting (bench, report, chart, analyze)
- models: Model management and monitoring (models, check, monitor)
- integrations: Third-party integrations (lm_eval, proxy, bench_throughput)
- mcp: MCP server for Claude Desktop / MCP clients
- doctor: Configuration and connectivity diagnostics
- manager: Blablador Model Manager and Config Exporters
- prompts: Versioned prompt templates (prompts list, show, render, run)
- setup: Setup and configuration commands
- systemone: System-One typed decision support (route, benchmark)
- usage: Token usage and latency summary (usage summary)
"""

import typer

from hellmholtz.cli.anonymize import register_anonymize_commands
from hellmholtz.cli.benchmark import register_benchmark_commands
from hellmholtz.cli.cache import register_cache_commands
from hellmholtz.cli.chat import register_chat_commands
from hellmholtz.cli.common import configure_logging
from hellmholtz.cli.doctor import register_doctor_commands
from hellmholtz.cli.integrations import register_integration_commands
from hellmholtz.cli.interactive import register_interactive_commands
from hellmholtz.cli.mcp import register_mcp_commands
from hellmholtz.cli.model_manager import register_model_manager_commands
from hellmholtz.cli.models import register_models_commands
from hellmholtz.cli.ollama import register_ollama_commands
from hellmholtz.cli.prompts import register_prompts_commands
from hellmholtz.cli.setup import register_setup_commands
from hellmholtz.cli.systemone import register_systemone_commands
from hellmholtz.cli.usage import register_usage_commands

__all__ = ["app", "main"]


def create_app() -> typer.Typer:
    """Create and configure the main Typer application with all command groups."""
    app = typer.Typer(help="HeLLMholtz - Unified LLM access, benchmarking, and reporting suite")

    # Register all command groups
    register_chat_commands(app)
    register_interactive_commands(app)
    register_anonymize_commands(app)
    register_benchmark_commands(app)
    register_models_commands(app)
    register_integration_commands(app)
    register_mcp_commands(app)
    register_doctor_commands(app)
    register_model_manager_commands(app)
    register_ollama_commands(app)
    register_setup_commands(app)
    register_systemone_commands(app)
    register_cache_commands(app)
    register_prompts_commands(app)
    register_usage_commands(app)

    return app


app = create_app()


def main() -> None:
    """Main entry point for the HeLLMholtz CLI application.

    Configures logging and launches the Typer app.
    """
    configure_logging()
    app()


if __name__ == "__main__":
    main()
