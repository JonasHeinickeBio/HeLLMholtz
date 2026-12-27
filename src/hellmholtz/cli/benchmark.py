"""Benchmark command group: bench, report, chart, analyze."""

from datetime import datetime
import logging
from pathlib import Path
import re

import typer

from hellmholtz.cli.common import (
    ALL_PROMPTS_OPTION,
    HTML_REPORT_OPTION,
    MAX_TOKENS_OPTION,
    PROMPTS_CATEGORY_OPTION,
    PROMPTS_FILE_OPTION,
    RESULTS_FILE_ARGUMENT,
    TASKS_OPTION,
    TEMPERATURES_OPTION,
    generate_output_path,
    handle_error,
    parse_models,
    parse_temperatures,
    parse_variables,
    save_report_to_file,
)
from hellmholtz.core.prompt_registry import PromptRegistry, to_benchmark_prompt
from hellmholtz.core.prompts import Prompt
from hellmholtz.providers import ollama
from hellmholtz.providers.blablador_api import in_default_rate_bucket, rate_limit_per_minute
from hellmholtz.reporting import load_results

logger = logging.getLogger(__name__)

# Module-level constants for typer options (avoid B008 - function calls in defaults)
OUTPUT_CHART_OPTION = typer.Option(
    None, help="Output path for the chart image (default: auto-generated)"
)
RESUME_OPTION = typer.Option(
    None,
    help=(
        "Resume an interrupted run from its .partial.jsonl "
        "(successful answers and judge verdicts are reused)"
    ),
)
PROMPT_REF_OPTION = typer.Option(
    None,
    "--prompt-ref",
    help=(
        "Registry prompt to benchmark, name or name@version (repeatable). Added to the "
        "selected prompts; without a selection only the registry prompts run"
    ),
)
PROMPT_VAR_OPTION = typer.Option(
    None, "--prompt-var", help="Template variable as key=value for the --prompt-ref prompts"
)
PROMPTS_DIR_OPTION = typer.Option(
    None, help="Prompt registry directory (default: HELLM_PROMPTS_DIR, else ./prompts)"
)


def register_benchmark_commands(app: typer.Typer) -> None:
    """Register benchmark commands to the app."""

    @app.command()
    def bench(  # noqa: C901
        tasks: str | None = TASKS_OPTION,
        models: str | None = typer.Option(
            None,
            help=(
                "Comma-separated model names "
                "(e.g., 'openai:gpt-4o,anthropic:claude-3-haiku'). "
                "If not specified, uses AISUITE_DEFAULT_MODELS plus the "
                "first three models Blablador lists"
            ),
        ),
        local: bool = typer.Option(
            False,
            "--local",
            help=(
                "Benchmark every model installed on the local Ollama server, "
                "in addition to any given with --models"
            ),
        ),
        prompts_file: Path | None = PROMPTS_FILE_OPTION,
        prompts_category: str | None = PROMPTS_CATEGORY_OPTION,
        prompt_ref: list[str] | None = PROMPT_REF_OPTION,
        prompt_var: list[str] | None = PROMPT_VAR_OPTION,
        prompts_dir: Path | None = PROMPTS_DIR_OPTION,
        all_prompts: bool = ALL_PROMPTS_OPTION,
        temperatures: str | None = TEMPERATURES_OPTION,
        max_tokens: int | None = MAX_TOKENS_OPTION,
        replications: int = typer.Option(
            3, help="Number of replications per configuration for statistical significance"
        ),
        evaluate_with: str | None = typer.Option(
            None,
            help=(
                "Judge model(s) for LLM-as-a-Judge scoring: one model, a comma-separated "
                "panel, or 'default' for the built-in panel. A judge never grades its own model."
            ),
        ),
        quick: bool = typer.Option(
            False,
            "--quick",
            help="Short tier: 20 representative prompts instead of the full suite",
        ),
        hard: bool = typer.Option(
            False,
            "--hard",
            help="Hard tier only: difficulty-3 prompts that separate the strong models",
        ),
        judge_workers: int = typer.Option(
            6, help="Parallel judge requests (lower it if the API answers 429)"
        ),
        resume: Path | None = RESUME_OPTION,
        speed_probe: bool = typer.Option(
            True,
            "--speed-probe/--no-speed-probe",
            help="Add a streamed speed probe per model (time to first token, tokens/s)",
        ),
        concurrency: int = typer.Option(
            1, help="Parallel workers; work is split into (model, prompt-chunk) units"
        ),
        system_prompt: str | None = typer.Option(
            None, help="System prompt to prepend to all messages"
        ),
    ) -> None:
        """Run benchmarks across models and prompts with temperature and replications."""
        _bench_impl(
            models,
            prompts_file,
            prompts_category,
            all_prompts,
            temperatures,
            max_tokens,
            replications,
            evaluate_with,
            system_prompt,
            tasks=tasks,
            concurrency=concurrency,
            resume=resume,
            judge_workers=judge_workers,
            quick=quick,
            hard=hard,
            speed_probe=speed_probe,
            prompt_refs=prompt_ref,
            prompt_vars=prompt_var,
            prompts_dir=prompts_dir,
            local=local,
        )

    @app.command()
    def report(
        results_file: Path,
        format: str = typer.Option(
            "markdown",
            help="Output format: markdown, html, html-simple, html-detailed, html-full",
        ),
        output: Path | None = None,
    ) -> None:
        """Generate a report from benchmark results."""
        _report_impl(results_file, format, output)

    @app.command()
    def chart(
        results_file: Path = RESULTS_FILE_ARGUMENT,
        output: Path | None = OUTPUT_CHART_OPTION,
    ) -> None:
        """Generate a performance chart from benchmark results."""
        _chart_impl(results_file, output)

    @app.command()
    def analyze(
        results_file: Path = RESULTS_FILE_ARGUMENT,
        html_report: Path | None = HTML_REPORT_OPTION,
    ) -> None:
        """Analyze benchmark evaluation results with LLM-as-a-Judge scoring.

        Provides comprehensive analysis including model rankings, statistical
        summaries, and interactive visualizations. Supports evaluation results
        from benchmarks run with the --evaluate-with flag.
        """
        _analyze_impl(results_file, html_report)


# ============================================================================
# Implementation Functions (DRY - encapsulated logic)
# ============================================================================


def _bench_impl(  # noqa: C901
    models: str | None,
    prompts_file: Path | None,
    prompts_category: str | None,
    all_prompts: bool,
    temperatures: str | None,
    max_tokens: int | None,
    replications: int,
    evaluate_with: str | None,
    system_prompt: str | None,
    tasks: str | None = None,
    concurrency: int = 1,
    resume: Path | None = None,
    judge_workers: int = 6,
    quick: bool = False,
    speed_probe: bool = True,
    hard: bool = False,
    prompt_refs: list[str] | None = None,
    prompt_vars: list[str] | None = None,
    prompts_dir: Path | None = None,
    local: bool = False,
) -> None:
    """Implementation for bench command."""
    from hellmholtz.benchmark import run_benchmarks
    from hellmholtz.benchmark.prompts import get_all_prompts, get_prompts_by_category
    from hellmholtz.benchmark.runner import append_partial, save_results
    from hellmholtz.cli.common import load_prompts_from_file, parse_tasks

    try:
        # Parse input
        if local:
            installed = [ollama.qualify(name) for name in ollama.list_models()]
            if not installed:
                raise ollama.OllamaUnavailableError(
                    f"No models installed on {ollama.get_base_url()} "
                    "(try `hellm ollama pull llama3.2`)"
                )
            # --local alone must not pull in the default (hosted) models.
            model_list = parse_models(models) if models else []
            model_list += [m for m in installed if m not in model_list]
        else:
            model_list = parse_models(models)
        temp_list = parse_temperatures(temperatures)

        typer.echo(f"Testing {len(model_list)} models: {', '.join(model_list)}")
        slow = [m for m in model_list if " " in m and in_default_rate_bucket(m)]
        if slow:
            typer.echo(
                f"Note: {len(slow)} descriptive model name(s) share Blablador's default rate "
                f"limit ({rate_limit_per_minute('default')} requests/min); their aliases "
                "(e.g. alias-fast, alias-large) have their own, higher limits.",
                err=True,
            )

        # Load prompts
        if prompt_vars and not prompt_refs:
            raise ValueError("--prompt-var needs at least one --prompt-ref")
        registry_prompts = _load_registry_prompts(prompt_refs or [], prompt_vars, prompts_dir)

        if prompts_file:
            prompts = load_prompts_from_file(prompts_file)
        elif prompts_category:
            prompts = get_prompts_by_category(prompts_category)
            if not prompts:
                handle_error(
                    ValueError(f"Invalid category '{prompts_category}'"),
                    "Category validation failed",
                )
            typer.echo(f"Using {len(prompts)} prompts from category '{prompts_category}'")
        elif hard:
            from hellmholtz.benchmark.prompts import get_hard_prompts

            prompts = get_hard_prompts()
            typer.echo(f"Using the hard tier: {len(prompts)} prompts")
        elif quick:
            from hellmholtz.benchmark.prompts import get_quick_prompts

            prompts = get_quick_prompts()
            typer.echo(f"Using the quick tier: {len(prompts)} prompts")
        elif all_prompts:
            prompts = get_all_prompts()
            typer.echo(f"Using all {len(prompts)} available prompts")
        elif registry_prompts:
            prompts = []
        else:
            # Default to reasoning prompts
            prompts = get_prompts_by_category("reasoning")
            typer.echo(f"Using {len(prompts)} reasoning prompts (default)")

        prompts = [*prompts, *registry_prompts]

        # Filter prompts by tasks if provided
        if tasks:
            task_list = parse_tasks(tasks)
            if task_list:
                original_count = len(prompts)
                prompts = [p for p in prompts if p.category in task_list]
                typer.echo(
                    f"Filtered prompts by tasks {task_list}: {original_count} -> {len(prompts)}"
                )
                if not prompts:
                    handle_error(
                        ValueError("No prompts left after task filtering"),
                        "Task filtering resulted in empty prompt set",
                    )
            else:
                typer.echo("No valid tasks provided; using all selected prompts.")

        # Calculate and display metrics
        total_tests = len(model_list) * len(prompts) * len(temp_list) * replications
        typer.echo(
            f"Total benchmark tests: {total_tests} ({len(temp_list)} temps × {replications} reps)"
        )
        typer.echo(f"Estimated time: ~{total_tests * 3 // 60} minutes (assuming 3s per test)")

        # Run benchmarks
        # A resumed run keeps its name, so it ends with one result file.
        named = re.fullmatch(r"benchmark_(.+)\.partial\.jsonl", resume.name) if resume else None
        run_id = named[1] if named else datetime.now().isoformat().replace(":", "-")
        results_path = Path("results")
        partial_path = resume or results_path / f"benchmark_{run_id}.partial.jsonl"
        results = run_benchmarks(
            model_list,
            prompts,
            temperatures=temp_list,
            max_tokens=max_tokens,
            replications=replications,
            system_prompt=system_prompt,
            max_concurrent=concurrency,
            resume_from=resume,
            run_id=run_id,
            save=False,
        )

        if speed_probe:
            from hellmholtz.benchmark.speed import probe_models

            typer.echo(f"Speed probe: {len(model_list)} models, 2 streamed requests each")
            probes = probe_models(model_list, runs=2, workers=max(1, concurrency), run_id=run_id)
            results = [*results, *probes]

        # Evaluate if requested
        if evaluate_with:
            from hellmholtz.benchmark.evaluator import DEFAULT_JUDGES, evaluate_responses

            judges = (
                DEFAULT_JUDGES
                if evaluate_with.strip().lower() == "default"
                else [j.strip() for j in evaluate_with.split(",") if j.strip()]
            )
            from hellmholtz.client import check_model_availability

            usable = [j for j in judges if check_model_availability(j)]
            for j in set(judges) - set(usable):
                typer.echo(f"⚠️  Judge model '{j}' is not available; dropping it.", err=True)
            if not usable:
                typer.echo("⚠️  No judge available. Saving results without judge scores.", err=True)
            else:
                typer.echo(f"\nJudging results with panel: {', '.join(usable)}")
                try:
                    results = evaluate_responses(
                        results,
                        usable,
                        prompts,
                        workers=judge_workers,
                        run_id=run_id,
                        on_result=lambda r: append_partial(partial_path, r),
                    )
                except BaseException:
                    save_results(results, results_path, run_id)
                    typer.echo(
                        "Judging stopped. To continue, repeat the command with "
                        f"--resume {partial_path}",
                        err=True,
                    )
                    raise
                judged = sum(r.judge_score is not None for r in results)
                typer.echo(f"✅ Evaluation completed: {judged} responses judged")
        save_results(results, results_path, run_id)

        typer.echo("\nBenchmarks completed! Results saved to results/ directory")
        typer.echo("Use 'hellm report <results_file>' to generate detailed reports")

    except Exception as e:
        handle_error(e, "Benchmark error")


def _load_registry_prompts(
    refs: list[str], assignments: list[str] | None, directory: Path | None
) -> list[Prompt]:
    """Render the referenced registry prompts for a benchmark run.

    Each prompt receives the variables its template uses; a variable that none of them
    uses is an error.
    """
    variables = parse_variables(assignments)
    registry = PromptRegistry(directory)
    versions = [registry.get(ref) for ref in refs]
    if len({v.ref for v in versions}) != len(versions):
        raise ValueError(f"--prompt-ref names the same version twice: {', '.join(refs)}")
    used = {name for version in versions for name in version.variables}
    unused = sorted(set(variables) - used)
    if unused:
        raise ValueError(f"No referenced prompt uses the variables: {', '.join(unused)}")

    prompts = []
    for version in versions:
        own = {k: v for k, v in variables.items() if k in version.variables}
        prompts.append(to_benchmark_prompt(version, own))
        typer.echo(f"Using registry prompt {version.ref} (hash {version.hash})")
    return prompts


def _report_impl(results_file: Path, format: str, output: Path | None) -> None:
    """Implementation for report command."""
    from hellmholtz.reporting import (
        generate_html_report,
        generate_html_report_detailed,
        generate_html_report_full,
        generate_html_report_simple,
        generate_markdown_report,
    )

    try:
        results = load_results(str(results_file))

        if format.lower() == "html":
            content = generate_html_report(results)
        elif format.lower() == "html-simple":
            content = generate_html_report_simple(results)
        elif format.lower() == "html-detailed":
            content = generate_html_report_detailed(results)
        elif format.lower() == "html-full":
            content = generate_html_report_full(results)
        else:
            content = generate_markdown_report(results)

        if not output:
            output = generate_output_path(results, format)

        save_report_to_file(content, output)

    except Exception as e:
        handle_error(e, "Report generation error")


def _chart_impl(results_file: Path, output: Path | None) -> None:
    """Implementation for chart command."""
    try:
        from hellmholtz.reporting.chart import generate_performance_chart

        if not output:
            results = load_results(str(results_file))
            output = generate_output_path(results, "chart")

        output.parent.mkdir(parents=True, exist_ok=True)
        generate_performance_chart(str(results_file), str(output))
        typer.echo(f"Chart saved to {output}")

    except ImportError:
        handle_error(
            ImportError("matplotlib not installed"),
            "Chart generation requires matplotlib. Install with: pip install matplotlib",
        )
    except Exception as e:
        handle_error(e, "Chart generation error")


def _analyze_impl(results_file: Path, html_report: Path | None) -> None:
    """Implementation for analyze command."""
    from hellmholtz.evaluation_analysis import analyze_evaluations_cli

    try:
        analyze_evaluations_cli(str(results_file), str(html_report) if html_report else None)

        if html_report:
            typer.echo(f"\n📊 Analysis complete! HTML report saved to: {html_report}")
        else:
            typer.echo("\n📊 Analysis complete! Use --html-report to generate visualizations.")

    except Exception as e:
        handle_error(e, "Analysis error")
