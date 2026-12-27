from collections.abc import Iterator
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

from hellmholtz.core.config import get_settings

try:
    import lm_eval
    from lm_eval import simple_evaluate
except ImportError:
    lm_eval = None


logger = logging.getLogger(__name__)

TASKS_DIR = Path(__file__).parent / "lm_eval_tasks"


@contextmanager
def _openai_key(key: str | None) -> Iterator[None]:
    """Hand `key` to lm-eval, whose API models read it only from OPENAI_API_KEY."""
    previous = os.environ.get("OPENAI_API_KEY")
    if key:
        os.environ["OPENAI_API_KEY"] = key
    try:
        yield
    finally:
        if previous is not None:
            os.environ["OPENAI_API_KEY"] = previous
        elif key:
            del os.environ["OPENAI_API_KEY"]


def write_results(results: dict[str, Any], model: str, output: Path) -> None:
    """Write the scores to `output` as .json and as a .md table."""
    scores = results["results"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(
        json.dumps({"model": model, "results": scores}, indent=2), encoding="utf-8"
    )
    lines = [f"# lm-eval results: {model}", "", "| Task | Metric | Score |", "|---|---|---|"]
    for task, values in scores.items():
        for key, value in values.items():
            # Metric keys look like "exact_match,extract"; other keys are bookkeeping.
            metric = key.split(",")[0]
            if "," in key and not metric.endswith("_stderr"):
                shown = f"{value:.4f}" if isinstance(value, float) else value
                lines.append(f"| {task} | {metric} | {shown} |")
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_lm_eval(
    model: str,
    tasks: list[str],
    *,
    num_fewshot: int | None = None,
    batch_size: str | None = "auto",
    device: str | None = None,
    limit: float | None = None,
    output: Path | None = None,
) -> None:
    """Run LM Evaluation Harness."""
    if lm_eval is None:
        logger.error("lm-eval not installed")
        print("Error: lm-eval not installed. Install with `pip install .[eval]`", file=sys.stderr)
        sys.exit(1)

    logger.info(f"Running lm-eval for model: {model} on tasks: {tasks}")
    print(f"Running lm-eval for model: {model} on tasks: {tasks}")

    lm_model = model
    model_args: str | dict[str, str] = ""
    api_key = None

    if ":" in model:
        provider, model_name = model.split(":", 1)
        if provider == "blablador":
            settings = get_settings()
            api_key = settings.blablador_api_key
            if not api_key or not settings.blablador_base_url:
                raise ValueError("BLABLADOR_API_KEY is not set")
            lm_model = "local-chat-completions"
            url = f"{settings.blablador_base_url.rstrip('/')}/chat/completions"
            # A dict, because model names may contain the commas that split a string.
            model_args = {"model": model_name, "base_url": url}
        elif provider in ["openai", "anthropic", "google", "ollama"]:
            lm_model = "openai-chat-completions"
            model_args = f"model={model_name}"

    with _openai_key(api_key):
        results = simple_evaluate(
            model=lm_model,
            model_args=model_args,
            tasks=tasks,
            num_fewshot=num_fewshot,
            batch_size=batch_size,
            device=device,
            limit=limit,
            apply_chat_template=lm_model.endswith("chat-completions"),
            task_manager=lm_eval.tasks.TaskManager(include_path=str(TASKS_DIR)),
        )
    logger.info("LM Evaluation completed")

    # Print results table
    if results:
        from lm_eval.utils import make_table

        print(make_table(results))
        if output:
            write_results(results, model, output)
