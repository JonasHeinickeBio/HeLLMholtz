from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import json
import logging
from pathlib import Path
import sys
from typing import Any

from tqdm import tqdm

from hellmholtz.benchmark.checks import strip_reasoning
from hellmholtz.benchmark.pacing import wait_turn
from hellmholtz.benchmark.runner import _retry_with_backoff
from hellmholtz.client import chat_raw

try:
    import lm_eval
    from lm_eval import simple_evaluate
    from lm_eval.api.model import LM
    from lm_eval.api.registry import register_model
except ImportError:
    # Both names stay defined, so callers and test patches work without the `eval` extra.
    lm_eval = simple_evaluate = None


logger = logging.getLogger(__name__)

TASKS_DIR = Path(__file__).parent / "lm_eval_tasks"


if lm_eval is not None:

    @register_model("hellmholtz")
    class HellmLM(LM):
        """lm-eval model that sends every request through `chat_raw`."""

        def __init__(self, model: str, workers: int = 4) -> None:
            super().__init__()
            self.model = model
            self.workers = workers
            self._send_stop = True

        @property
        def tokenizer_name(self) -> str:
            # lm-eval requires it for chat templates and keys its request cache on it.
            return self.model

        def apply_chat_template(
            self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True
        ) -> str:
            # lm-eval handles prompts as strings; JSON keeps the message roles.
            return json.dumps(chat_history)

        def generate_until(self, requests: list[Any], disable_tqdm: bool = False) -> list[str]:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                answers = pool.map(lambda request: self._answer(*request.args), requests)
                return list(tqdm(answers, total=len(requests), disable=disable_tqdm))

        def loglikelihood(self, requests: list[Any], disable_tqdm: bool = False) -> Any:
            raise NotImplementedError(
                "The task needs token probabilities, chat models do not provide them; "
                "use a task of type generate_until."
            )

        loglikelihood_rolling = loglikelihood

        def _answer(self, prompt: str, gen_kwargs: dict[str, Any]) -> str:
            until = gen_kwargs.get("until") or []
            stops = [s for s in ([until] if isinstance(until, str) else until) if s]
            params: dict[str, Any] = {"temperature": gen_kwargs.get("temperature", 0)}
            if "max_gen_toks" in gen_kwargs:
                params["max_tokens"] = gen_kwargs["max_gen_toks"]
            messages = json.loads(prompt)
            response = _retry_with_backoff(
                lambda: self._send(messages, stops, params), model=self.model
            )
            text = strip_reasoning(response.choices[0].message.content or "")
            # Providers may reject or ignore stop texts, so cut here as well.
            for stop in stops:
                text = text.split(stop)[0]
            return text

        def _send(
            self, messages: list[dict[str, str]], stops: list[str], params: dict[str, Any]
        ) -> Any:
            stop = {"stop": stops} if stops and self._send_stop else {}
            wait_turn(self.model)
            try:
                return chat_raw(self.model, messages, **params, **stop)
            except Exception as e:
                if not stop or "stop" not in str(e).lower():
                    raise
                logger.warning(f"{self.model} rejects stop texts, applying them to the answers")
                self._send_stop = False
                return self._send(messages, stops, params)


def write_results(
    results: dict[str, Any], model: str, output: Path, limit: float | None = None
) -> None:
    """Write the scores to `output` as .json and as a .md table."""
    scores = results["results"]
    output.parent.mkdir(parents=True, exist_ok=True)
    # Model names contain dots, so only a .json or .md ending counts as a suffix.
    name = output.name.removesuffix(".json").removesuffix(".md")
    report = {
        "model": model,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "limit": limit,
        "results": scores,
    }
    output.with_name(f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [f"# lm-eval results: {model}", "", "| Task | Metric | Score |", "|---|---|---|"]
    for task, values in scores.items():
        for key, value in values.items():
            # Metric keys look like "exact_match,extract"; other keys are bookkeeping.
            metric = key.split(",")[0]
            if "," in key and not metric.endswith("_stderr"):
                shown = f"{value:.4f}" if isinstance(value, float) else value
                lines.append(f"| {task} | {metric} | {shown} |")
    output.with_name(f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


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

    # "provider:model" names go through the package's client, others to lm-eval as they are.
    use_client = ":" in model
    results = simple_evaluate(
        model=HellmLM(model) if use_client else model,
        tasks=tasks,
        num_fewshot=num_fewshot,
        batch_size=batch_size,
        device=device,
        limit=limit,
        apply_chat_template=use_client or model.endswith("chat-completions"),
        task_manager=lm_eval.tasks.TaskManager(include_path=str(TASKS_DIR)),
    )
    logger.info("LM Evaluation completed")

    # Print results table
    if results:
        from lm_eval.utils import make_table

        print(make_table(results))
        if output:
            write_results(results, model, output, limit)
