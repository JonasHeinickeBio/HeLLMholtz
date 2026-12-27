"""Tests for the packaged lm-eval tasks and their report output (lm-eval is mocked)."""

import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import MagicMock, patch

import pytest
import yaml

sys.modules.setdefault("lm_eval", MagicMock())
sys.modules.setdefault("lm_eval.utils", MagicMock())

from hellmholtz.integrations.lm_eval import TASKS_DIR, run_lm_eval, write_results
from hellmholtz.integrations.lm_eval_tasks import utils

SCORES = {
    "hellm_pubmedqa": {"alias": "a", "sample_len": 20, "exact_match,extract": 0.5},
    "helmholtz_science": {"exact_match,extract": 0.625, "exact_match_stderr,extract": 0.1},
}


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor("!function", lambda loader, node: loader.construct_scalar(node))


def _load(name: str) -> dict:
    return yaml.load((TASKS_DIR / f"{name}.yaml").read_text(), Loader=_Loader)  # noqa: S506


def _extract(task: str, response: str) -> str | None:
    """Apply the regex and case step of the task's filter the way lm-eval does."""
    steps = _load(task)["filter_list"][0]["filter"]
    matches = re.findall(steps[0]["regex_pattern"], response)
    if not matches:
        return None
    first = matches[0]
    if isinstance(first, tuple):
        first = next(m for m in first if m)
    return getattr(first, {"lowercase": "lower", "uppercase": "upper"}[steps[1]["function"]])()


@pytest.mark.parametrize("name", ["hellm_pubmedqa", "hellm_sciq"])
def test_task_yaml(name: str) -> None:
    task = _load(name)
    assert task["task"] == name
    assert task["output_type"] == "generate_until"
    for key in ("dataset_path", "test_split", "doc_to_text", "doc_to_target", "metric_list"):
        assert task[key]
    for value in (task["doc_to_text"], task.get("process_docs", "")):
        if value.startswith("utils."):
            assert callable(getattr(utils, value.removeprefix("utils.")))


def test_group_yaml() -> None:
    group = _load("helmholtz_science")
    assert group["task"] == ["hellm_pubmedqa", "hellm_sciq"]
    assert group["aggregate_metric_list"][0]["filter_list"] == "extract"


def test_pubmedqa_prompt() -> None:
    doc = {"context": {"contexts": ["one", "two"]}, "question": "Does it?"}
    assert utils.pubmedqa_doc_to_text(doc).startswith("Abstract: one\ntwo\nQuestion: Does it?\n")


def test_sciq_answer_placement() -> None:
    docs = [
        {
            "question": f"q{i}",
            "correct_answer": "right",
            "distractor1": "w1",
            "distractor2": "w2",
            "distractor3": "w3",
        }
        for i in range(40)
    ]
    placed = [utils.add_options(d) for d in docs]
    assert placed == [utils.add_options(d) for d in docs]
    for doc in placed:
        assert f"{doc['answer']}. right" in doc["options"].splitlines()
    assert {d["answer"] for d in placed} == set("ABCD")


@pytest.mark.parametrize(
    ("response", "expected"),
    [("Yes.", "yes"), ("**no**", "no"), ("Answer: Maybe", "maybe"), ("Unclear", None)],
)
def test_pubmedqa_extraction(response: str, expected: str | None) -> None:
    assert _extract("hellm_pubmedqa", response) == expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("B", "B"),
        (" **C**", "C"),
        ("a", "A"),
        ("A. clone", "A"),
        ("(D)", "D"),
        ("The answer is A.", "A"),
        ("Answer: B", "B"),
        ("A good guess is C.", "C"),
        ("I do not know.", None),
    ],
)
def test_sciq_extraction(response: str, expected: str | None) -> None:
    assert _extract("hellm_sciq", response) == expected


def test_write_results(tmp_path: Path) -> None:
    write_results({"results": SCORES}, "openai:m", tmp_path / "out" / "scores")
    data = json.loads((tmp_path / "out" / "scores.json").read_text())
    assert data == {"model": "openai:m", "results": SCORES}
    table = (tmp_path / "out" / "scores.md").read_text()
    assert "| hellm_pubmedqa | exact_match | 0.5000 |" in table
    assert "| helmholtz_science | exact_match | 0.6250 |" in table
    assert "stderr" not in table


def test_run_lm_eval_registers_tasks_and_writes_output(tmp_path: Path) -> None:
    mock_lm_eval = MagicMock()
    evaluate = MagicMock(return_value={"results": SCORES})
    with (
        patch("hellmholtz.integrations.lm_eval.lm_eval", mock_lm_eval),
        patch("hellmholtz.integrations.lm_eval.simple_evaluate", evaluate),
    ):
        run_lm_eval("openai:m", ["helmholtz_science"], output=tmp_path / "scores")

    mock_lm_eval.tasks.TaskManager.assert_called_once_with(include_path=str(TASKS_DIR))
    kwargs = evaluate.call_args.kwargs
    assert kwargs["task_manager"] is mock_lm_eval.tasks.TaskManager.return_value
    assert kwargs["apply_chat_template"] is True
    assert (tmp_path / "scores.json").exists()
    assert (tmp_path / "scores.md").exists()


def test_run_lm_eval_blablador(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BLABLADOR_API_KEY", "test-key")
    monkeypatch.setenv("BLABLADOR_API_BASE", "http://localhost:1/v1/")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    seen = {}

    def evaluate(**kwargs: object) -> None:
        seen.update(kwargs, key=os.environ.get("OPENAI_API_KEY"))

    with (
        patch("hellmholtz.integrations.lm_eval.lm_eval", MagicMock()),
        patch("hellmholtz.integrations.lm_eval.simple_evaluate", evaluate),
    ):
        run_lm_eval("blablador:some, model", ["hellm_sciq"])

    assert seen["model"] == "local-chat-completions"
    assert seen["model_args"] == {
        "model": "some, model",
        "base_url": "http://localhost:1/v1/chat/completions",
    }
    assert seen["key"] == "test-key"
    assert "OPENAI_API_KEY" not in os.environ
