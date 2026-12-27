"""Tests for the lm-eval adapter: the real harness, a fake `chat_raw`, no network."""

from pathlib import Path
import socket
import time
from types import SimpleNamespace
from typing import Any

import pytest

# The submodule, because other test files put a stand-in for a missing `lm_eval` in sys.modules.
pytest.importorskip("lm_eval.api.model")

import datasets

from hellmholtz.integrations import lm_eval as adapter

PROVIDER_MODELS = [
    "blablador:alias-fast",
    "openai:gpt-x",
    "anthropic:claude-x",
    "google:x",
    "ollama:llama3:8b",
]
DOCS = [
    {"context": {"contexts": [f"abstract {i}"]}, "question": f"q{i}?", "final_decision": "yes"}
    for i in range(3)
]


def _response(text: str) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _request(prompt: str, **gen_kwargs: Any) -> SimpleNamespace:
    messages = f'[{{"role": "user", "content": "{prompt}"}}]'
    return SimpleNamespace(args=(messages, gen_kwargs))


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object) -> None:
        raise AssertionError("test tried to open a connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        datasets, "load_dataset", lambda **_: {"train": datasets.Dataset.from_list(DOCS)}
    )


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Record pacing turns and chat requests in the order they happen."""
    seen: list[tuple[str, Any]] = []

    def chat_raw(model: str, messages: list[dict[str, str]], **kwargs: Any) -> SimpleNamespace:
        seen.append(("chat", (model, messages, kwargs)))
        return _response("yes")

    monkeypatch.setattr(adapter, "chat_raw", chat_raw, raising=False)
    monkeypatch.setattr(adapter, "wait_turn", lambda m: seen.append(("wait", m)), raising=False)
    return seen


@pytest.mark.parametrize("model", PROVIDER_MODELS)
def test_requests_go_through_chat_raw(
    model: str, calls: list[tuple[str, Any]], tmp_path: Path
) -> None:
    adapter.run_lm_eval(model, ["hellm_pubmedqa"], limit=2, output=tmp_path / "scores")

    requests = [value for kind, value in calls if kind == "chat"]
    assert [r[0] for r in requests] == [model, model]
    assert requests[0][1][-1]["role"] == "user"
    assert "abstract" in requests[0][1][-1]["content"]
    assert requests[0][2] == {"temperature": 0, "max_tokens": 1024, "stop": ["</s>"]}
    assert "| hellm_pubmedqa | exact_match | 1.0000 |" in (tmp_path / "scores.md").read_text()


def test_blablador_is_paced(calls: list[tuple[str, Any]]) -> None:
    adapter.HellmLM("blablador:alias-fast", workers=1).generate_until(
        [_request("a"), _request("b")]
    )

    assert [kind for kind, _ in calls] == ["wait", "chat", "wait", "chat"]
    assert calls[0][1] == "blablador:alias-fast"


def test_order_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    def chat_raw(model: str, messages: list[dict[str, str]], **_: Any) -> SimpleNamespace:
        index = int(messages[0]["content"])
        time.sleep((4 - index) * 0.02)
        return _response(str(index))

    monkeypatch.setattr(adapter, "chat_raw", chat_raw)

    answers = adapter.HellmLM("openai:m").generate_until([_request(str(i)) for i in range(4)])

    assert answers == ["0", "1", "2", "3"]


def test_reasoning_and_stop_text_are_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        adapter, "chat_raw", lambda *a, **k: _response("<think>no</think>yes</s> and more")
    )

    assert adapter.HellmLM("google:x").generate_until([_request("a", until=["</s>"])]) == ["yes"]


def test_rejected_stop_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[bool] = []

    def chat_raw(model: str, messages: list[dict[str, str]], **kwargs: Any) -> SimpleNamespace:
        sent.append("stop" in kwargs)
        if "stop" in kwargs:
            raise TypeError("create() got an unexpected keyword argument 'stop'")
        return _response("yes END no")

    monkeypatch.setattr(adapter, "chat_raw", chat_raw)

    answers = adapter.HellmLM("anthropic:x", workers=1).generate_until(
        [_request("a", until=["END"]), _request("b", until=["END"])]
    )

    assert answers == ["yes ", "yes "]
    assert sent == [True, False, False]


def test_transient_error_is_retried_and_paced(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def chat_raw(*args: Any, **kwargs: Any) -> SimpleNamespace:
        seen.append("chat")
        if seen.count("chat") == 1:
            raise ConnectionError("connection reset")
        return _response("yes")

    monkeypatch.setattr(adapter, "chat_raw", chat_raw)
    monkeypatch.setattr(adapter, "wait_turn", lambda m: seen.append("wait"))
    monkeypatch.setattr(time, "sleep", lambda _: None)

    assert adapter.HellmLM("blablador:m").generate_until([_request("a")]) == ["yes"]
    assert seen == ["wait", "chat", "wait", "chat"]


def test_failed_request_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def chat_raw(*args: Any, **kwargs: Any) -> None:
        raise ValueError("Bad Request: no such model")

    monkeypatch.setattr(adapter, "chat_raw", chat_raw)

    with pytest.raises(ValueError, match="no such model"):
        adapter.run_lm_eval("openai:m", ["hellm_pubmedqa"], limit=2)


def test_loglikelihood_is_refused(
    calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "choice.yaml").write_text(
        "task: choice\ndataset_path: local\noutput_type: multiple_choice\ntest_split: train\n"
        'doc_to_text: "{{question}}"\ndoc_to_choice: ["yes", "no"]\ndoc_to_target: 0\n'
    )
    monkeypatch.setattr(adapter, "TASKS_DIR", tmp_path)

    with pytest.raises(NotImplementedError, match="needs token probabilities"):
        adapter.run_lm_eval("openai:m", ["choice"], limit=2)
    with pytest.raises(NotImplementedError, match="generate_until"):
        adapter.HellmLM("openai:m").loglikelihood_rolling([])
    assert calls == []
