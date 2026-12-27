"""Tests for the usage log."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hellmholtz.client import ClientManager, chat, chat_raw, chat_with_fallback_detailed
from hellmholtz.core import usage


def _response(tokens: bool = True) -> MagicMock:
    response = MagicMock()
    response.choices[0].message.content = "SECRET-ANSWER"
    if tokens:
        response.usage.prompt_tokens = 11
        response.usage.completion_tokens = 7
        response.usage.total_tokens = 18
    else:
        response.usage = None
    return response


@pytest.fixture
def create():
    """The faked provider call."""
    previous = ClientManager._default_instance
    client = MagicMock()
    client.chat.completions.create.return_value = _response()
    ClientManager._default_instance = client
    yield client.chat.completions.create
    ClientManager._default_instance = previous


@pytest.fixture
def log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "nested" / "usage.jsonl"
    monkeypatch.setenv("HELLM_USAGE_LOG", str(path))
    return path


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


MESSAGES = [{"role": "user", "content": "SECRET-PROMPT"}]


def test_off_by_default(create: MagicMock, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    with patch.object(usage, "record") as record:
        chat("openai:m", MESSAGES)
        chat_raw("openai:m", MESSAGES)
    record.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("call", [chat, chat_raw])
def test_successful_call(call, create: MagicMock, log: Path) -> None:
    with patch.object(usage, "perf_counter", side_effect=[10.0, 12.5]):
        call("openai:m", MESSAGES)

    (entry,) = _lines(log)
    assert entry.pop("timestamp").endswith("+00:00")
    assert entry == {
        "model": "openai:m",
        "operation": call.__name__,
        "latency_seconds": 2.5,
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
        "ok": True,
        "error_type": None,
        "run_id": None,
        "prompt_id": None,
        "role": None,
    }


@pytest.mark.parametrize("call", [chat, chat_raw])
def test_failed_call_is_recorded_and_reraised(call, create: MagicMock, log: Path) -> None:
    error = TimeoutError("SECRET-ERROR")
    create.side_effect = error

    with pytest.raises(TimeoutError) as raised:
        call(model="openai:m", messages=MESSAGES)

    assert raised.value is error
    (entry,) = _lines(log)
    assert entry["model"] == "openai:m"
    assert entry["ok"] is False
    assert entry["error_type"] == "TimeoutError"
    assert entry["total_tokens"] is None
    assert "SECRET" not in log.read_text()


def test_cache_hit_is_not_recorded(create: MagicMock, log: Path) -> None:
    first = chat("openai:m", MESSAGES, cache=True)
    second = chat("openai:m", MESSAGES, cache=True)

    assert second == first
    create.assert_called_once()
    assert len(_lines(log)) == 1


def test_fallback_records_each_attempt_once(create: MagicMock, log: Path) -> None:
    create.side_effect = [RuntimeError("down"), _response()]

    chat_with_fallback_detailed("openai:a", MESSAGES, fallbacks=["openai:b"])

    assert [(e["model"], e["ok"]) for e in _lines(log)] == [
        ("openai:a", False),
        ("openai:b", True),
    ]


@pytest.mark.parametrize("call", [chat, chat_raw])
def test_missing_usage_gives_null_tokens(call, create: MagicMock, log: Path) -> None:
    create.return_value = _response(tokens=False)
    call("openai:m", MESSAGES)

    (entry,) = _lines(log)
    assert entry["prompt_tokens"] is entry["completion_tokens"] is entry["total_tokens"] is None


def test_tokens_do_not_leak_into_the_next_call(create: MagicMock, log: Path) -> None:
    create.side_effect = [_response(), RuntimeError("down")]
    chat("openai:m", MESSAGES)
    with pytest.raises(RuntimeError):
        chat("openai:m", MESSAGES)

    assert _lines(log)[1]["total_tokens"] is None


def test_no_content_in_the_log(create: MagicMock, log: Path) -> None:
    chat("openai:m", MESSAGES)
    chat_raw("openai:m", MESSAGES)

    assert "SECRET" not in log.read_text()


def test_added_sink_without_log_file(create: MagicMock) -> None:
    seen: list[usage.UsageRecord] = []
    usage.add_sink(seen.append)
    try:
        chat("openai:m", MESSAGES)
    finally:
        usage.remove_sink(seen.append)
    chat("openai:m", MESSAGES)

    assert [r.total_tokens for r in seen] == [18]


def test_raising_sink_warns_once(create: MagicMock, caplog: pytest.LogCaptureFixture) -> None:
    def broken(entry: usage.UsageRecord) -> None:
        raise OSError("disk full")

    usage.add_sink(broken)
    try:
        with caplog.at_level(logging.WARNING, logger=usage.__name__):
            assert chat("openai:m", MESSAGES) == "SECRET-ANSWER"
            assert chat("openai:m", MESSAGES) == "SECRET-ANSWER"
    finally:
        usage.remove_sink(broken)

    assert [r.getMessage() for r in caplog.records] == [
        "Usage sink broken failed: OSError: disk full"
    ]


def test_concurrent_writes_give_complete_lines(create: MagicMock, log: Path) -> None:
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: chat(f"openai:{i}" + "x" * 5000, MESSAGES), range(200)))

    assert len({e["model"] for e in _lines(log)}) == 200


def _record(model: str, latency: float, ok: bool = True, tokens: int | None = 2) -> str:
    entry = usage.UsageRecord(
        timestamp="2026-01-01T00:00:00+00:00",
        model=model,
        operation="chat",
        latency_seconds=latency,
        prompt_tokens=tokens,
        completion_tokens=tokens,
        total_tokens=None if tokens is None else 2 * tokens,
        ok=ok,
        error_type=None if ok else "TimeoutError",
    )
    return json.dumps(asdict(entry)) + "\n"


def test_summarise(tmp_path: Path) -> None:
    path = tmp_path / "usage.jsonl"
    lines = [_record("a", float(i)) for i in range(20, 0, -1)]
    lines += [_record("b", 1.0), "\n", _record("b", 4.0, ok=False, tokens=None)]
    path.write_text("".join(lines))

    summaries = usage.summarise(path)

    assert summaries["a"] == usage.ModelUsage(20, 0, 40, 40, 10.5, 19.0)
    assert summaries["b"] == usage.ModelUsage(2, 1, 2, 2, 2.5, 4.0)


@pytest.mark.parametrize("bad", ['{"model": "a"', '{"model": "a"}', "[1]"])
def test_summarise_names_the_bad_line(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "usage.jsonl"
    path.write_text(_record("a", 1.0) + bad + "\n")

    with pytest.raises(ValueError, match=r"usage\.jsonl:2: not a usage record"):
        usage.summarise(path)


def test_context_is_recorded(create: MagicMock, log: Path) -> None:
    with usage.usage_context(run_id="r", prompt_id="p", role="judge"):
        chat("openai:m", MESSAGES)
    chat("openai:m", MESSAGES)

    assert [(e["run_id"], e["prompt_id"], e["role"]) for e in _lines(log)] == [
        ("r", "p", "judge"),
        (None, None, None),
    ]


def test_old_lines_still_load(tmp_path: Path) -> None:
    path = tmp_path / "usage.jsonl"
    path.write_text(
        '{"timestamp": "2026-01-01T00:00:00+00:00", "model": "a", "operation": "chat",'
        ' "latency_seconds": 1.0, "prompt_tokens": 2, "completion_tokens": 3,'
        ' "total_tokens": 5, "ok": true, "error_type": null}\n'
    )

    assert usage.summarise(path)["a"] == usage.ModelUsage(1, 0, 2, 3, 1.0, 1.0)
