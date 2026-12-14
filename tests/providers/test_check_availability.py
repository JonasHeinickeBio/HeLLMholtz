"""The hourly availability probe: classification, delisting and published artefacts."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "check_availability", Path(__file__).resolve().parents[2] / "scripts/check_availability.py"
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_only_stable_chat_aliases_are_probed():
    listed = [
        "alias-fast",
        "alias-embeddings",
        "alias-esmfold2",
        "alias-ocr",
        "01 - GPT-OSS-120b - open",
        "deepseek-v4.1-flash-at-hzdr",
    ]
    assert mod.chat_aliases(listed) == ["alias-fast", "alias-ocr", "deepseek-v4.1-flash-at-hzdr"]


def test_probe_classifies_responses(monkeypatch):
    replies = iter(
        [
            (200, {"choices": [{}]}, 0.4),
            (429, None, 0.1),
            (502, None, 60.0),
            (0, None, 90.0),
        ]
    )
    monkeypatch.setattr(mod, "_request", lambda *a, **k: next(replies))
    assert [mod.probe("b", "k", "m")["status"] for _ in range(4)] == [
        "up",
        "limited",
        "down",
        "down",
    ]


def test_build_marks_delisted_models_and_keeps_history(monkeypatch):
    def fake(url, key, body=None, timeout=90):
        if url.endswith("/models"):
            return 200, {"data": [{"id": "alias-fast"}, {"id": "alias-code"}]}, 0.1
        return (200, {"choices": [{}]}, 0.3) if body["model"] == "alias-fast" else (502, None, 1.0)

    monkeypatch.setattr(mod, "_request", fake)
    previous = {
        "models": {"alias-old": {"status": "up"}},
        "history": [{"t": "x", "up": 1, "probed": 1}],
    }
    data = mod.build("https://api", "k", previous, workers=2)
    assert data["models"]["alias-fast"]["status"] == "up"
    assert data["models"]["alias-code"]["status"] == "down"
    assert data["models"]["alias-old"]["status"] == "gone"
    assert data["summary"]["up"] == 1 and data["summary"]["down"] == 2
    assert len(data["history"]) == 2
    assert mod.badge(data)["message"] == "1/3"
    image = mod.svg(data)
    assert image.startswith("<svg") and "alias-fast" in image and "gone" in image


def test_badge_when_api_unreachable(monkeypatch):
    monkeypatch.setattr(mod, "_request", lambda *a, **k: (0, None, 1.0))
    data = mod.build("https://api", "k", {}, workers=1)
    assert mod.badge(data)["message"] == "API unreachable"
    assert data["summary"]["probed"] == 0


def test_failed_inventory_does_not_delist_known_models(monkeypatch):
    def fake(url, key, body=None, timeout=90):
        if url.endswith("/models"):
            return 503, None, 0.1
        return 200, {"choices": [{}]}, 0.2

    monkeypatch.setattr(mod, "_request", fake)
    previous = {"models": {"alias-fast": {"status": "up"}}, "history": []}
    data = mod.build("https://api", "k", previous, workers=1)
    assert data["summary"]["api_reachable"] is False
    assert data["models"]["alias-fast"]["status"] == "up"


def test_probes_after_the_deadline_are_reported_down(monkeypatch):
    monkeypatch.setattr(mod, "_request", lambda *a, **k: pytest.fail("no request expected"))
    result = mod.probe("b", "k", "m", deadline=0.0)
    assert result["status"] == "down" and result["http"] == 0


def test_down_model_missing_from_the_next_listing_is_marked_gone(monkeypatch):
    def fake(url, key, body=None, timeout=90):
        if url.endswith("/models"):
            return 200, {"data": [{"id": "alias-fast"}]}, 0.1
        return 200, {"choices": [{}]}, 0.2

    monkeypatch.setattr(mod, "_request", fake)
    previous = {"models": {"alias-code": {"status": "down"}}, "history": []}
    data = mod.build("https://api", "k", previous, workers=1)
    assert data["models"]["alias-code"]["status"] == "gone"


def test_probe_timeout_is_capped_by_the_remaining_deadline(monkeypatch):
    seen = {}

    def fake(url, key, body=None, timeout=90):
        seen["timeout"] = timeout
        return 200, {"choices": [{}]}, 0.1

    monkeypatch.setattr(mod, "_request", fake)
    mod.probe("b", "k", "m", deadline=mod.time.monotonic() + 5)
    assert seen["timeout"] <= 5


def test_a_hanging_probe_does_not_block_the_result(monkeypatch):
    import threading
    import time as _time

    release = threading.Event()

    def fake(url, key, body=None, timeout=90):
        if url.endswith("/models"):
            return 200, {"data": [{"id": "alias-fast"}, {"id": "alias-code"}]}, 0.1
        if body["model"] == "alias-code":
            release.wait(30)  # a response that never finishes in time
        return 200, {"choices": [{}]}, 0.2

    monkeypatch.setattr(mod, "_request", fake)
    monkeypatch.setattr(mod, "DEADLINE", 1)
    started = _time.monotonic()
    try:
        data = mod.build("https://api", "k", {}, workers=2)
    finally:
        release.set()
    assert _time.monotonic() - started < 10
    assert data["models"]["alias-fast"]["status"] == "up"
    assert data["models"]["alias-code"]["status"] == "down"


def test_a_hanging_inventory_request_does_not_block_the_result(monkeypatch):
    import threading
    import time as _time

    release = threading.Event()

    def fake(url, key, body=None, timeout=90):
        if url.endswith("/models"):
            release.wait(30)
            return 200, {"data": []}, 0.1
        return 200, {"choices": [{}]}, 0.2

    monkeypatch.setattr(mod, "_request", fake)
    monkeypatch.setattr(mod, "INVENTORY_LIMIT", 0.5)
    started = _time.monotonic()
    try:
        data = mod.build("https://api", "k", {"models": {"alias-fast": {"status": "up"}}}, workers=1)
    finally:
        release.set()
    assert _time.monotonic() - started < 10
    assert data["summary"]["api_reachable"] is False
    assert data["models"]["alias-fast"]["status"] == "up"


def test_main_writes_files_and_exits_while_a_request_hangs(tmp_path):
    import subprocess
    import sys
    import textwrap
    import time as _time

    script = Path(__file__).resolve().parents[2] / "scripts/check_availability.py"
    runner = textwrap.dedent(
        f"""
        import importlib.util, sys, time
        spec = importlib.util.spec_from_file_location("ca", {str(script)!r})
        ca = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ca)
        ca.INVENTORY_LIMIT = 0.5
        def hang(*a, **k):
            time.sleep(60)
        ca._request = hang
        sys.argv = ["check_availability.py", "--out", {str(tmp_path)!r}]
        raise SystemExit(ca.main())
        """
    )
    started = _time.monotonic()
    proc = subprocess.run(  # noqa: S603  # nosec B603
        [sys.executable, "-I", "-c", runner],
        env={"BLABLADOR_API_KEY": "test-key", "PATH": ""},
        capture_output=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    assert _time.monotonic() - started < 25
    for name in ("availability.json", "badge.json", "availability.svg"):
        assert (tmp_path / name).stat().st_size > 0
