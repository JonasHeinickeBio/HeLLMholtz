"""Blablador API facts: endpoints, rate-limit buckets, model kinds, retry hints."""

from types import SimpleNamespace

import pytest

from hellmholtz.core.retry import retry_after_seconds as _retry_after_seconds
from hellmholtz.providers.blablador_api import (
    DEFAULT_API_BASE,
    anthropic_base_url,
    in_default_rate_bucket,
    rate_limit_per_minute,
    resolve_api_base,
)
from hellmholtz.providers.blablador_provider import _require_chat
from hellmholtz.providers.models.blablador_models import (
    KNOWN_MODELS,
    BlabladorModel,
    infer_model_kind,
)
from aisuite.provider import LLMError


def test_empty_base_url_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("BLABLADOR_API_BASE", "")
    assert resolve_api_base() == DEFAULT_API_BASE
    monkeypatch.setenv("BLABLADOR_API_BASE", "https://example.org/v1/")
    assert resolve_api_base() == "https://example.org/v1"
    assert anthropic_base_url("https://api.blablador.fz-juelich.de/v1") == (
        "https://api.blablador.fz-juelich.de"
    )


def test_rate_limit_buckets_follow_the_exact_model_string():
    assert rate_limit_per_minute("blablador:alias-fast") == 60
    assert rate_limit_per_minute("alias-huge", "elevated") == 80
    assert rate_limit_per_minute("01 - GPT-OSS-120b - an open model") == 20
    assert in_default_rate_bucket("blablador:alias-kimi-k31-pro")
    assert not in_default_rate_bucket("blablador:alias-code")


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("alias-fast", "chat"),
        ("Kimi K3.1 Pro - strongest all-rounder: reasoning, code, images, 1M context", "chat"),
        ("alias-embeddings", "embedding"),
        ("text-embedding-ada-002", "embedding"),
        ("alias-qwen3-4b-reranker", "rerank"),
        ("999 - FLUX.2-dev - An image generator (Black Forest Labs)", "image"),
        ("alias-image", "image"),
        ("alias-video", "video"),
        ("alias-voice-drama3", "speech"),
        ("faster-whisper-large-v3", "transcription"),
        ("alias-visual-geometry", "geometry"),
        ("alias-esmfold2", "molecular"),
        ("alias-proteina-complexa", "molecular"),
        ("alias-clef", "systemone"),
        ("alias-ocr", "ocr"),
        ("alias-cellgemma", "specialist"),
        ("Anonymizer: M-size ShinrAI PII 1.3", "anonymizer"),
    ],
)
def test_model_kind_is_inferred_from_the_identifier(name, kind):
    assert infer_model_kind(name) == kind
    assert BlabladorModel(name=name).model_kind == kind


def test_non_chat_models_are_rejected_with_their_endpoint():
    model = BlabladorModel(name="alias-embeddings")
    with pytest.raises(LLMError, match="/v1/embeddings"):
        _require_chat(model, "alias-embeddings")
    _require_chat(BlabladorModel(name="alias-code"), "alias-code")
    assert any(m.model_kind == "molecular" for m in KNOWN_MODELS)


def test_retry_after_is_read_from_headers_and_text():
    class Resp:
        headers = {"retry-after": "42"}

    class Err(Exception):
        response = Resp()

    assert _retry_after_seconds(Err("429")) == 42.0
    assert _retry_after_seconds(Exception("Too many requests, retry after 30 s")) == 30.0
    assert _retry_after_seconds(Exception("boom")) is None


def test_pacing_spaces_requests_per_model(monkeypatch):
    from hellmholtz.benchmark import pacing

    monkeypatch.delenv("HELLM_NO_PACING", raising=False)
    monkeypatch.setenv("BLABLADOR_RATE_TIER", "external")
    slept: list[float] = []
    monkeypatch.setattr(pacing.time, "sleep", slept.append)
    monkeypatch.setattr(pacing, "_next_slot", {})
    assert pacing.min_interval("blablador:alias-fast") == pytest.approx(60 / (60 * 0.8))
    pacing.wait_turn("blablador:alias-fast")
    pacing.wait_turn("blablador:alias-fast")
    assert slept and slept[0] == pytest.approx(1.25, abs=0.05)
    assert pacing.wait_turn("openai:gpt-4o") == 0.0


def test_selector_prefers_aliases_over_descriptive_names():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "select_models", Path(__file__).resolve().parents[2] / "scripts/select_models.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    status = {
        "models": {
            "alias-fast": {"available": True},
            "01 - GPT-OSS-120b - open": {"available": True},
            "alias-embeddings": {"available": True},
            "alias-esmfold2": {"available": True},
            "alias-code": {"available": False},
        }
    }
    assert mod.chat_models(status) == {"alias-fast"}
    assert "01 - GPT-OSS-120b - open" in mod.chat_models(status, include_descriptive=True)


class _Clock:
    """Fake monotonic clock: sleeping advances it, so waits are instant and measurable."""

    def __init__(self):
        self.now = 1000.0
        self.on_sleep = None

    def sleep(self, seconds):
        if self.on_sleep:
            hook, self.on_sleep = self.on_sleep, None
            hook()
        self.now += seconds


def _fresh_pacing(monkeypatch):
    from hellmholtz.benchmark import pacing

    monkeypatch.delenv("HELLM_NO_PACING", raising=False)
    monkeypatch.setenv("BLABLADOR_RATE_TIER", "external")
    clock = _Clock()
    monkeypatch.setattr(pacing.time, "sleep", clock.sleep)
    monkeypatch.setattr(pacing.time, "monotonic", lambda: clock.now)
    for name in ("_next_slot", "_cooldown_until", "_scale", "_scale_frozen_until"):
        monkeypatch.setattr(pacing, name, {})
    return pacing, clock


def test_cool_down_blocks_all_workers_and_halves_the_rate_once(monkeypatch):
    pacing, clock = _fresh_pacing(monkeypatch)
    model = "blablador:alias-fast"
    base = pacing.min_interval(model)

    pacing.cool_down(model, 61.0)
    pacing.cool_down(model, 61.0)  # a second worker reports the same lockout
    assert pacing.min_interval(model) == pytest.approx(base * 2)
    start = clock.now
    pacing.wait_turn(model)
    assert clock.now - start == pytest.approx(61.0)

    for _ in range(10):
        pacing._scale_frozen_until[model] = 0.0
        pacing.cool_down(model, 1.0)
    assert pacing.min_interval(model) == pytest.approx(base / pacing.MIN_SCALE)
    pacing.cool_down("openai:gpt-4o", 61.0)
    assert "openai:gpt-4o" not in pacing._next_slot


def test_a_worker_that_already_reserved_a_slot_waits_out_a_new_cooldown(monkeypatch):
    pacing, clock = _fresh_pacing(monkeypatch)
    model = "blablador:alias-fast"
    pacing.wait_turn(model)  # first slot is free; the next one is 1.25 s away
    start = clock.now
    # A 429 reaches the gate while this worker sleeps towards its reserved slot.
    clock.on_sleep = lambda: pacing.cool_down(model, 61.0)
    pacing.wait_turn(model)
    assert clock.now - start >= 61.0 - 1e-6


def test_spacing_uses_the_rate_in_force_when_the_slot_is_reserved(monkeypatch):
    pacing, clock = _fresh_pacing(monkeypatch)
    model = "blablador:alias-fast"
    base = pacing.min_interval(model)
    pacing.wait_turn(model)
    pacing.cool_down(model, 1.0)
    clock.now += 2.0
    pacing.wait_turn(model)
    start = clock.now
    pacing.wait_turn(model)
    assert clock.now - start == pytest.approx(base * 2)


def test_retry_reports_a_429_to_the_pacing_gate(monkeypatch):
    from hellmholtz.benchmark import runner

    seen: list[tuple[str, float]] = []
    monkeypatch.setattr(runner, "cool_down", lambda m, s: seen.append((m, s)))
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    calls = iter([Exception("429 Too Many Requests, retry-after: 60"), "ok"])

    def fn():
        r = next(calls)
        if isinstance(r, Exception):
            raise r
        return r

    assert runner._retry_with_backoff(fn, model="blablador:alias-fast") == "ok"
    assert seen and seen[0][0] == "blablador:alias-fast" and seen[0][1] >= 61.0


def test_retry_reports_the_429_that_exhausts_the_budget(monkeypatch):
    from hellmholtz.benchmark import runner

    seen: list[str] = []
    monkeypatch.setattr(runner, "cool_down", lambda m, s: seen.append(m))
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)

    def fn():
        raise Exception("429 Too Many Requests")

    with pytest.raises(Exception, match="429"):
        runner._retry_with_backoff(fn, max_retries=0, model="blablador:alias-fast")
    assert len(seen) == 3  # budget of two retries plus the final failure


def test_a_503_waits_for_the_model_restart(monkeypatch):
    from hellmholtz.benchmark import runner
    from hellmholtz.core import retry

    slept: list[float] = []
    monkeypatch.setattr(runner.time, "sleep", slept.append)
    monkeypatch.setattr(retry.random, "uniform", lambda a, b: 0.0)
    errors = [Exception("503 Model 'x' is temporarily unavailable")] * 3

    def fn():
        if errors:
            raise errors.pop()
        return "ok"

    assert runner._retry_with_backoff(fn, max_retries=1) == "ok"
    assert slept == [10.0, 30.0, 90.0]


def test_judges_are_asked_in_parallel_and_never_judge_themselves(monkeypatch):
    import threading

    from hellmholtz.benchmark import evaluator

    barrier = threading.Barrier(2, timeout=5)
    asked: list[str] = []

    def fake_judge_one(prompt, response, judge):
        asked.append(judge)
        barrier.wait()  # both judges must be inside the call at the same time
        return {"score": 4, "critique": "ok", "judge": judge}

    monkeypatch.setattr(evaluator, "judge_one", fake_judge_one)
    monkeypatch.setattr(evaluator, "judge_score", lambda v: 80.0 if v["judge"] == "a" else 60.0)
    out = evaluator.judge_panel(
        SimpleNamespace(id="p"), "text", "blablador:self", ["a", "b", "blablador:self"]
    )
    assert sorted(asked) == ["a", "b"]
    assert out["score"] == 70.0 and out["spread"] == 20.0
    assert [v["judge"] for v in out["verdicts"]] == ["a", "b"]
