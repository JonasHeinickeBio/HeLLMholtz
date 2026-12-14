"""Blablador API facts: endpoints, rate-limit buckets, model kinds, retry hints."""

import pytest

from hellmholtz.benchmark.runner import _retry_after_seconds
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
