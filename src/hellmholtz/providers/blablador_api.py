"""Facts about the Blablador API that the client, monitor and benchmark share.

Source: the AI@JSC guides (API reference, rate limits, Anthropic and Responses dialects,
verified December 2026). Keep the numbers here instead of scattering them.
"""

from __future__ import annotations

import os

# OpenAI-compatible base (with /v1). The older api.helmholtz-blablador host still answers.
DEFAULT_API_BASE = "https://api.blablador.fz-juelich.de/v1"
KEY_PORTAL_URL = "https://token.blablador.fz-juelich.de"

# Requests per 60 s window, keyed on the *exact* model string, by key category.
# Everything not listed (every descriptive name, experimental aliases) uses "default".
RATE_LIMIT_TIERS = ("external", "internal", "elevated")
RATE_LIMITS: dict[str, tuple[int, int, int]] = {
    "alias-clef": (1000, 1000, 1000),
    "deepseek-v4.1-flash-at-hzdr": (60, 100, 120),
    "faster-whisper-large-v3": (60, 60, 60),
    "alias-fast": (60, 100, 120),
    "alias-code": (40, 60, 120),
    "alias-large": (40, 60, 80),
    "alias-huge": (30, 40, 80),  # 30/60s external, 40/60s internal, 80/60s elevated
    "alias-embeddings": (200, 240, 360),
    "alias-qwen3-8b-embeddings": (200, 240, 360),
    "alias-eve": (60, 100, 1000),
    "alias-ocr": (10, 20, 40),
    "default": (20, 40, 140),
}


def resolve_api_base(explicit: str | None = None) -> str:
    """Base URL from an argument, then ``BLABLADOR_API_BASE``, then the public default.

    An empty value counts as unset: it must not override the default endpoint.
    """
    return (explicit or os.getenv("BLABLADOR_API_BASE") or DEFAULT_API_BASE).rstrip("/")


def anthropic_base_url(api_base: str | None = None) -> str:
    """Base URL for the Anthropic SDK: the same host, *without* the /v1 suffix."""
    base = resolve_api_base(api_base)
    return base.removesuffix("/v1")


def rate_limit_per_minute(model: str, tier: str = "external") -> int:
    """Requests per minute allowed for ``model`` (exact string) in a key category."""
    name = model.split(":", 1)[1] if model.startswith("blablador:") else model
    limits = RATE_LIMITS.get(name, RATE_LIMITS["default"])
    return limits[RATE_LIMIT_TIERS.index(tier)]


def in_default_rate_bucket(model: str) -> bool:
    """True when the model string has no dedicated limit (descriptive names, new aliases)."""
    name = model.split(":", 1)[1] if model.startswith("blablador:") else model
    return name not in RATE_LIMITS
