"""Client-side pacing for Blablador's per-model rate limits.

Blablador counts requests per key and per exact model string and, after a violation, locks the
model for 60 s and then 120 s. Waiting for a 429 therefore costs far more than spacing requests
up front, so every benchmark and judge request first takes a turn at its model's gate.
"""

from __future__ import annotations

import os
import threading
import time

from hellmholtz.providers.blablador_api import RATE_LIMIT_TIERS, rate_limit_per_minute

# Stay below the documented limit: other jobs may share the key.
HEADROOM = 0.8
# A 429 despite pacing means the real limit is lower than assumed (shared key, punished key):
# each lockout halves the rate of that model, down to this fraction of the planned rate.
MIN_SCALE = 0.125

_lock = threading.Lock()
_next_slot: dict[str, float] = {}
_scale: dict[str, float] = {}
_scale_frozen_until: dict[str, float] = {}


def _active(model: str) -> bool:
    return model.startswith("blablador:") and not os.getenv("HELLM_NO_PACING")


def min_interval(model: str, tier: str | None = None) -> float:
    """Seconds between two requests to ``model`` that keep us under its limit."""
    tier = tier or os.getenv("BLABLADOR_RATE_TIER", "external")
    if tier not in RATE_LIMIT_TIERS:
        tier = "external"
    return 60.0 / (rate_limit_per_minute(model, tier) * HEADROOM * _scale.get(model, 1.0))


def wait_turn(model: str) -> float:
    """Block until ``model`` may receive its next request; returns the seconds waited."""
    if not _active(model):
        return 0.0
    interval = min_interval(model)
    with _lock:
        now = time.monotonic()
        slot = max(now, _next_slot.get(model, now))
        _next_slot[model] = slot + interval
    delay = slot - now
    if delay > 0:
        time.sleep(delay)
    return max(delay, 0.0)


def cool_down(model: str, seconds: float) -> None:
    """React to a 429: no thread sends to ``model`` until the lockout has passed.

    Without this the other workers keep sending into the locked model and every request
    counts as a further violation (120 s instead of 60 s). The rate is also halved, once
    per lockout, however many threads report the same 429.
    """
    if not _active(model):
        return
    with _lock:
        now = time.monotonic()
        _next_slot[model] = max(_next_slot.get(model, now), now + seconds)
        if now >= _scale_frozen_until.get(model, 0.0):
            _scale[model] = max(_scale.get(model, 1.0) / 2, MIN_SCALE)
            _scale_frozen_until[model] = now + seconds
