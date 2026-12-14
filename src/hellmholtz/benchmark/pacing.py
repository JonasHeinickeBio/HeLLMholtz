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

_lock = threading.Lock()
_next_slot: dict[str, float] = {}


def min_interval(model: str, tier: str | None = None) -> float:
    """Seconds between two requests to ``model`` that keep us under its limit."""
    tier = tier or os.getenv("BLABLADOR_RATE_TIER", "external")
    if tier not in RATE_LIMIT_TIERS:
        tier = "external"
    return 60.0 / (rate_limit_per_minute(model, tier) * HEADROOM)


def wait_turn(model: str) -> float:
    """Block until ``model`` may receive its next request; returns the seconds waited."""
    if not model.startswith("blablador:") or os.getenv("HELLM_NO_PACING"):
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
