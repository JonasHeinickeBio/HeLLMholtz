#!/usr/bin/env python
"""Hourly availability probe for the Blablador models.

Lists /v1/models (free), then sends one tiny chat request per listed chat alias and records
whether it answered and how fast. Writes three files that the hourly workflow publishes on the
``status-data`` branch, so the README badge, the status image and the dashboard stay live
without commits to the default branch:

    availability.json   per-model status, summary and the last 168 hourly points
    badge.json          shields.io endpoint badge ("models up 57/60")
    availability.svg    one chip per model (green up, amber rate-limited, red down)

Standard library only, so the workflow needs no dependency install.

    BLABLADOR_API_KEY=... check_availability.py --out status-out [--previous old.json]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import UTC, datetime
import html
import importlib.util
import json
import os
from pathlib import Path
import statistics
import threading
import time
from typing import Any
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
HISTORY_POINTS = 168  # one week of hourly points
PROMPT = "Reply with the single word: ok"
TIMEOUT = 90
INVENTORY_LIMIT = 60  # wall-clock seconds for the /models request
DEADLINE = 360  # seconds for all probes; the publish step must still fit into the job limit


def _load(name: str, rel: str) -> Any:
    """Import a source file without importing the heavy ``hellmholtz`` package."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


API = _load("_bl_api", "src/hellmholtz/providers/blablador_api.py")
KINDS = _load("_bl_models", "src/hellmholtz/providers/models/blablador_models.py")


def _request(
    url: str, key: str, body: dict[str, Any] | None = None, timeout: float = TIMEOUT
) -> tuple[int, Any, float]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(  # noqa: S310  # nosec B310 - fixed https API host
        url,
        data=data,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310  # nosec B310
            payload = json.loads(resp.read() or b"{}")
            return resp.status, payload, time.perf_counter() - start
    except urllib.error.HTTPError as exc:
        return exc.code, None, time.perf_counter() - start
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return 0, None, time.perf_counter() - start


def probe(base: str, key: str, model: str, deadline: float | None = None) -> dict[str, Any]:
    if deadline is not None and time.monotonic() > deadline:
        return {"status": "down", "http": 0, "latency_s": None}
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 8,
        "temperature": 0,
    }
    timeout = TIMEOUT if deadline is None else max(1.0, min(TIMEOUT, deadline - time.monotonic()))
    code, payload, latency = _request(f"{base}/chat/completions", key, body, timeout=timeout)
    ok = code == 200 and bool(payload and payload.get("choices"))
    status = "up" if ok else "limited" if code == 429 else "down"
    return {"status": status, "http": code, "latency_s": round(latency, 2)}


def chat_aliases(listed: list[str]) -> list[str]:
    """Listed models worth probing: chat-capable and reachable through a stable name."""
    return sorted(
        m
        for m in listed
        if " " not in m and KINDS.infer_model_kind(m) in KINDS.CHAT_CAPABLE_KINDS
    )


def build(base: str, key: str, previous: dict[str, Any], workers: int) -> dict[str, Any]:
    deadline = time.monotonic() + DEADLINE  # covers the inventory request too
    inventory = ThreadPoolExecutor(max_workers=1)
    pending = inventory.submit(_request, f"{base}/models", key)
    try:
        code, payload, _ = pending.result(timeout=INVENTORY_LIMIT)
    except FutureTimeout:
        code, payload = 0, None
    inventory.shutdown(wait=False, cancel_futures=True)
    now = datetime.now(UTC)
    api_ok = code == 200 and bool(payload)
    if api_ok:
        listed = [m["id"] for m in payload.get("data", []) if m.get("id")]
    else:
        # No inventory: keep the models we knew about and probe them, rather than
        # declaring everything removed.
        listed = list((previous.get("models") or {}).keys())
    targets = chat_aliases(listed)
    # urlopen's timeout does not bound a slowly streaming response, so the deadline is
    # enforced here: probes that have not finished in time are reported down and abandoned.
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    futures = {m: pool.submit(probe, base, key, m, deadline) for m in targets}
    wait(futures.values(), timeout=max(deadline - time.monotonic(), 0) + 1)
    pool.shutdown(wait=False, cancel_futures=True)
    results = {
        m: f.result() if f.done() and not f.cancelled() else {"status": "down", "http": 0, "latency_s": None}
        for m, f in futures.items()
    }
    models: dict[str, dict[str, Any]] = {
        m: {**r, "kind": KINDS.infer_model_kind(m)} for m, r in results.items()
    }
    delisted = sorted(
        m
        for m, info in (previous.get("models") or {}).items()
        if api_ok and m not in listed and info.get("status") in {"up", "limited", "down"}
    )
    for m in delisted:
        models[m] = {"status": "gone", "http": 0, "latency_s": None, "kind": "chat"}
    up = [m for m, i in models.items() if i["status"] in {"up", "limited"}]
    lat = [i["latency_s"] for i in models.values() if i["status"] == "up" and i["latency_s"]]
    summary = {
        "api_reachable": api_ok,
        "listed": len(listed),
        "probed": len(targets),
        "up": len(up),
        "limited": sum(i["status"] == "limited" for i in models.values()),
        "down": sum(i["status"] in {"down", "gone"} for i in models.values()),
        "median_latency_s": round(statistics.median(lat), 2) if lat else None,
    }
    history = (previous.get("history") or []) + [
        {"t": now.strftime("%Y-%m-%dT%H:%MZ"), "up": summary["up"], "probed": len(models)}
    ]
    return {
        "checked_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "api_base": base,
        "prompt": PROMPT,
        "summary": summary,
        "models": dict(sorted(models.items())),
        "history": history[-HISTORY_POINTS:],
    }


def badge(data: dict[str, Any]) -> dict[str, Any]:
    s = data["summary"]
    total = s["up"] + s["down"]
    if not s["api_reachable"]:
        return {"schemaVersion": 1, "label": "Blablador", "message": "API unreachable", "color": "red"}
    share = s["up"] / total if total else 0
    color = "brightgreen" if share >= 0.9 else "yellow" if share >= 0.7 else "orange"
    return {
        "schemaVersion": 1,
        "label": "models up",
        "message": f"{s['up']}/{total}",
        "color": color,
        "cacheSeconds": 300,
    }


COLORS = {"up": "#2da44e", "limited": "#d4a72c", "down": "#cf222e", "gone": "#8c959f"}


def svg(data: dict[str, Any]) -> str:
    models = data["models"]
    cols, cw, ch = 3, 300, 24
    rows = (len(models) + cols - 1) // cols or 1
    width, height = cols * cw + 24, 64 + rows * ch + 12
    s = data["summary"]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="Blablador model availability">',
        "<style>text{font-family:system-ui,Segoe UI,Helvetica,Arial,sans-serif;fill:#24292f}"
        ".s{fill:#57606a;font-size:12px}.t{font-size:15px;font-weight:600}.n{font-size:12px}"
        "@media (prefers-color-scheme:dark){text{fill:#e6edf3}.s{fill:#8b949e}}</style>",
        f'<text class="t" x="12" y="24">Live model availability: {s["up"]} up, {s["down"]} down</text>',
        f'<text class="s" x="12" y="44">checked {html.escape(data["checked_at"])} with one '
        f"tiny request per alias; refreshed hourly</text>",
    ]
    for i, (name, info) in enumerate(models.items()):
        x, y = 12 + (i % cols) * cw, 64 + (i // cols) * ch
        color = COLORS.get(info["status"], COLORS["down"])
        latency = f" {info['latency_s']:.1f}s" if info.get("latency_s") and info["status"] == "up" else ""
        label = html.escape((name[:30] + "…") if len(name) > 31 else name)
        out.append(
            f'<g><title>{html.escape(name)}: {info["status"]}</title>'
            f'<circle cx="{x + 6}" cy="{y + 8}" r="5" fill="{color}"/>'
            f'<text class="n" x="{x + 18}" y="{y + 12}">{label}'
            f'<tspan class="s">{html.escape(latency)}</tspan></text></g>'
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("status-out"))
    ap.add_argument("--previous", type=Path, default=None, help="previous availability.json")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    key = os.getenv("BLABLADOR_API_KEY", "")
    if not key:
        print("BLABLADOR_API_KEY not set", flush=True)
        return 1
    previous: dict[str, Any] = {}
    if args.previous and args.previous.exists():
        try:
            previous = json.loads(args.previous.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = {}
    data = build(API.resolve_api_base(), key, previous, args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "availability.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    (args.out / "badge.json").write_text(json.dumps(badge(data)) + "\n", encoding="utf-8")
    (args.out / "availability.svg").write_text(svg(data), encoding="utf-8")
    s = data["summary"]
    print(f"{s['up']} up, {s['limited']} limited, {s['down']} down of {s['up'] + s['down']} probed", flush=True)
    if threading.active_count() > 1:
        # Abandoned probes are still blocked on the network; do not wait for them at exit.
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
