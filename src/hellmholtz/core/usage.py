"""One record per model request: model, latency, token usage and outcome.

Set ``HELLM_USAGE_LOG`` to a file path to append the records there as JSON lines.
Exporters for a tracing backend can receive the same records through :func:`add_sink`.
Records never contain messages, response text, error messages or keys.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import wraps
import json
import logging
import math
from pathlib import Path
import threading
from time import perf_counter
from typing import Any, Literal, ParamSpec, TypeVar

from hellmholtz.core.config import get_settings

__all__ = [
    "ModelUsage",
    "UsageRecord",
    "add_sink",
    "note_usage",
    "record",
    "record_request",
    "recorded",
    "remove_sink",
    "summarise",
    "usage_context",
]

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

Operation = Literal["chat", "chat_raw", "stream"]
Role = Literal["benchmark", "judge", "speed_probe"]


@dataclass
class UsageRecord:
    """A single model request."""

    timestamp: str
    model: str
    operation: Operation
    latency_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    ok: bool
    error_type: str | None
    run_id: str | None = None
    prompt_id: str | None = None
    role: Role | None = None


@dataclass
class ModelUsage:
    """Aggregates over the records of one model."""

    calls: int
    failures: int
    prompt_tokens: int
    completion_tokens: int
    mean_latency_seconds: float
    p95_latency_seconds: float


Sink = Callable[[UsageRecord], None]

_sinks: list[Sink] = []
_warned: set[Sink] = set()
_write_lock = threading.Lock()
_response_usage: ContextVar[Any] = ContextVar("hellm_response_usage", default=None)
_context: ContextVar[tuple[str | None, str | None, Role | None]] = ContextVar(
    "hellm_usage_context", default=(None, None, None)
)


def _write_jsonl(entry: UsageRecord) -> None:
    target = get_settings().usage_log
    if not target:
        return
    path = Path(target).expanduser()
    line = json.dumps(asdict(entry)) + "\n"
    with _write_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)


def add_sink(sink: Sink) -> None:
    """Also hand every record to *sink*."""
    _sinks.append(sink)


def remove_sink(sink: Sink) -> None:
    """Stop handing records to *sink*."""
    _sinks.remove(sink)
    _warned.discard(sink)


def record(entry: UsageRecord) -> None:
    """Hand *entry* to the JSONL log and to every added sink."""
    for sink in (_write_jsonl, *_sinks):
        try:
            sink(entry)
        except Exception as e:
            # Deliberately swallowed: a full disk or a broken exporter must not
            # fail a model call that already succeeded.
            if sink not in _warned:
                _warned.add(sink)
                name = getattr(sink, "__name__", type(sink).__name__)
                logger.warning(f"Usage sink {name} failed: {type(e).__name__}: {e}")


def note_usage(response_usage: Any) -> None:
    """Pass the provider's usage object to the enclosing :func:`recorded` call.

    Needed where the decorated function does not return the response itself.
    """
    _response_usage.set(response_usage)


def _tokens(response_usage: Any, name: str) -> int | None:
    value = getattr(response_usage, name, None)
    return value if isinstance(value, int) else None


@contextmanager
def usage_context(
    *, run_id: str | None = None, prompt_id: str | None = None, role: Role | None = None
) -> Iterator[None]:
    """Name the run, prompt and role in the records of the requests made inside.

    Threads do not inherit the values, so enter it in the thread that makes the request.
    """
    token = _context.set((run_id, prompt_id, role))
    try:
        yield
    finally:
        _context.reset(token)


def record_request(
    model: str,
    operation: Operation,
    timestamp: str,
    latency_seconds: float,
    response_usage: Any,
    error_type: str | None,
) -> None:
    """Record one request, with the values of the enclosing :func:`usage_context`."""
    run_id, prompt_id, role = _context.get()
    record(
        UsageRecord(
            timestamp=timestamp,
            model=model,
            operation=operation,
            latency_seconds=latency_seconds,
            prompt_tokens=_tokens(response_usage, "prompt_tokens"),
            completion_tokens=_tokens(response_usage, "completion_tokens"),
            total_tokens=_tokens(response_usage, "total_tokens"),
            ok=error_type is None,
            error_type=error_type,
            run_id=run_id,
            prompt_id=prompt_id,
            role=role,
        )
    )


def recorded(
    operation: Operation,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Record each call of a function whose first argument is the model."""

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            if not _sinks and not get_settings().usage_log:
                return func(*args, **kwargs)

            model = str(args[0] if args else kwargs.get("model"))
            timestamp = datetime.now(UTC).isoformat()
            token = _response_usage.set(None)
            result: R | None = None
            error_type: str | None = None
            start = perf_counter()
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                error_type = type(e).__name__
                raise
            finally:
                latency = perf_counter() - start
                used = getattr(result, "usage", None) or _response_usage.get()
                _response_usage.reset(token)
                record_request(model, operation, timestamp, latency, used, error_type)

        return wrapper

    return decorate


def summarise(path: str | Path) -> dict[str, ModelUsage]:
    """Aggregate a usage log per model.

    Latencies include failed calls. p95 is the nearest-rank percentile. Calls
    without token counts add nothing to the token totals.

    Raises:
        ValueError: If a line is not a usage record.
    """
    by_model: dict[str, list[UsageRecord]] = {}
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                entry = UsageRecord(**json.loads(line))
            except (ValueError, TypeError) as e:
                raise ValueError(f"{path}:{number}: not a usage record ({e})") from e
            by_model.setdefault(entry.model, []).append(entry)

    summaries = {}
    for model, entries in sorted(by_model.items()):
        latencies = sorted(e.latency_seconds for e in entries)
        summaries[model] = ModelUsage(
            calls=len(entries),
            failures=sum(not e.ok for e in entries),
            prompt_tokens=sum(e.prompt_tokens or 0 for e in entries),
            completion_tokens=sum(e.completion_tokens or 0 for e in entries),
            mean_latency_seconds=sum(latencies) / len(latencies),
            p95_latency_seconds=latencies[math.ceil(0.95 * len(latencies)) - 1],
        )
    return summaries
