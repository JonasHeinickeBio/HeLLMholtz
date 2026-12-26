"""Retries for rate limits, model restarts and lost connections.

:func:`retry_with_backoff` serves the benchmark, which counts attempts and can wait for
minutes. :func:`call_with_retry` serves single chat calls, which have a limit on the total wait.
"""

from collections.abc import Callable
import logging
import random
import re
import time
from typing import Any

import httpx
import openai

from aisuite.provider import LLMError

logger = logging.getLogger(__name__)


def is_retryable(error: Exception) -> bool:
    """Check if an error is retryable (transient network/server issues)."""
    error_str = str(error).lower()
    # Retry on common transient errors
    retryable_patterns = [
        "502",
        "proxy error",
        "bad gateway",
        "503",
        "service unavailable",
        "504",
        "gateway timeout",
        "500",
        "internal server error",
        "connection",
        "timeout",
        "network",
        "rate limit",
        "429",
    ]
    return any(pattern in error_str for pattern in retryable_patterns)


def is_rate_limited(error: Exception) -> bool:
    text = str(error).lower()
    return "429" in text or "too many requests" in text or "rate limit" in text


def is_model_unavailable(error: Exception) -> bool:
    text = str(error).lower()
    return "503" in text or "temporarily unavailable" in text or "service unavailable" in text


def retry_after_seconds(error: BaseException) -> float | None:
    """Seconds the API asked us to wait (``Retry-After``), searching the exception chain."""
    seen: set[int] = set()
    err: BaseException | None = error
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        headers = getattr(getattr(err, "response", None), "headers", None)
        value = headers.get("retry-after") if headers is not None else None
        try:
            if value is not None:
                return max(0.0, float(value))
        except (TypeError, ValueError):
            pass
        err = err.__cause__ or err.__context__
    match = re.search(r"retry[- ]after\D{0,3}(\d+(?:\.\d+)?)", str(error), re.IGNORECASE)
    return float(match.group(1)) if match else None


def retry_with_backoff(
    func: Callable[..., Any],
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    backoff_factor: float = 2.0,
    on_rate_limit: Callable[[float], None] | None = None,
) -> Any:
    """Retry a function with exponential backoff for retryable errors.

    Rate limiting (HTTP 429) gets two extra attempts and waits as long as the API asks
    (``Retry-After``). Blablador throttles the model for 60 s after a first violation and
    120 s after each further one, so without the header the wait is 61 s, then 121 s:
    retrying sooner only extends the lockout. A 503 means the model is being restarted: it gets
    two extra attempts with waits of 10, 30 and 90 s. ``on_rate_limit`` receives the length of
    every lockout, so that other workers of the same model can wait it out as well.
    """
    last_exception = None
    attempt = 0
    while True:
        try:
            return func()
        except Exception as e:
            last_exception = e
            limited = is_rate_limited(e)
            unavailable = not limited and is_model_unavailable(e)
            budget = max_retries + (2 if limited or unavailable else 0)

            if limited:
                asked = retry_after_seconds(e)
                delay = min(asked + 1.0, 180.0) if asked else (61.0 if attempt == 0 else 121.0)
            elif unavailable:
                # The model is restarting; a few seconds of backoff would only burn the budget.
                delay = min(10.0 * 3**attempt, 90.0)
            else:
                delay = min(base_delay * (backoff_factor**attempt), max_delay)
            jitter = random.uniform(0.1, 1.0) * delay * 0.1  # nosec: non-cryptographic jitter
            total_delay = delay + jitter
            # Report every 429, also the one that exhausts the budget: the lockout is real
            # and the next prompt or worker must not send into it.
            if limited and on_rate_limit:
                on_rate_limit(total_delay)
            if attempt >= budget or not is_retryable(e):
                raise e

            logger.warning(
                f"Attempt {attempt + 1}/{budget + 1} failed with retryable error: "
                f"{str(e)[:200]}. Retrying in {total_delay:.1f}s..."
            )
            time.sleep(total_delay)
            attempt += 1

    raise last_exception  # pragma: no cover


class RetryWaitExceeded(LLMError):
    """The provider asks for a longer wait than the caller allows."""


def _status_code(error: BaseException) -> int | None:
    """HTTP status of the response behind *error*, searching the exception chain."""
    seen: set[int] = set()
    err: BaseException | None = error
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        for source in (err, getattr(err, "response", None)):
            status = getattr(source, "status_code", None)
            if isinstance(status, int):
                return status
        err = err.__cause__ or err.__context__
    return None


def _is_connection_error(error: BaseException) -> bool:
    """Whether a lost connection or a timeout is behind *error*."""
    seen: set[int] = set()
    err: BaseException | None = error
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        if isinstance(
            err, (openai.APIConnectionError, httpx.TransportError, ConnectionError, TimeoutError)
        ):
            return True
        err = err.__cause__ or err.__context__
    return False


def call_with_retry(
    func: Callable[..., Any],
    *,
    max_wait_seconds: float,
    on_wait: Callable[[float, Exception], None] | None = None,
    **kwargs: Any,
) -> Any:
    """Call ``func(**kwargs)``, waiting out rate limits, restarts and lost connections.

    Errors are told apart by HTTP status and exception type rather than by message, because
    the message for an unknown model lists model names whose digits look like status codes.

    Args:
        func: The call to make.
        max_wait_seconds: Longest total wait between attempts. ``0`` turns retries off.
        on_wait: Called with the delay and the error before each wait.

    Raises:
        RetryWaitExceeded: If the provider asks for a longer wait than is left.
    """
    waited = 0.0
    attempt = 0
    while True:
        try:
            return func(**kwargs)
        except Exception as e:
            status = _status_code(e)
            limited = status == 429 or (status is None and is_rate_limited(e))
            transient = (
                limited
                or (status is not None and (status == 408 or status >= 500))
                or (status is None and _is_connection_error(e))
            )
            if max_wait_seconds <= 0 or not transient:
                raise

            asked = retry_after_seconds(e)
            if asked is not None:
                delay = max(asked, 1.0)
            elif limited:
                delay = 61.0 if attempt == 0 else 121.0
            elif status == 503:
                delay = min(10.0 * 3**attempt, 90.0)
            else:
                delay = min(2.0**attempt, 30.0)

            left = max_wait_seconds - waited
            if delay > left:
                if limited or asked is not None:
                    raise RetryWaitExceeded(
                        f"The provider needs a wait of {delay:g}s, more than the {left:g}s "
                        f"left of {max_wait_seconds:g}s: {e}"
                    ) from e
                raise
            if on_wait:
                on_wait(delay, e)
            time.sleep(delay)
            waited += delay
            attempt += 1
