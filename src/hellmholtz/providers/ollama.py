"""Local Ollama discovery helpers.

Ollama is served by aisuite's built-in ``ollama`` provider, so this module only
adds what aisuite does not: probing whether a local server is running, listing
the models installed on it, choosing one to use as a fallback target, and
pulling, inspecting and deleting models.

These use Ollama's native ``/api`` endpoints with the standard library only.
Failures are reported through return values or :class:`OllamaUnavailableError`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.client import HTTPException
import json
import logging
from typing import Any
import urllib.error
import urllib.request

from hellmholtz.core.config import get_settings

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_TIMEOUT",
    "PULL_TIMEOUT",
    "OllamaUnavailableError",
    "delete_model",
    "get_base_url",
    "is_available",
    "list_models",
    "pull_model",
    "qualify",
    "resolve_model",
    "show_model",
]

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_TIMEOUT = 3.0
#: Socket timeout of a pull. It bounds the connect and each wait for the next
#: progress line, not the whole download. Generous because the server can stay
#: silent while it verifies a large model.
PULL_TIMEOUT = 300.0

PROVIDER_PREFIX = "ollama:"


class OllamaUnavailableError(RuntimeError):
    """Raised when the Ollama server or the requested model cannot be used."""


def get_base_url() -> str:
    """Return the Ollama server root (no trailing slash, no ``/v1`` suffix)."""
    url = get_settings().ollama_base_url or DEFAULT_BASE_URL
    url = url.rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


def qualify(model: str) -> str:
    """Return *model* as an aisuite identifier (``ollama:<name>``).

    Ollama model names themselves contain colons (``llama3.2:3b``), so the
    prefix is added unless it is already present.
    """
    return model if model.startswith(PROVIDER_PREFIX) else f"{PROVIDER_PREFIX}{model}"


def list_models(timeout: float = DEFAULT_TIMEOUT) -> list[str]:
    """Return the names of locally installed Ollama models.

    Raises:
        OllamaUnavailableError: If the server cannot be reached or answers with
            something that is not an Ollama model listing.
    """
    url = f"{get_base_url()}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310  # nosec B310
            payload = json.loads(response.read().decode("utf-8"))
        return [entry["name"] for entry in payload.get("models", [])]
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        raise OllamaUnavailableError(f"Ollama is not reachable at {get_base_url()}: {e}") from e
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise OllamaUnavailableError(f"Unexpected response from {url}: {e}") from e


def is_available(timeout: float = DEFAULT_TIMEOUT) -> bool:
    """Return True if an Ollama server answers at the configured URL."""
    try:
        list_models(timeout=timeout)
    except OllamaUnavailableError:
        return False
    return True


def resolve_model(preferred: str | None = None, timeout: float = DEFAULT_TIMEOUT) -> str:
    """Pick the Ollama model to use and return it as ``ollama:<name>``.

    Precedence: *preferred* argument > ``HELLM_OLLAMA_MODEL`` > the first
    installed model. An explicitly requested model is returned as-is without
    consulting the server, so that a missing model surfaces as a normal chat
    error rather than being silently swapped for a different one.

    Raises:
        OllamaUnavailableError: If nothing was requested and the server is
            unreachable or has no models installed.
    """
    requested = preferred or get_settings().ollama_model
    if requested:
        return qualify(requested)

    installed = list_models(timeout=timeout)
    if not installed:
        raise OllamaUnavailableError(
            f"Ollama is running at {get_base_url()} but has no models installed "
            "(try `ollama pull llama3.2`)"
        )
    return qualify(installed[0])


def _error_detail(error: urllib.error.HTTPError) -> str:
    """The ``error`` field of an Ollama error body, or the HTTP reason."""
    try:
        return str(json.loads(error.read().decode("utf-8"))["error"])
    except (OSError, ValueError, KeyError, TypeError):
        return str(error.reason)


@contextmanager
def _request(method: str, path: str, model: str, timeout: float) -> Iterator[Any]:
    """Send ``{"model": model}`` to *path*, turning failures into readable errors."""
    base_url = get_base_url()
    body: dict[str, Any] = {"model": model}
    if path == "/api/pull":
        body["stream"] = True
    request = urllib.request.Request(  # noqa: S310
        f"{base_url}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310  # nosec B310
            yield response
    except urllib.error.HTTPError as e:
        if e.code == 404 and path != "/api/pull":
            raise OllamaUnavailableError(f"Model '{model}' is not installed on {base_url}") from e
        raise OllamaUnavailableError(
            f"Ollama returned HTTP {e.code} for {path}: {_error_detail(e)}"
        ) from e
    except urllib.error.URLError as e:
        raise OllamaUnavailableError(f"Ollama is not reachable at {base_url}: {e}") from e
    except (OSError, HTTPException) as e:
        raise OllamaUnavailableError(f"Connection to Ollama at {base_url} failed: {e!r}") from e
    except ValueError as e:
        raise OllamaUnavailableError(f"Unexpected response from {base_url}{path}: {e}") from e


def pull_model(
    name: str,
    on_progress: Callable[[str, int | None, int | None], None] | None = None,
) -> None:
    """Download a model to the local server.

    There is no limit on the total duration; see :data:`PULL_TIMEOUT`.

    Args:
        name: Ollama model name, without the ``ollama:`` prefix.
        on_progress: Called as ``on_progress(status, completed, total)`` for each
            progress line. The byte counts are None for steps that have none.

    Raises:
        OllamaUnavailableError: If the server cannot be reached, reports an
            error, or ends the stream before reporting success.
    """
    status = None
    with _request("POST", "/api/pull", name, PULL_TIMEOUT) as response:
        for line in response:
            if not line.strip():
                continue
            update = json.loads(line)
            if "error" in update:
                raise OllamaUnavailableError(f"Pulling '{name}' failed: {update['error']}")
            status = update.get("status", "")
            if on_progress:
                on_progress(status, update.get("completed"), update.get("total"))
    if status != "success":
        raise OllamaUnavailableError(
            f"Pulling '{name}' was cut off before Ollama reported success "
            f"(last status: {status or 'none'})"
        )


def delete_model(name: str, timeout: float = DEFAULT_TIMEOUT) -> None:
    """Remove an installed model.

    Raises:
        OllamaUnavailableError: If the model is not installed or the server fails.
    """
    with _request("DELETE", "/api/delete", name, timeout):
        pass


def show_model(name: str, timeout: float = DEFAULT_TIMEOUT) -> dict[str, str | int | None]:
    """Return ``family``, ``parameter_size``, ``quantization_level`` and ``context_length``.

    A value Ollama does not report is None.

    Raises:
        OllamaUnavailableError: If the model is not installed or the server fails.
    """
    with _request("POST", "/api/show", name, timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    details = payload.get("details") or {}
    info = payload.get("model_info") or {}
    return {
        "family": details.get("family"),
        "parameter_size": details.get("parameter_size"),
        "quantization_level": details.get("quantization_level"),
        # model_info keys carry the architecture, e.g. "llama.context_length"
        "context_length": info.get(f"{info.get('general.architecture')}.context_length"),
    }
