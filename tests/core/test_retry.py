"""Tests for hellmholtz.core.retry and the retries of chat(). Time is faked."""

from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest

from aisuite.provider import LLMError
from hellmholtz.client import ClientManager, chat
from hellmholtz.core import retry
from hellmholtz.core.retry import RetryWaitExceeded, call_with_retry


@pytest.fixture
def slept(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(retry.time, "sleep", waits.append)
    return waits


def status_error(status, message="failed", retry_after=None):
    """An error wrapped the way the providers raise it, with the SDK error as cause."""
    headers = {} if retry_after is None else {"retry-after": str(retry_after)}
    response = httpx.Response(status, headers=headers, request=httpx.Request("POST", "http://x"))
    error = LLMError(f"API Error ({status}): {message}")
    error.__cause__ = openai.APIStatusError(message, response=response, body=None)
    return error


def connection_error():
    error = LLMError("Connection error: Connection error.")
    error.__cause__ = openai.APIConnectionError(request=httpx.Request("POST", "http://x"))
    return error


def run_chat(*outcomes, env=None):
    """chat() against a fake client that raises or returns *outcomes* in turn."""
    response = MagicMock(usage=None)
    response.choices[0].message.content = "answer"
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        response if outcome == "ok" else outcome for outcome in outcomes
    ]
    with (
        patch.object(ClientManager, "get_client", return_value=(client, "blablador:x")),
        patch.dict("os.environ", env or {}),
    ):
        return chat("blablador:x", [{"role": "user", "content": "hi"}]), client


def test_chat_waits_for_a_short_retry_after(slept):
    text, client = run_chat(status_error(429, retry_after=2), "ok")

    assert text == "answer"
    assert slept == [2.0]
    assert client.chat.completions.create.call_count == 2


def test_chat_fails_at_once_and_names_a_long_retry_after(slept):
    with pytest.raises(RetryWaitExceeded, match="120"):
        run_chat(status_error(429, retry_after=120))

    assert slept == []


def test_the_limit_covers_all_waits_of_one_call(slept):
    errors = [status_error(429, retry_after=20)] * 2

    with pytest.raises(RetryWaitExceeded, match="wait of 20s, more than the 10s left"):
        run_chat(*errors)

    assert slept == [20.0]


def test_429_without_header_names_the_lockout(slept):
    with pytest.raises(RetryWaitExceeded, match="61"):
        run_chat(status_error(429))


@pytest.mark.parametrize(
    "error, waits",
    [
        (status_error(502), [1.0]),
        (status_error(503), [10.0]),
        (connection_error(), [1.0]),
        (ConnectionError("refused"), [1.0]),
    ],
)
def test_chat_retries_restarts_and_lost_connections(slept, error, waits):
    text, _ = run_chat(error, "ok")

    assert text == "answer"
    assert slept == waits


def test_a_lasting_outage_raises_the_original_error(slept):
    errors = [connection_error() for _ in range(5)]

    with pytest.raises(LLMError, match="Connection error") as caught:
        run_chat(*errors)

    assert caught.value is errors[-1]
    assert slept == [1.0, 2.0, 4.0, 8.0]


@pytest.mark.parametrize(
    "error",
    [
        status_error(401, "invalid key"),
        status_error(400, "max_tokens must be below 500"),
        status_error(404, "no such model"),
        LLMError("Model 'x' is not currently available. Available models: Devstral-2503"),
    ],
)
def test_chat_does_not_retry_errors_that_will_repeat(slept, error):
    with pytest.raises(LLMError) as caught:
        run_chat(error)

    assert caught.value is error
    assert slept == []


def test_zero_turns_retries_off(slept):
    error = status_error(429, retry_after=2)

    with pytest.raises(LLMError) as caught:
        run_chat(error, env={"HELLM_MAX_RETRY_WAIT": "0"})

    assert caught.value is error
    assert slept == []


def test_call_with_retry_passes_arguments_and_reports_waits(slept):
    func = MagicMock(side_effect=[ConnectionError("refused"), "ok"])
    seen: list[float] = []

    result = call_with_retry(
        func, max_wait_seconds=5, on_wait=lambda delay, _: seen.append(delay), model="m"
    )

    assert result == "ok"
    assert seen == slept == [1.0]
    func.assert_called_with(model="m")


def test_sdk_retries_are_off_for_chat_only(monkeypatch):
    monkeypatch.setenv("BLABLADOR_API_KEY", "test-key")
    monkeypatch.setattr(ClientManager, "_default_instance", None)
    monkeypatch.setattr(ClientManager, "_single_attempt_instance", None)

    default, _ = ClientManager.get_client("blablador:x")
    single = ClientManager.without_sdk_retries(default)

    assert "max_retries" not in default.provider_configs["blablador"]
    assert single.provider_configs["blablador"]["max_retries"] == 0
    assert single.provider_configs["blablador"]["api_key"] == "test-key"
    assert ClientManager.without_sdk_retries(default) is single
