"""Tests for schema-validated chat output."""

from __future__ import annotations

from collections.abc import Iterator
import json
import logging
import sys
from typing import Any
from unittest.mock import MagicMock, patch

from aisuite.provider import LLMError
import httpx
import openai
from pydantic import BaseModel
import pytest

from hellmholtz.client import ClientManager
from hellmholtz.core.structured import StructuredOutputError, chat_structured


class City(BaseModel):
    name: str
    population: int


SCHEMA: dict[str, Any] = {
    "title": "city",
    "type": "object",
    "properties": {"name": {"type": "string"}, "population": {"type": "integer"}},
    "required": ["name", "population"],
}
GOOD = '{"name": "Berlin", "population": 3600000}'
MESSAGES = [{"role": "user", "content": "Largest city?"}]


def response(content: str | None, finish_reason: str = "stop") -> MagicMock:
    mock = MagicMock()
    mock.choices[0].message.content = content
    mock.choices[0].finish_reason = finish_reason
    return mock


def provider_error(status: int, message: str) -> LLMError:
    """An LLMError chained to an OpenAI status error, as the providers raise it."""
    request = httpx.Request("POST", "http://test/v1/chat/completions")
    status_error = openai.APIStatusError(
        message, response=httpx.Response(status, request=request), body=None
    )
    error = LLMError(f"Bad Request: {message}")
    error.__cause__ = status_error
    return error


@pytest.fixture
def create() -> Iterator[MagicMock]:
    """The mocked ``chat.completions.create`` of the aisuite client."""
    client = MagicMock()
    with patch.object(ClientManager, "_default_instance", client):
        yield client.chat.completions.create


@pytest.fixture(params=[True, False], ids=["jsonschema", "no-jsonschema"])
def with_jsonschema(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> bool:
    if request.param:
        pytest.importorskip("jsonschema")
    else:
        monkeypatch.setitem(sys.modules, "jsonschema", None)
    return bool(request.param)


@pytest.mark.parametrize("model", ["blablador:alias-fast", "openai:gpt-4o"])
def test_pydantic_success(create: MagicMock, model: str) -> None:
    create.return_value = response(GOOD)

    assert chat_structured(model, MESSAGES, City) == City(name="Berlin", population=3600000)

    call = create.call_args.kwargs
    assert call["model"] == model
    assert call["messages"] == MESSAGES
    assert call["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "City", "schema": City.model_json_schema(), "strict": True},
    }


def test_dict_schema_success(create: MagicMock, with_jsonschema: bool) -> None:
    create.return_value = response(GOOD)

    assert chat_structured("openai:gpt-4o", MESSAGES, SCHEMA) == json.loads(GOOD)


@pytest.mark.parametrize("fence", ["```json", "```"])
def test_code_fenced_json(create: MagicMock, fence: str) -> None:
    create.return_value = response(f"{fence}\n{GOOD}\n```\n")

    assert chat_structured("openai:gpt-4o", MESSAGES, City).name == "Berlin"


def test_json_inside_prose_is_refused(create: MagicMock) -> None:
    create.return_value = response(f"Here it is: {GOOD}")

    with pytest.raises(StructuredOutputError):
        chat_structured("openai:gpt-4o", MESSAGES, City, max_retries=0)


@pytest.mark.parametrize(
    ("mode", "response_format"), [("json_object", {"type": "json_object"}), ("prompt", None)]
)
def test_modes_with_instruction(
    create: MagicMock, mode: Any, response_format: dict[str, str] | None
) -> None:
    create.return_value = response(GOOD)

    chat_structured("openai:gpt-4o", MESSAGES, SCHEMA, mode=mode, max_tokens=100)

    call = create.call_args.kwargs
    assert call.get("response_format") == response_format
    assert call["max_tokens"] == 100
    system, user = call["messages"]
    assert system["role"] == "system"
    assert json.dumps(SCHEMA) in system["content"]
    assert user == MESSAGES[0]


def test_instruction_extends_existing_system_message(create: MagicMock) -> None:
    create.return_value = response(GOOD)
    messages = [{"role": "system", "content": "Be brief."}, *MESSAGES]

    chat_structured("openai:gpt-4o", messages, SCHEMA, mode="prompt")

    sent = create.call_args.kwargs["messages"]
    assert [m["role"] for m in sent] == ["system", "user"]
    assert sent[0]["content"].startswith("Be brief.\n\n")
    assert messages[0]["content"] == "Be brief."


@pytest.mark.parametrize("status", [400, 422])
def test_auto_falls_back_to_prompt(
    create: MagicMock, caplog: pytest.LogCaptureFixture, status: int
) -> None:
    error = provider_error(status, "response_format is not supported")
    create.side_effect = [error, response(GOOD)]

    with caplog.at_level(logging.INFO):
        chat_structured("blablador:alias-fast", MESSAGES, City)

    second = create.call_args.kwargs
    assert "response_format" not in second
    assert second["messages"][0]["role"] == "system"
    assert "used prompt mode" in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_auto_falls_back_on_wrapped_openai_error(create: MagicMock) -> None:
    """aisuite's OpenAI provider leaves the status error only as the context."""
    cause = provider_error(400, "Invalid schema for response_format").__cause__
    error = LLMError(f"An error occurred: Error code: 400 - {cause}")
    error.__context__ = cause
    create.side_effect = [error, response(GOOD)]

    assert chat_structured("openai:gpt-4o", MESSAGES, City).name == "Berlin"


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "Invalid API key"),
        (400, "maximum context length exceeded"),
        (500, "response_format handler crashed"),
    ],
)
def test_auto_propagates_other_errors(create: MagicMock, status: int, message: str) -> None:
    error = provider_error(status, message)
    create.side_effect = error

    with pytest.raises(LLMError) as raised:
        chat_structured("openai:gpt-4o", MESSAGES, City)

    assert raised.value is error
    assert create.call_count == 1


def test_explicit_json_schema_mode_does_not_fall_back(create: MagicMock) -> None:
    create.side_effect = provider_error(400, "response_format is not supported")

    with pytest.raises(LLMError):
        chat_structured("openai:gpt-4o", MESSAGES, City, mode="json_schema")

    assert create.call_count == 1


def test_retry_feeds_back_error(create: MagicMock) -> None:
    create.side_effect = [response("not json"), response(GOOD)]

    assert chat_structured("openai:gpt-4o", MESSAGES, City).name == "Berlin"

    messages = create.call_args.kwargs["messages"]
    assert messages[:2] == [*MESSAGES, {"role": "assistant", "content": "not json"}]
    assert messages[2]["role"] == "user"
    assert "Expecting value" in messages[2]["content"]


def test_retries_exhausted(create: MagicMock) -> None:
    create.return_value = response('{"name": "Berlin"}')

    with pytest.raises(StructuredOutputError) as raised:
        chat_structured("openai:gpt-4o", MESSAGES, City, max_retries=2)

    assert create.call_count == 3
    assert raised.value.raw_text == '{"name": "Berlin"}'
    assert "population" in str(raised.value.validation_error)


def test_empty_answer(create: MagicMock) -> None:
    create.return_value = response(None)

    with pytest.raises(StructuredOutputError) as raised:
        chat_structured("openai:gpt-4o", MESSAGES, City, max_retries=0)

    assert raised.value.raw_text == ""


def test_truncated_answer(create: MagicMock) -> None:
    create.return_value = response('{"name": "Ber', finish_reason="length")

    with pytest.raises(StructuredOutputError, match="cut off.*max_tokens") as raised:
        chat_structured("openai:gpt-4o", MESSAGES, City)

    assert raised.value.raw_text == '{"name": "Ber'
    assert create.call_count == 1


@pytest.mark.parametrize("answer", ['{"name": "Berlin"}', "[1]"])
def test_dict_schema_rejects(create: MagicMock, with_jsonschema: bool, answer: str) -> None:
    create.return_value = response(answer)

    with pytest.raises(StructuredOutputError):
        chat_structured("openai:gpt-4o", MESSAGES, SCHEMA, max_retries=0)


def test_dict_schema_types_checked_only_with_jsonschema(
    create: MagicMock, with_jsonschema: bool
) -> None:
    create.return_value = response('{"name": "Berlin", "population": "many"}')

    if with_jsonschema:
        with pytest.raises(StructuredOutputError, match="population"):
            chat_structured("openai:gpt-4o", MESSAGES, SCHEMA, max_retries=0)
    else:
        assert chat_structured("openai:gpt-4o", MESSAGES, SCHEMA)["population"] == "many"


def test_broken_schema_sends_nothing(create: MagicMock) -> None:
    pytest.importorskip("jsonschema")

    with pytest.raises(ValueError, match="Invalid JSON Schema"):
        chat_structured("openai:gpt-4o", MESSAGES, {"type": "nonsense"})

    create.assert_not_called()


def test_unknown_mode(create: MagicMock) -> None:
    with pytest.raises(ValueError, match="Unknown structured output mode"):
        chat_structured("openai:gpt-4o", MESSAGES, City, mode="xml")  # type: ignore[call-overload]

    create.assert_not_called()
