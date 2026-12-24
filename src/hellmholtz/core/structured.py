"""Chat calls that return schema-validated JSON."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import importlib
import json
import logging
import re
from typing import Any, Literal, overload

from pydantic import BaseModel

from hellmholtz.client import chat_raw
from hellmholtz.core.logging_utils import failures_handled_downstream, log_failure

__all__ = ["StructuredOutputError", "chat_structured"]

logger = logging.getLogger(__name__)

Mode = Literal["auto", "json_schema", "json_object", "prompt"]

_CODE_FENCE = re.compile(r"```(?:json)?[ \t]*\n(.*)\n[ \t]*```", re.DOTALL | re.IGNORECASE)


class StructuredOutputError(RuntimeError):
    """Raised when the model gave no usable JSON.

    Attributes:
        raw_text: The last answer of the model.
        validation_error: Why it was rejected; None if the answer was cut off.
    """

    def __init__(
        self, message: str, raw_text: str, validation_error: Exception | None = None
    ) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.validation_error = validation_error


@overload
def chat_structured[ModelT: BaseModel](
    model: str,
    messages: Sequence[Mapping[str, Any]],
    schema: type[ModelT],
    *,
    mode: Mode = ...,
    max_retries: int = ...,
    **kwargs: Any,
) -> ModelT: ...


@overload
def chat_structured(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    schema: dict[str, Any],
    *,
    mode: Mode = ...,
    max_retries: int = ...,
    **kwargs: Any,
) -> Any: ...


def chat_structured(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    schema: type[BaseModel] | dict[str, Any],
    *,
    mode: Mode = "auto",
    max_retries: int = 1,
    **kwargs: Any,
) -> Any:
    """Chat with *model* and return an answer that matches *schema*.

    Args:
        model: Model identifier (``provider:model``).
        messages: Chat messages.
        schema: A Pydantic model class, or a JSON Schema as a dict.
        mode: ``"json_schema"`` and ``"json_object"`` set ``response_format``,
            ``"prompt"`` only asks for JSON in a system message. ``"auto"`` uses
            ``json_schema`` and switches to ``prompt`` if the provider rejects
            ``response_format``.
        max_retries: Extra requests after an answer that fails to parse or validate.
        **kwargs: Passed through to :func:`hellmholtz.client.chat_raw`.

    Returns:
        An instance of the Pydantic model, or the parsed JSON for a dict schema.
        A dict schema is checked in full only if ``jsonschema`` is installed;
        without it the answer must be a JSON object that has the top-level
        ``required`` keys.

    Raises:
        StructuredOutputError: The answer was cut off, or was still invalid after
            all retries.
        ValueError: Unknown mode, or a dict that is not a valid JSON Schema.
    """
    if mode not in ("auto", "json_schema", "json_object", "prompt"):
        raise ValueError(f"Unknown structured output mode: {mode!r}")

    if isinstance(schema, dict):
        _check_schema(schema)
        json_schema = schema
        name = str(schema.get("title", "response"))
    else:
        json_schema = schema.model_json_schema()
        name = schema.__name__
    # OpenAI only accepts this character set and length for schema names.
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:64] or "response"

    active = "json_schema" if mode == "auto" else mode
    conversation = list(messages)
    retries = 0
    while True:
        request, call_args = _build_request(active, conversation, json_schema, name, kwargs)
        if mode == "auto" and active == "json_schema":
            response = _try_response_format(model, request, call_args)
            if response is None:
                active = "prompt"
                continue
        else:
            response = chat_raw(model, request, **call_args)

        choice = response.choices[0]
        text = str(choice.message.content or "")
        if getattr(choice, "finish_reason", None) == "length":
            raise StructuredOutputError(
                f"The answer of {model} was cut off before the JSON was complete; "
                "raise max_tokens.",
                raw_text=text,
            )
        try:
            result = _parse(text, schema)
        except ValueError as e:
            if retries >= max_retries:
                raise StructuredOutputError(
                    f"{model} gave no valid JSON after {retries + 1} attempt(s): {e}",
                    raw_text=text,
                    validation_error=e,
                ) from e
            retries += 1
            conversation += [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": f"That answer is invalid: {e}\nReply with the corrected JSON only.",
                },
            ]
            continue
        if mode == "auto":
            logger.info(f"Structured output from {model} used {active} mode")
        return result


def _build_request(
    mode: str,
    messages: list[Mapping[str, Any]],
    json_schema: dict[str, Any],
    name: str,
    kwargs: dict[str, Any],
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """Messages and call arguments for one request in *mode*."""
    call_args = dict(kwargs)
    if mode == "json_schema":
        call_args["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": name, "schema": json_schema, "strict": True},
        }
        return messages, call_args
    if mode == "json_object":
        call_args["response_format"] = {"type": "json_object"}
    return _with_instruction(messages, json_schema), call_args


def _try_response_format(
    model: str, messages: list[Mapping[str, Any]], call_args: dict[str, Any]
) -> Any:
    """:func:`chat_raw`, or None if the server rejects ``response_format``."""
    try:
        with failures_handled_downstream():
            return chat_raw(model, messages, **call_args)
    except Exception as e:
        if not _rejects_response_format(e):
            log_failure(logger, f"Structured chat failed for {model}: {e}")
            raise
        logger.debug(f"{model} rejected response_format: {e}")
        return None


def _with_instruction(
    messages: list[Mapping[str, Any]], json_schema: dict[str, Any]
) -> list[Mapping[str, Any]]:
    """Add the schema to the system message, creating one if there is none.

    A second system message would be dropped or refused by some providers.
    """
    instruction = (
        "Reply with a single JSON document that matches this JSON Schema, "
        f"and nothing else:\n{json.dumps(json_schema)}"
    )
    if messages and messages[0].get("role") == "system":
        content = messages[0].get("content")
        if isinstance(content, str):
            return [{**messages[0], "content": f"{content}\n\n{instruction}"}, *messages[1:]]
    return [{"role": "system", "content": instruction}, *messages]


def _rejects_response_format(error: BaseException) -> bool:
    """True if the server answered 400/422 because of ``response_format``.

    The providers wrap the OpenAI status error in ``LLMError``, so the status
    code is found on the cause or context of the raised exception.
    """
    message = str(error).lower()
    if "response_format" not in message and "json_schema" not in message:
        return False
    current: BaseException | None = error
    while current is not None:
        if getattr(current, "status_code", None) in (400, 422):
            return True
        current = current.__cause__ or current.__context__
    return False


def _check_schema(schema: dict[str, Any]) -> None:
    """Refuse a broken schema before any request is sent (needs ``jsonschema``)."""
    jsonschema = _import_jsonschema()
    if jsonschema is None:
        return
    try:
        jsonschema.validators.validator_for(schema).check_schema(schema)
    except jsonschema.SchemaError as e:
        raise ValueError(f"Invalid JSON Schema: {e.message}") from e


def _import_jsonschema() -> Any:
    """The optional ``jsonschema`` package, or None if it is not installed."""
    try:
        return importlib.import_module("jsonschema")
    except ImportError:
        return None


def _parse(text: str, schema: type[BaseModel] | dict[str, Any]) -> Any:
    """Parse a bare or code-fenced JSON document and validate it."""
    document = text.strip()
    fenced = _CODE_FENCE.fullmatch(document)
    data = json.loads(fenced.group(1) if fenced else document)

    if not isinstance(schema, dict):
        return schema.model_validate(data)

    jsonschema = _import_jsonschema()
    if jsonschema is not None:
        try:
            jsonschema.validate(data, schema)
        except jsonschema.ValidationError as e:
            raise ValueError(f"{e.json_path}: {e.message}") from e
    elif not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    elif missing := [key for key in schema.get("required", []) if key not in data]:
        raise ValueError(f"Missing required keys: {', '.join(missing)}")
    return data
