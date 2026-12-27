# T26 Structured output against real providers

Issue: #6

Status: to build. Nothing here exists on main. `chat_structured()` and `hellm chat --json-schema` are proposed in PR #61, not merged. They were tested with mocks only.

## Purpose

#6 asks for tests with Blablador, OpenAI and a local model. Providers differ in whether they accept a JSON schema, only JSON mode, or neither. This task finds out which one each provider does and keeps a test for it.

## Public interface

No change. A new test file `tests/integrations/test_structured_live.py`.

| Setting | Default | Meaning |
| --- | --- | --- |
| `HELLM_LIVE_TESTS` | `0` | The live tests run only with `1`, so a key in the shell does not start them by accident |

## Inputs and outputs

Input: a Pydantic model with a string, an integer, a list and a nested object, and one short prompt per provider. Output: a validated object, and for the docs a table with provider, model, mode that worked, date.

## Invariants and error behaviour

- A provider without a key, or without a running server, is skipped with a reason.
- Each provider gets at most 4 requests per run.
- The tests check the shape and simple facts, not the wording.
- No key and no full answer is printed on failure.

## Limits

Target: the whole file finishes within 2 minutes.

## Tests to write

`test_schema_mode`, `test_json_mode`, `test_auto_mode_picks_a_working_mode`, `test_cli_json_schema`, each with the parameters `blablador:alias-fast`, `openai:MODEL` and `ollama:MODEL`. The model names are read from the settings where the package has one.

## Acceptance criteria

1. Without `HELLM_LIVE_TESTS` all tests of the file are skipped and need no network.
2. Live model run: the tests pass for Blablador and at least one of OpenAI and Ollama.
3. `docs/usage.md` has the table.
4. A provider that fails has either a fix in `core/structured.py` with a mocked test, or a line in the table that says so.

## Non-goals

- Running these tests in CI.
- Streaming structured output.

## Open questions

- Is an OpenAI key available? If not, #6 is closed with Blablador and Ollama and a note.
