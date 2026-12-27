# T31 Tests against the real aisuite

Issue: #89

Status: to build. Nothing here exists on main.

## Purpose

The repository root has a folder `aisuite/` with a small stand-in for the library of the same name. Python finds it first whenever the root is on the path. All tests therefore run against the stand-in. This hides a defect in the fallback chain and would make tests of the agent loop (T33) meaningless.

On 25 December the tests were run without the folder: 1597 passed and 2 failed, both in `tests/core/test_client_fallback.py`. The cause is in the code: the real library has a provider called `mistral`, so `_qualify_fallback("mistral")` returns `mistral` unchanged, and the call then fails because the name has no provider part.

## Public interface

No change for users, except that a bare name without a colon in `--fallback` or `HELLM_FALLBACK_MODELS` always means an Ollama model:

| Entry | Result |
| --- | --- |
| `ollama` | `ollama:` plus the default model |
| `mistral`, `llama3.2` | `ollama:mistral`, `ollama:llama3.2` |
| `llama3.2:3b` | `ollama:llama3.2:3b` |
| `openai:gpt-4o` | unchanged |
| `mistral:7b` | unchanged, provider `mistral`. A Mistral model in Ollama has to be written `ollama:mistral:7b` |

## Inputs and outputs

Not applicable.

## Invariants and error behaviour

- `aisuite/` is deleted. The tests that need fakes patch `hellmholtz.client`, as most do already.
- `mistral:7b` is logged as a warning that names the Ollama spelling, because both readings are possible.
- Tests still send no request.

## Limits

Target: the test run does not get slower by more than 10 seconds.

## Tests to write

- `tests/core/test_client_fallback.py`: the table above.
- `tests/core/test_client.py`: `test_real_aisuite_is_used` checks that `aisuite.__file__` is not inside the repository, and that the real `ProviderFactory` accepts `blablador` after `get_client()`.

## Acceptance criteria

1. `git ls-files aisuite` prints nothing.
2. `python -c "import aisuite; print(aisuite.__file__)"` in the repository root prints a path in `site-packages`.
3. The two tests that failed without the folder pass unchanged.
4. `mypy` and the documentation build work without the folder.

## Non-goals

A new version of aisuite, or replacing its private function `ProviderFactory.get_supported_providers`, which the client patches.

## Open questions

None.
