# T19 Remaining quality checks

Issue: #81

Status: to build. Nothing here exists on main. The workflow `quality.yml` and `scripts/ci_annotations.py` are proposed in PR #59, not merged.

## Purpose

#22 lists more checks than PR #59 adds. This task adds the ones that D11 selects and records the others as descoped.

## Public interface

Jobs in `.github/workflows/quality.yml`. The proposal for D11 has two:

| Job | Command | Configuration |
| --- | --- | --- |
| `docstrings` | `poetry run ruff check --select D103,D102,D101 src/hellmholtz` | per-file exceptions in `pyproject.toml` for what is missing today |
| `api-changes` | `griffe check hellmholtz --against LAST_TAG --search src` | none |

`griffe` would be a new development dependency. PR #64 already installs it in the docs step, as a part of `mkdocstrings[python]`.

## Inputs and outputs

Input is the source tree, and for `api-changes` also the last release tag, so the checkout needs the tags. Output is an exit code and one annotation per finding on the changed line.

## Invariants and error behaviour

- `docstrings` fails on a new public function without a docstring. Existing gaps are listed as exceptions, and the list may only get shorter.
- `api-changes` reports removed or changed public functions. It fails only if `CHANGELOG.md` has no entry under "Changed" or "Removed" in the same pull request.
- Both run without secrets, so they work for pull requests from forks.

## Limits

Target: each job is done within 3 minutes.

## Tests to write

If `scripts/ci_annotations.py` gets a new parser: a test with a saved output of the tool, next to the existing ones of PR #59.

## Acceptance criteria

1. The jobs `docstrings` and `api-changes`, or those that D11 selects instead, are green on `main`.
2. A test branch that adds a public function without a docstring turns `docstrings` red, with an annotation on that line.
3. A test branch that renames `hellmholtz.client.chat` turns `api-changes` red.
4. The issue of this task lists every item of #22 as done or descoped.

## Non-goals

Test sharding, coverage limits per module, benchmarks of the package's own speed. See D11.

## Open questions

- D11: which checks.
