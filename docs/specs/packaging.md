Status: as built on main (d1a07f7), taken from the code.

# Packaging

## Purpose

`pyproject.toml` defines the `hellmholtz` distribution, its extras and tool settings. `poetry-core` builds it and `publish.yml` releases it; lock files and pre-commit hooks sit beside it.

## Public interface

| Item | Value |
| --- | --- |
| Name, version | `hellmholtz`, 0.6.7 |
| Python | `>=3.12,<3.15` |
| Build backend | `poetry.core.masonry.api` |
| Packages | `hellmholtz` from `src/` |
| Console scripts | `hellm` and `hellm-setup`, both `hellmholtz.cli:main` |
| Licence | MIT |

| Dependency | Constraint |
| --- | --- |
| `aisuite` | `>=0.2.0,<0.3` |
| `httpx` | `>=0.28.1,<1` |
| `jinja2` | `>=3.1.6,<4` |
| `openai` | `>=2.54.0,<3` |
| `pydantic` | `>=2.13.5,<3` |
| `python-dotenv` | `>=1.2.3,<2` |
| `pyyaml` | `>=6.0.3,<7` |
| `requests` | `>=2.34.2,<3` |
| `rich` | `>=13.9.4,<14` |
| `tqdm` | `>=4.67.3,<5` |
| `typer` | `>=0.27.2,<0.28` |

| Extra | Contents |
| --- | --- |
| `eval` | `lm-eval>=0.4.13,<0.5` |
| `proxy` | `litellm[proxy]>=1.103.2,<2` |
| `mcp` | `mcp>=2.2.0,<3` |
| `reporting` | `matplotlib>=3.11.1,<4`, `numpy>=2.5.3,<3`, `scipy>=1.18.1,<2`, `seaborn>=0.13.2,<0.14` |

Development groups (not published): `test` (pytest, pytest-cov), `lint` (ruff, pre-commit), `typing` (mypy, type stubs), `security` (bandit), `reporting` (mirrors the extra).

Shell scripts in the repository root, not installed by the package:

```text
hellm-setup  [--api-key KEY] [--base-url URL] [--default-models LIST] [--show] [--help]
hellm-config [--set-api-key KEY] [--set-base-url URL] [--set-default-models LIST] [--show] [--help]
```

Both write `~/.config/hellmholtz/.env`.

## Inputs and outputs

| File | Role |
| --- | --- |
| `pyproject.toml` | metadata, dependencies, ruff, mypy, pytest, coverage, bandit |
| `poetry.lock` | lock used by the workflows |
| `uv.lock` | second lock file, not used by any workflow |
| `requirements.txt` | pinned runtime and reporting packages |
| `poetry.toml` | in-project virtualenv |
| `MANIFEST.in` | setuptools-style include list |
| `.pre-commit-config.yaml` | local hooks |
| `dist/` | build output |

| Pre-commit hooks | Scope |
| --- | --- |
| `ruff --fix`, `ruff-format` | `src/` |
| `mypy` | excludes `tests/`, `examples/` |
| `bandit` | `src/` |
| file hygiene hooks, `detect-private-key`, 2000 kB file limit | all files |
| `python-check-blanket-noqa`, `python-no-eval`, `python-no-log-warn` | Python files |
| local `poetry lock && git diff --exit-code poetry.lock` | repository |

```mermaid
flowchart LR
    P["pyproject.toml"] --> L["poetry.lock"]
    P --> B["poetry build"]
    B --> D["dist/"]
    D --> R["PyPI or TestPyPI (publish.yml)"]
```

## Invariants and error behaviour

- A release or manual run publishes only after lint, format, types, security checks, tests on 3.12 to 3.14 and the build succeed (see [workflows.md](workflows.md)).
- The version is read from `pyproject.toml`; the manual path tags `v<version>`.
- ruff: line length 99, rules E, F, W, C90, I, UP, B, SIM, complexity 10; `tests/`, `scripts/`, `docs/` are excluded.
- mypy: strict on `src/`, with `misc`, `import-untyped` and `arg-type` disabled.

## Limits and measured figures

| Figure | Value | Source |
| --- | --- | --- |
| Minimum coverage | 50 % | `pyproject.toml`, `publish.yml` |
| Largest file accepted by pre-commit | 2000 kB | `.pre-commit-config.yaml` |

Current coverage and built package size: not measured.

## Tests

No test builds or installs the distribution. `tests/benchmark/test_config_converter.py` covers `src/config_converter/`, which is not part of the package. `publish.yml` runs the whole `tests/` directory before a release.

## Known gaps

- `uv.lock` records version 0.6.5 and `uv lock --check` reports it needs an update (`uv.lock`).
- `poetry.toml` sets `python = "3.11"`, below the required 3.12.
- The `hellm-setup` console script runs the main CLI, while the shell script of the same name takes `--api-key` and friends (`pyproject.toml`, `hellm-setup`).
- `src/config_converter/` is not included in the built package.
- The tracked test stub `aisuite/` in the repository root shadows the real library whenever the root is on `sys.path` (`python -c`, `python -`, `-m` from the root), and every chat then raises `NotImplementedError`. The daily and weekly workflows use `python -P` for this (`aisuite/__init__.py`).
- `MANIFEST.in` is a setuptools file; the build backend is `poetry-core`.
- The classifiers list only Python 3.12.
- `hellm-config` prints `export` lines that read the key from the config file, and `--show` prints the file including the key (`hellm-config`).
- `docs/publishing.md` names Python 3.10 to 3.12 and jobs `test`, `build`, `publish-to-pypi`, `github-release-artifacts`; the workflow uses 3.12 to 3.14 and different job names.
- `poetry check --lock` passes, with deprecation warnings for the `license` table and licence classifiers.
