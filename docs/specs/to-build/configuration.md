# Configuration lookup and the setup command

Status: to build. Nothing here exists on main.

Tasks: T20, T21.

## Purpose

The project `.env` is searched from the directory of the installed package, so an installed `hellm` does not read the `.env` of the directory it is started in. The setup command prints the API key and stores it in a file with default permissions.

## Public interface

### T20 .env lookup and precedence

Issue: #82

```python
# core/config.py
def find_project_env(start: Path | None = None) -> Path | None: ...
def loaded_env_files() -> list[Path]: ...
```

`find_project_env` looks for `.env` in `start` (default: the working directory) and its parents. It stops at the first directory that has `.git` or `pyproject.toml`, and never goes above the home directory.

| Setting | Default | Meaning |
| --- | --- | --- |
| `HELLM_ENV_FILE` | empty | Path of the project file. Replaces the search. An empty value in the shell leaves the search on |
| `HELLM_ALLOW_PROJECT_ENDPOINT` | `0` | Allows an address from the project file together with a key from another source. Read only from the shell or the user file |

`hellm doctor` gets one line per file that was read. It prints paths, never values.

### T21 Setup command

Issue: #83

No new options. `hellm setup setup --show` prints keys masked with the helper `_mask` that `diagnostics.py` already has.

## Inputs and outputs

Proposed order, highest first (D12 decides between this and the present order):

1. variables from the shell
2. project `.env`
3. user file `~/.config/hellmholtz/.env`
4. defaults in the code

An empty value counts as not set at every level.

## Invariants and error behaviour

- Importing `hellmholtz` never fails because of an unreadable `.env`. It logs a warning with the path.
- If `BLABLADOR_API_BASE` comes from the project file and `BLABLADOR_API_KEY` from the shell or the user file, the address is ignored and a warning explains why, unless `HELLM_ALLOW_PROJECT_ENDPOINT=1`. Otherwise a cloned repository could send the user's key to its own server. The same rule holds for `SYSTEMONE_ENDPOINT` with `SYSTEMONE_API_KEY`, and for `OPENAI_BASE_URL` and `OPENAI_API_BASE` with `OPENAI_API_KEY`.
- The user file is written with mode 0600 and its directory with 0700. An existing file is corrected on the next write.
- `write_config()` keeps lines it does not know. Today it writes only three keys and drops all others.
- Masked output shows at most the last 4 characters, and nothing of keys shorter than 12.
- No log line contains a value from a `.env` file.

## Limits

Target: the search reads directory entries only and adds less than 5 ms to the start.

## Tests to write

- `tests/core/test_config.py`: each level of the order; empty values; stop at `.git`; stop at home; `HELLM_ENV_FILE`; the address rule in both directions. Each test runs in a temporary directory with a changed home.
- `tests/cli/`: `test_show_masks_key`, `test_config_file_mode`, `test_existing_file_mode_is_corrected`, `test_unknown_lines_are_kept`. The mode tests are skipped on Windows.

## Acceptance criteria

1. In a temporary project with `.env` containing `HELLM_OLLAMA_MODEL=x`, `get_settings().ollama_model` is `x`, with the package installed outside that project.
2. The order in `docs/configuration.md` is the order that the tests check.
3. `hellm setup setup --show` with the key `test-key-1234567890` prints no more than `7890` of it.
4. `stat -c %a ~/.config/hellmholtz/.env` prints `600` after `hellm setup setup --api-key ...`.
5. The changelog names the changed order.
6. A project file with only `BLABLADOR_API_BASE=http://127.0.0.1:9`, and the key in the shell, leaves the default address in place and logs a warning.

## Non-goals

- Storing keys in the keyring of the operating system.
- Profiles for several accounts.
- Renaming `hellm setup setup`.

## Open questions

- D12: shell or project file first, and whether the address rule is wanted. If the present order stays, only the search and the address rule are built.
