# Open change set, 25 December 2026

This page describes 13 draft pull requests (#58 to #70) that are open against `main` and not merged, so the commands, settings and workflow behaviour below exist only after the named pull request is merged.

## 1. Weekly benchmark failure and the new publishing flow

The weekly benchmark failed for two reasons, recorded from the run logs in #58. From 18 October to 13 December 2026 the `BLABLADOR_API_KEY` secret was rejected (HTTP 401), nothing was judged and the job stopped with `cp: cannot stat ''`. On 20 December the key worked, but a repository ruleset that requires pull requests rejected the push to `main` (GH013), which is also why the daily model check fails.

With #58, `weekly-benchmark.yml` and `scripts/ci_publish_pr.sh` work like this:

```mermaid
sequenceDiagram
    participant T as Trigger
    participant J as Benchmark job
    participant API as Blablador API
    participant B as automation/generated-updates
    participant PR as Pull request
    participant S as Wiki and GitHub Pages
    participant I as Failure issue

    T->>J: schedule, manual run or workflow_call
    Note over J: Without the key secret, the steps below are skipped
    J->>API: GET /models with the key
    API-->>J: HTTP status
    alt 200
        Note over J: Key accepted
    else 429
        Note over J: Warning, run continues
    else 401 or 403, unreachable (000 or 5xx), any other status
        Note over J: Job fails with a message for that case
    end
    J->>J: Check out with full history
    J->>B: prepare: fetch the branch if it exists
    opt Branch has commits that main lacks
        B-->>J: Merge into the checkout, a conflict fails the job
    end
    J->>API: Model sync and availability check
    J->>J: Select models
    opt At least one model selected
        J->>API: Benchmark and judge requests
        alt No judged result file
            Note over J: Job fails: no judged results
        else Judged results exist
            J->>J: Build dashboard, leaderboard and history
            opt Full run over all models
                J->>J: Build the older report files
            end
        end
    end
    opt Generated files changed
        J->>J: Commit
        J->>B: Push without force
        opt Push rejected because the branch moved
            J->>B: Fetch, rebase with -X theirs, push again
        end
        J->>PR: Look for an open pull request from the branch
        alt One is open
            Note over PR: The push has already updated it
        else None is open
            J->>PR: gh pr create
            opt Actions may not create pull requests
                PR-->>J: Error
                Note over J: Warning with a compare link, job continues
            end
        end
        J->>S: Push wiki pages, deploy the dashboard site
    end
    opt A step in the benchmark job failed
        J->>I: Comment on the open "Weekly Benchmark Failed" issue, or create it
    end
```

Details the diagram leaves out:

- Results reach `main` when you merge the pull request. The wiki and the Pages site are updated during the run, before that merge.
- On a manual run from a branch other than the default branch, `ci_publish_pr.sh` only prints a warning. The wiki and Pages steps in the workflow are not limited by branch, so the "publishes nothing" note in #58 covers the pull request branch only.
- Pull requests opened with the workflow token do not trigger other workflows.

The daily model check writes to the same branch and pull request. It has no separate key verification step; it skips when the secret is empty.

```mermaid
flowchart LR
    D["daily-model-check.yml<br/>02:00 UTC or manual"] --> P["ci_publish_pr.sh prepare"]
    P --> C["hellm models sync<br/>and availability check"]
    C --> U["ci_publish_pr.sh publish<br/>models_status.yaml, provider model files"]
    W["weekly-benchmark.yml<br/>reports, docs, wiki, README, model status"] --> B
    U --> B["branch automation/generated-updates"]
    B --> PR["one open pull request"]
    PR -->|"you merge it"| M["main"]
```

## 2. CI on pull requests

#59 adds `.github/workflows/quality.yml`. It uses no secrets and its six jobs run in parallel.

```mermaid
flowchart LR
    T["pull_request, or push to main"] --> L["lint<br/>ruff check, ruff format --check"]
    T --> Y["typecheck<br/>mypy"]
    T --> TE["tests<br/>pytest with coverage"]
    T --> A["dependency-audit<br/>pip-audit on poetry.lock"]
    T --> DC["dead-code<br/>vulture"]
    T --> CV["config-validation<br/>poetry check --lock, file parsing, actionlint"]
```

- #66 updates the locked packages with published fixes. `dependency-audit` fails until it is merged.
- #68 adds `create-release` to the `needs` of the artifact upload job in `publish.yml`, so a manual release run can attach the built files.

## 3. Client features

![How a model call passes through the new pieces](../assets/change-set-2026-12-25-client.svg)

The same content as Mermaid:

```mermaid
flowchart TD
    subgraph chatcallers["Call chat()"]
        C1["hellm chat, also with --fallback"]
        C2["hellm chat-interactive (#65)"]
        C3["hellm prompts run (#63)"]
        C4["Python chat(), chat_with_fallback()"]
    end
    BN["hellm bench<br/>--prompt-ref (#63), --local (#69)"]
    ST["chat_structured() (#61)<br/>also hellm chat<br/>--json-schema<br/>sets response_format, validates"]
    REG["Prompt registry (#63)<br/>YAML and Jinja2"]

    REG -->|"rendered messages"| C3
    REG -->|"rendered prompts"| BN

    subgraph usage["Usage record per request (#70)"]
        CHAT["chat()<br/>response cache lookup (#60)"]
        RAW["chat_raw()<br/>never cached"]
    end

    chatcallers --> CHAT
    BN --> RAW
    ST --> RAW

    CHAT <--> DB[("SQLite cache (#60)")]
    usage -->|"HELLM_USAGE_LOG"| LOG["JSONL file (#70)<br/>hellm usage summary"]
    CHAT -->|"cache miss or cache off"| AI["aisuite client"]
    RAW --> AI
    AI --> BL["Blablador"]
    AI --> OL["Ollama server"]
    AI --> OT["OpenAI, Anthropic, Google"]
    OM["hellm ollama pull, rm, show (#69)"] --> OL
```

- The cache (#60) is off unless `HELLM_CACHE` is set or a call passes `cache=True`. With it on, interactive chat (#65) and `prompts run` (#63) use it too, because they call `chat()`.
- Calls that bypass the cache: everything through `chat_raw()` (benchmark, judge, `chat_structured`), availability checks and monitoring, the anonymizer's model call, and `hellm chat --no-cache`.
- With #60 and #70 both merged, a cache hit is logged as a `chat` call without token counts (see section 6).
- Usage records hold no message or response text. Nothing is written unless `HELLM_USAGE_LOG` is set.

## 4. Issue to pull request

The "Tested" column condenses what each pull request reports about itself. It was not re-run for this page.

| Issue | PR | What changed | How it was tested, and what was not |
| --- | --- | --- | --- |
| #47-#53, #55 (refs) | #58 | Scheduled workflows publish through one pull request; API key check; clear error without judged results; one failure issue is reused | Script tests against a temporary bare repository with a stub `gh`; `actionlint`; key check against a local stub server; 1607 passed. Not run on GitHub Actions |
| #22 (fixes) | #59 | `quality.yml` with six jobs | Locally: ruff, mypy, vulture, `actionlint` clean, 1605 passed. First GitHub run is the one on the pull request |
| #22 (refs) | #66 | Locked packages with advisories updated; six advisories without a fix stay ignored | `pip-audit` from 152 findings to none apart from the ignored ones; lock checks pass; 1599 passed |
| #22 (refs) | #68 | Upload job in `publish.yml` sees the `create-release` outputs | `actionlint` errors gone. Not run on GitHub |
| #11 (fixes) | #60 | Opt-in SQLite cache for `chat()`, `hellm cache stats` and `clear` | 22 tests without network; full suite passes. Semantic caching is not included |
| #6 (refs) | #61 | `chat_structured()`, `hellm chat --json-schema` | Mocked providers; 1633 passed. Not tested against Blablador, OpenAI or a local model |
| #3 (refs) | #62 | PubMedQA and SciQ generate-based lm-eval tasks | Mocked unit tests (1620 passed); run with lm-eval's dummy model and a fake server. No run against a real model |
| #2 (fixes) | #63 | Versioned prompt registry, `hellm prompts`, `bench --prompt-ref` | 40 tests with `chat` and runner mocked; 1639 passed. No real model call |
| #10 (refs) | #64 | mkdocstrings API reference, two tutorials | `mkdocs build` succeeds, HTML of some pages checked; tests pass. `--strict` stops on a warning that `main` also has |
| #10 (refs) | #67 | Docs and README corrected to the real CLI | Every command checked against `--help`; `mkdocs build`; 1600 passed. Sample output in `monitoring.md` not compared with a real run |
| #9 (fixes) | #65 | `hellm chat-interactive` with stored sessions | 36 tests with scripted input; 1635 passed. Not tried in a real terminal or against a live model |
| #5 (refs) | #69 | `hellm ollama pull`, `rm`, `show`; `bench --local` | Faked HTTP layer and fake server; 1626 passed. Not run against a real Ollama server |
| #8 (refs) | #70 | Per-call usage records, `hellm usage summary` | Faked provider; 1620 passed. No tracing backend |

## 5. Settings and secrets for you

Repository:

| Setting | What to do | Needed for |
| --- | --- | --- |
| Secret `BLABLADOR_API_KEY` | Must be a key the API accepts | #58 |
| Secret `BLABLADOR_API_BASE` | Optional; defaults to the public endpoint | #58 |
| Settings, Actions, General, Workflow permissions: "Allow GitHub Actions to create and approve pull requests" | Enable. Without it the branch is pushed and the run only prints a compare link | #58 |
| Settings, Pages, Source: "GitHub Actions" | Keep (already documented) | dashboard deploy |
| Ruleset on the default branch | Leave as it is | #58 |
| Pull request from `automation/generated-updates` | Merge it when you want the results on `main`, then delete the branch | #58 |

New environment variables:

| Variable | Default | PR |
| --- | --- | --- |
| `HELLM_CACHE` | off (`1`, `true`, `yes` or `on` enables) | #60 |
| `HELLM_CACHE_TTL` | `86400` seconds, `0` for no expiry | #60 |
| `HELLM_CACHE_MAX_ENTRIES` | `10000` | #60 |
| `HELLM_CACHE_DIR` | `~/.cache/hellmholtz`, or under `XDG_CACHE_HOME` | #60 |
| `HELLM_PROMPTS_DIR` | `./prompts` | #63 |
| `HELLM_CHAT_DIR` | `~/.local/share/hellmholtz/chats`, or under `XDG_DATA_HOME` | #65 |
| `HELLM_USAGE_LOG` | unset, nothing is recorded | #70 |

## 6. Suggested merge order and known overlaps

Merge in this order: #58, #59, #66, #68, #67, #60, #61, #62, #63, #64, #65, #69, #70.

A local trial merge of all 13 branches in this order, on 25 December, gave these conflicts. The first four merged cleanly.

| PR | Conflicting files, besides `CHANGELOG.md` |
| --- | --- |
| #67, #60, #62, #64 | none |
| #61 | `cli/chat.py` |
| #63 | `cli/__init__.py` |
| #65 | `cli/__init__.py`, `docs/usage.md` |
| #69 | `cli/benchmark.py` |
| #70 | `cli/__init__.py`, `client.py`, `core/config.py`, `docs/configuration.md`, `tests/conftest.py` |

Paths under `cli/`, `core/` and `client.py` are in `src/hellmholtz/`. Each conflict is two additions at the same place, so keep both sides:

- In `client.py`, `_cache_lookup` stays first and `@recorded("chat")` goes directly above `def chat(`.
- In `tests/conftest.py`, give each of the two fixtures its own `@pytest.fixture(autouse=True)`. Deleting only the conflict markers loses one decorator.

The combined tree passed `ruff check`, `ruff format --check`, `mypy`, `pytest` (1826 passed, 2 skipped, 1 xfailed), `vulture`, `actionlint` and `pip-audit` (with ignored advisories). This was run locally, not on GitHub.

The pull request that adds this page also edits `mkdocs.yml`, as #64 does; keep both changes there. The new Mermaid fence uses a `!!python/name` tag, so this pull request excludes `mkdocs.yml` from the `check-yaml` pre-commit hook; other YAML files are checked as before. The YAML check in #59 reads syntax only and accepts the tag. #62 adds its own `exclude` to the same hook; when both are in, use one pattern: `^(mkdocs\.yml$|src/hellmholtz/integrations/lm_eval_tasks/)`.

Follow-ups after merging:

- #60 and #70: a cache hit is logged as a successful `chat` call without token counts, so `hellm usage summary` counts too many calls and too low a mean latency while the cache is on. Fix it in whichever of the two merges second.
- #59 and #68: delete `.github/actionlint.yaml`, which only holds the ignore that #68 makes unnecessary.
- #64: add the new modules (`core.cache`, `core.structured`, `core.prompt_registry`, `core.usage`, interactive chat) to the API reference.

## 7. Still open

- The three follow-ups at the end of section 6.
- `hellm prompts run` and `hellm chat-interactive` follow `HELLM_CACHE` and have no `--no-cache` option.
- #3: no run against a real model, and no physics dataset. The `eval` extra should probably require `lm-eval[api]` (noted in #62).
- #4: the fallback chain already exists in `client.py`; cost and performance preferences need a decision.
- #5: vLLM and tuned defaults for local inference.
- #6: a test against a live provider.
- #8: choice of tracing backend, its exporter, and cost figures.
- #9: the interactive chat has not been tried in a real terminal. Merging #65 closes the issue.
- #10: the RAG tutorial waits for #1.
- #11: merging #60 closes the issue; reopen or split it if semantic caching is still wanted.
- #40 and #26: waiting for your answers; no pull request in this set.
- #1 and #7: older draft pull requests #21 and #16 exist.
- `run_benchmarks(repeat=...)` is accepted and ignored (noted in #59).
- Older drafts that overlap: #18 (CI, with #59). #45 (aiohttp update) is superseded by #66.
