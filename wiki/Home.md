# HeLLMholtz

Unified LLM access, benchmarking and reporting for the Helmholtz Blablador API.

## Current state

_Updated 2026-12-14 · 28 models · 73 prompts · judges: alias-deepseek-v41-flash-booster, alias-huge_

- **Best overall:** `alias-mimo-v2.6-flash` with **97.9** points
- **Fastest of the top group (within 5 points of #1):** `alias-mimo-v2.6-flash` - 0.26 s to first token, 660 tok/s
- **Best quality/speed balance (70 % quality, 30 % speed):** `alias-mimo-v2.6-flash` - 97.9 points, speed 100

### Top 5

| # | Model | Score | Speed |
|:--|:--|--:|--:|
| 🥇 | `alias-mimo-v2.6-flash` | **97.9** | 100 |
| 🥈 | `alias-huge` | **97.7** | 63 |
| 🥉 | `alias-qwen4-35b` | **97.3** | 69 |
| 4 | `alias-ergo` | **97.2** | 91 |
| 5 | `alias-mimo-v2.6-pro` | **97.0** | 66 |

## Pages

- [[Performance]] - leaderboard, best model per job, speed ranking
- [[Models]] - every known model with context size, availability and score
- [Live dashboard](https://jonasheinickebio.github.io/HeLLMholtz/benchmark/) - interactive charts and drill-down
- [Documentation](https://jonasheinickebio.github.io/HeLLMholtz/) - installation, usage, configuration
- [Source](https://github.com/JonasHeinickeBio/HeLLMholtz)

_This wiki is generated from the benchmark data by `scripts/build_docs.py`; changes made here are overwritten._
