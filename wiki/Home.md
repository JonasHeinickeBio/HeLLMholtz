# HeLLMholtz

Unified LLM access, benchmarking and reporting for the Helmholtz Blablador API.

## Current state

_Updated 2026-12-14 · 28 models · 58 prompts · judges: alias-deepseek-v41-flash-booster, alias-huge_

- **Best overall:** `deepseek-v4.1-flash-at-hzdr` with **98.3** points
- **Fastest of the top group (within 5 points of #1):** `alias-mimo-v2.6-flash` - 0.22 s to first token, 509 tok/s
- **Best quality/speed balance (70 % quality, 30 % speed):** `alias-mimo-v2.6-flash` - 97.5 points, speed 100

### Top 5

| # | Model | Score | Speed |
|:--|:--|--:|--:|
| 🥇 | `deepseek-v4.1-flash-at-hzdr` | **98.3** | 82 |
| 🥈 | `alias-bienenelfe-1.1` | **98.0** | 71 |
| 🥉 | `alias-mimo-v2.6-pro` | **97.9** | 66 |
| 4 | `alias-arete` | **97.6** | 75 |
| 5 | `alias-qwen3.8-flash-next` | **97.5** | 93 |

## Pages

- [[Performance]] - leaderboard, best model per job, speed ranking
- [[Models]] - every known model with context size, availability and score
- [Live dashboard](https://jonasheinickebio.github.io/HeLLMholtz/benchmark/) - interactive charts and drill-down
- [Documentation](https://jonasheinickebio.github.io/HeLLMholtz/) - installation, usage, configuration
- [Source](https://github.com/JonasHeinickeBio/HeLLMholtz)

_This wiki is generated from the benchmark data by `scripts/build_docs.py`; changes made here are overwritten._
