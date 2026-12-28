# HeLLMholtz

Unified LLM access, benchmarking and reporting for the Helmholtz Blablador API.

## Current state

_Updated 2026-12-27 · 29 models · 73 prompts · judges: alias-deepseek-v41-flash-booster, alias-huge_

- **Best overall:** `alias-kimi-k31-pro` with **99.3** points
- **Fastest of the top group (within 5 points of #1):** `alias-glimmer` - 0.40 s to first token, 388 tok/s
- **Best quality/speed balance (70 % quality, 30 % speed):** `alias-glimmer` - 98.0 points, speed 96

### Top 5

| # | Model | Score | Speed |
|:--|:--|--:|--:|
| 🥇 | `alias-kimi-k31-pro` | **99.3** | 62 |
| 🥈 | `alias-mistral5-nano` | **99.0** | 73 |
| 🥉 | `alias-ergo` | **98.1** | 51 |
| 4 | `alias-glimmer` | **98.0** | 96 |
| 5 | `alias-mimo-v2.6-flash` | **97.9** | 73 |

## Pages

- [[Performance]] - leaderboard, best model per job, speed ranking
- [[Models]] - every known model with context size, availability and score
- [Live dashboard](https://jonasheinickebio.github.io/HeLLMholtz/benchmark/) - interactive charts and drill-down
- [Documentation](https://jonasheinickebio.github.io/HeLLMholtz/) - installation, usage, configuration
- [Source](https://github.com/JonasHeinickeBio/HeLLMholtz)

_This wiki is generated from the benchmark data by `scripts/build_docs.py`; changes made here are overwritten._
