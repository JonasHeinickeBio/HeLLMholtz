# HeLLMholtz

Unified LLM access, benchmarking and reporting for the Helmholtz Blablador API.

## Current state

_Updated 2027-01-01 · 30 models · 73 prompts · judges: alias-deepseek-v41-flash-booster, alias-huge_

- **Best overall:** `alias-kimi-k3-1m` with **98.8** points
- **Fastest of the top group (within 5 points of #1):** `alias-code` - 0.50 s to first token, 342 tok/s
- **Best quality/speed balance (70 % quality, 30 % speed):** `alias-code` - 96.1 points, speed 93

### Top 5

| # | Model | Score | Speed |
|:--|:--|--:|--:|
| 🥇 | `alias-kimi-k3-1m` | **98.8** | 66 |
| 🥈 | `alias-deepseek-v41-flash-booster` | **98.1** | 61 |
| 🥉 | `deepseek-v4.1-flash-at-hzdr` | **98.0** | 83 |
| 4 | `alias-kimi-k31-pro` | **97.8** | 66 |
| 5 | `alias-mistral5-flash` | **97.3** | 67 |

## Pages

- [[Performance]] - leaderboard, best model per job, speed ranking
- [[Models]] - every known model with context size, availability and score
- [Live dashboard](https://jonasheinickebio.github.io/HeLLMholtz/benchmark/) - interactive charts and drill-down
- [Documentation](https://jonasheinickebio.github.io/HeLLMholtz/) - installation, usage, configuration
- [Source](https://github.com/JonasHeinickeBio/HeLLMholtz)

_This wiki is generated from the benchmark data by `scripts/build_docs.py`; changes made here are overwritten._
