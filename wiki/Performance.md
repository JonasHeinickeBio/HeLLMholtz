# Model performance

_Updated 2026-12-14 · 28 models · 58 prompts · judges: alias-deepseek-v41-flash-booster, alias-huge_

- **Best overall:** `deepseek-v4.1-flash-at-hzdr` with **98.3** points
- **Fastest of the top group (within 5 points of #1):** `alias-mimo-v2.6-flash` - 0.22 s to first token, 509 tok/s
- **Best quality/speed balance (70 % quality, 30 % speed):** `alias-mimo-v2.6-flash` - 97.5 points, speed 100

Scores are 0-100 per prompt (exact answers, executed unit tests and format rules). 27 of 58 prompts are scored by their deterministic checks alone; the others blend the checks (60 %) with a blind LLM-judge panel (40 %). Failed, truncated and empty runs count as 0. Speed comes from a separate streamed probe per model (time to first token and decode throughput) and never changes the quality score; a model without a successful probe falls back to the throughput of its quality runs, so its speed rests on end-to-end latency. Details: [Benchmarking](https://jonasheinickebio.github.io/HeLLMholtz/benchmarking/). The interactive version with filters, charts and per-prompt drill-down is the [live dashboard](https://jonasheinickebio.github.io/HeLLMholtz/benchmark/).

## Which model for which job

| Use case | Model | Score | TTFT / throughput |
|:--|:--|:--|--:|
| Highest quality | `deepseek-v4.1-flash-at-hzdr` | 98.3 | 1.03 s / 296 tok/s |
| Best fast model (≥ 150 tok/s) | `deepseek-v4.1-flash-at-hzdr` | 98.3 | 1.03 s / 296 tok/s |
| Best mid-speed model (60-150 tok/s) | `alias-mimo-v2.6-pro` | 97.9 | 0.79 s / 60 tok/s |
| Coding | `deepseek-v4.1-flash-at-hzdr` | 98.3, coding 100 | 1.03 s / 296 tok/s |
| Math | `deepseek-v4.1-flash-at-hzdr` | 98.3, math 100 | 1.03 s / 296 tok/s |
| Reasoning | `Qwen3.8-27B-FP8` | 96.7, reasoning 100 | 0.24 s / 37 tok/s |
| Medical | `deepseek-v4.1-flash-at-hzdr` | 98.3, medical 100 | 1.03 s / 296 tok/s |
| Multilingual | `alias-bienenelfe-1.1` | 98.0, multilingual 100 | 0.40 s / 44 tok/s |
| Long context | `deepseek-v4.1-flash-at-hzdr` | 98.3, long context 100 | 1.03 s / 296 tok/s |

## Leaderboard

| # | Model | Family | Score | Speed | TTFT s | Tok/s | Reliab. | Prompts |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|
| 🥇 | `deepseek-v4.1-flash-at-hzdr` | DeepSeek | **98.3** | 82 | 1.03 | 296 | 100% | 54 |
| 🥈 | `alias-bienenelfe-1.1` | Other | **98.0** | 71 | 0.40 | 44 | 100% | 58 |
| 🥉 | `alias-mimo-v2.6-pro` | MiMo | **97.9** | 66 | 0.79 | 60 | 100% | 52 |
| 4 | `alias-arete` | Other | **97.6** | 75 | 0.34 | 50 | 98% | 58 |
| 5 | `alias-qwen3.8-flash-next` | Qwen | **97.5** | 93 | 0.15 | 130 | 98% | 52 |
| 6 | `alias-mimo-v2.6-flash` | MiMo | **97.5** | 100 | 0.22 | 509 | 98% | 54 |
| 7 | `alias-code` | Other | **97.4** | 100 | 0.19 | 409 | 98% | 54 |
| 8 | `alias-qwen38-quick` | Qwen | **97.1** | 100 | 0.22 | 313 | 98% | 54 |
| 9 | `alias-huge` | Other | **97.0** | 65 | 0.95 | 64 | 100% | 54 |
| 10 | `alias-qwen38-27b` | Qwen | **96.9** | 60 | 0.35 | 20 | 98% | 52 |
| 11 | `alias-deepseek-v41-flash-booster` | DeepSeek | **96.9** | 62 | 0.63 | 39 | 100% | 54 |
| 12 | `alias-hyperqwen` | Qwen | **96.8** | 77 | 0.25 | 50 | 96% | 54 |
| 13 | `Qwen3.8-27B-FP8` | Qwen | **96.7** | 72 | 0.24 | 37 | 96% | 52 |
| 14 | `alias-ergo` | Other | **96.7** | 60 | 0.46 | 27 | 100% | 58 |
| 15 | `alias-large` | Other | **96.2** | 84 | 0.17 | 77 | 96% | 54 |

_Top 15 of 28; the full ranking is in the dashboard._

## Best per category

| Category | 1st | 2nd | 3rd |
|:--|:--|:--|:--|
| Coding | `deepseek-v4.1-flash-at-hzdr` (100) | `alias-deepseek-v41-flash-booster` (100) | `alias-fast` (100) |
| Creative | `alias-qwen3.8-flash-next` (100) | `alias-code` (100) | `alias-huge` (100) |
| Extraction | `deepseek-v4.1-flash-at-hzdr` (100) | `alias-bienenelfe-1.1` (100) | `alias-mimo-v2.6-pro` (100) |
| Instruction | `deepseek-v4.1-flash-at-hzdr` (96) | `alias-bienenelfe-1.1` (96) | `alias-mimo-v2.6-pro` (96) |
| Knowledge | `alias-medgemma` (100) | `deepseek-v4.1-flash-at-hzdr` (96) | `alias-bienenelfe-1.1` (96) |
| Long context | `deepseek-v4.1-flash-at-hzdr` (100) | `alias-mimo-v2.6-pro` (100) | `alias-arete` (100) |
| Math | `deepseek-v4.1-flash-at-hzdr` (100) | `alias-bienenelfe-1.1` (100) | `alias-mimo-v2.6-pro` (100) |
| Medical | `deepseek-v4.1-flash-at-hzdr` (100) | `alias-glm-5.3-flash` (100) | `alias-code` (99) |
| Multilingual | `alias-bienenelfe-1.1` (100) | `alias-mimo-v2.6-pro` (100) | `alias-qwen3.8-flash-next` (100) |
| Reasoning | `Qwen3.8-27B-FP8` (100) | `alias-qwen4-35b` (100) | `alias-hyperqwen` (100) |
| Safety | `deepseek-v4.1-flash-at-hzdr` (100) | `alias-bienenelfe-1.1` (100) | `alias-arete` (100) |

## Speed ranking

Speed score = mean of throughput (10 tok/s = 0, 200 tok/s = 100) and time to first token (10 s = 0, 0.3 s = 100), both log-scaled.

| # | Model | Speed | TTFT s | Tok/s | Latency s | Score |
|:--|:--|--:|--:|--:|--:|--:|
| 1 | `alias-mimo-v2.6-flash` | 100 | 0.22 | 509 | 5.6 | 97.5 |
| 2 | `alias-code` | 100 | 0.19 | 409 | 7.7 | 97.4 |
| 3 | `alias-qwen38-quick` | 100 | 0.22 | 313 | 6.9 | 97.1 |
| 4 | `alias-fast` | 95 | 0.21 | 146 | 1.6 | 96.2 |
| 5 | `alias-medgemma` | 94 | 0.16 | 140 | 5.8 | 91.1 |
| 6 | `alias-qwen3.8-flash-next` | 93 | 0.15 | 130 | 3.3 | 97.5 |
| 7 | `alias-glm-5.3-flash` | 89 | 0.28 | 104 | 11.4 | 94.5 |
| 8 | `alias-large` | 84 | 0.17 | 77 | 4.7 | 96.2 |
| 9 | `deepseek-v4.1-flash-at-hzdr` | 82 | 1.03 | 296 | 1.4 | 98.3 |
| 10 | `alias-muse-spark` | 80 | 0.39 | 74 | 38.2 | 62.2 |
| 11 | `alias-hyperqwen` | 77 | 0.25 | 50 | 9.8 | 96.8 |
| 12 | `alias-hyperqwen-27b` | 77 | 0.25 | 50 | 9.7 | 96.1 |

## Thinking behaviour

Share of output tokens spent on reasoning and how often a model ran into the token limit before finishing.

| Model | Thinking share of output | Hit token limit | Reasoning score |
|:--|--:|--:|--:|
| `alias-muse-spark` | 87% | 0% | 85 |
| `alias-arete` | 85% | 0% | 97 |
| `alias-ergo` | 84% | 0% | 97 |
| `alias-hyperqwen` | 83% | 0% | 100 |
| `alias-aleph-kolibri-1` | 83% | 4% | 90 |
| `alias-qwen38-quick` | 83% | 0% | 95 |
| `alias-mistral-large` | 82% | 0% | 99 |
| `alias-large` | 82% | 4% | 97 |
| `alias-bienenelfe-1.1` | 82% | 0% | 94 |
| `alias-glm-5.3-flash` | 80% | 0% | 94 |
| `alias-kimi-k3-1m` | 77% | 0% | 99 |
| `deepseek-v4.1-flash-at-hzdr` | 76% | 0% | 91 |

## What changed

- `alias-muse-spark` - +21.5, score 62.2 (#27)
- `alias-kimi-k3-1m` - +7.6, score 63.7 (#26)
- `alias-medgemma` - +7.0, score 91.1 (#21)
- `alias-eve` - +2.7, score 90.8 (#22)
- `alias-apertus` - +2.6, score 83.9 (#24)
- `alias-aleph-kolibri-1` - +2.0, score 93.9 (#20)
- `alias-fast` - +1.7, score 96.2 (#16)
- `alias-hyperqwen` - -1.0, score 96.8 (#12)
- `alias-mimo-v2.6-flash` - -0.8, score 97.5 (#6)
- `alias-huge` - +0.8, score 97.0 (#9)
