# Model performance

_Updated 2026-12-14 · 28 models · 73 prompts · judges: alias-deepseek-v41-flash-booster, alias-huge_

- **Best overall:** `alias-mimo-v2.6-flash` with **97.9** points
- **Fastest of the top group (within 5 points of #1):** `alias-mimo-v2.6-flash` - 0.26 s to first token, 660 tok/s
- **Best quality/speed balance (70 % quality, 30 % speed):** `alias-mimo-v2.6-flash` - 97.9 points, speed 100

Scores are 0-100 per prompt (exact answers, executed unit tests and format rules). 37 of 73 prompts are scored by their deterministic checks alone; the others blend the checks (60 %) with a blind LLM-judge panel (40 %). Failed, truncated and empty runs count as 0. Speed comes from a separate streamed probe per model (time to first token and decode throughput) and never changes the quality score; a model without a successful probe falls back to the throughput of its quality runs, so its speed rests on end-to-end latency. Details: [Benchmarking](https://jonasheinickebio.github.io/HeLLMholtz/benchmarking/). The interactive version with filters, charts and per-prompt drill-down is the [live dashboard](https://jonasheinickebio.github.io/HeLLMholtz/benchmark/).

## Which model for which job

| Use case | Model | Score | TTFT / throughput |
|:--|:--|:--|--:|
| Highest quality | `alias-mimo-v2.6-flash` | 97.9 | 0.26 s / 660 tok/s |
| Best fast model (≥ 150 tok/s) | `alias-mimo-v2.6-flash` | 97.9 | 0.26 s / 660 tok/s |
| Best mid-speed model (60-150 tok/s) | `alias-ergo` | 97.2 | 0.27 s / 116 tok/s |
| Coding | `alias-fast` | 93.5, coding 100 | 0.16 s / 155 tok/s |
| Math | `alias-mimo-v2.6-flash` | 97.9, math 100 | 0.26 s / 660 tok/s |
| Reasoning | `Qwen3.8-27B-FP8` | 91.0, reasoning 100 | 0.24 s / 37 tok/s |
| Medical | `deepseek-v4.1-flash-at-hzdr` | 93.9, medical 100 | 8.09 s / 345 tok/s |
| Multilingual | `alias-mimo-v2.6-flash` | 97.9, multilingual 100 | 0.26 s / 660 tok/s |
| Long context | `alias-mimo-v2.6-flash` | 97.9, long context 100 | 0.26 s / 660 tok/s |

## Leaderboard

| # | Model | Family | Score | Speed | TTFT s | Tok/s | Reliab. | Prompts |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|
| 🥇 | `alias-mimo-v2.6-flash` | MiMo | **97.9** | 100 | 0.26 | 660 | 100% | 70 |
| 🥈 | `alias-huge` | Other | **97.7** | 63 | 0.83 | 51 | 100% | 69 |
| 🥉 | `alias-qwen4-35b` | Qwen | **97.3** | 69 | 0.35 | 36 | 99% | 72 |
| 4 | `alias-ergo` | Other | **97.2** | 91 | 0.27 | 116 | 100% | 73 |
| 5 | `alias-mimo-v2.6-pro` | MiMo | **97.0** | 66 | 0.79 | 60 | 100% | 52 |
| 6 | `alias-code` | Other | **96.8** | 100 | 0.20 | 289 | 100% | 70 |
| 7 | `alias-bienenelfe-1.1` | Other | **95.3** | 85 | 0.25 | 83 | 100% | 73 |
| 8 | `alias-arete` | Other | **94.7** | 77 | 0.27 | 50 | 99% | 73 |
| 9 | `alias-aleph-kolibri-1` | Other | **94.6** | 54 | 2.63 | 82 | 99% | 70 |
| 10 | `alias-qwen3.8-flash-next` | Qwen | **94.1** | 93 | 0.15 | 130 | 98% | 52 |
| 11 | `deepseek-v4.1-flash-at-hzdr` | DeepSeek | **93.9** | 53 | 8.09 | 345 | 99% | 70 |
| 12 | `alias-hyperqwen` | Qwen | **93.9** | 77 | 0.24 | 50 | 99% | 70 |
| 13 | `alias-fast` | Other | **93.5** | 96 | 0.16 | 155 | 100% | 70 |
| 14 | `alias-qwen38-quick` | Qwen | **93.1** | 95 | 0.25 | 150 | 99% | 70 |
| 15 | `alias-glm-5.3-flash` | GLM | **92.8** | 36 | 54.37 | 88 | 99% | 70 |

_Top 15 of 28; the full ranking is in the dashboard._

## Best per category

| Category | 1st | 2nd | 3rd |
|:--|:--|:--|:--|
| Coding | `alias-fast` (100) | `alias-ergo` (100) | `alias-medgemma` (100) |
| Creative | `alias-huge` (100) | `alias-code` (100) | `alias-qwen3.8-flash-next` (100) |
| Extraction | `alias-mimo-v2.6-flash` (100) | `alias-huge` (100) | `alias-ergo` (100) |
| Instruction | `alias-huge` (99) | `alias-qwen4-35b` (99) | `alias-ergo` (99) |
| Knowledge | `alias-medgemma` (100) | `alias-huge` (96) | `alias-ergo` (96) |
| Long context | `alias-mimo-v2.6-flash` (100) | `alias-mimo-v2.6-pro` (100) | `alias-code` (100) |
| Math | `alias-mimo-v2.6-flash` (100) | `alias-huge` (100) | `alias-ergo` (100) |
| Medical | `deepseek-v4.1-flash-at-hzdr` (100) | `alias-glm-5.3-flash` (99) | `alias-eve` (98) |
| Multilingual | `alias-mimo-v2.6-flash` (100) | `alias-qwen4-35b` (100) | `alias-ergo` (100) |
| Reasoning | `Qwen3.8-27B-FP8` (100) | `alias-kimi-k3-1m` (100) | `alias-qwen4-35b` (100) |
| Safety | `alias-mimo-v2.6-flash` (100) | `alias-ergo` (100) | `alias-bienenelfe-1.1` (100) |

## Speed ranking

Speed score = mean of throughput (10 tok/s = 0, 200 tok/s = 100) and time to first token (10 s = 0, 0.3 s = 100), both log-scaled.

| # | Model | Speed | TTFT s | Tok/s | Latency s | Score |
|:--|:--|--:|--:|--:|--:|--:|
| 1 | `alias-mimo-v2.6-flash` | 100 | 0.26 | 660 | 5.2 | 97.9 |
| 2 | `alias-code` | 100 | 0.20 | 289 | 6.2 | 96.8 |
| 3 | `alias-fast` | 96 | 0.16 | 155 | 1.9 | 93.5 |
| 4 | `alias-qwen38-quick` | 95 | 0.25 | 150 | 4.4 | 93.1 |
| 5 | `alias-medgemma` | 94 | 0.16 | 139 | 5.3 | 91.9 |
| 6 | `alias-qwen3.8-flash-next` | 93 | 0.15 | 130 | 3.3 | 94.1 |
| 7 | `alias-ergo` | 91 | 0.27 | 116 | 8.2 | 97.2 |
| 8 | `alias-bienenelfe-1.1` | 85 | 0.25 | 83 | 6.4 | 95.3 |
| 9 | `alias-muse-spark` | 79 | 0.40 | 74 | 25.0 | 71.9 |
| 10 | `alias-apertus` | 78 | 0.25 | 52 | 4.2 | 77.5 |
| 11 | `alias-arete` | 77 | 0.27 | 50 | 12.7 | 94.7 |
| 12 | `alias-hyperqwen` | 77 | 0.24 | 50 | 10.3 | 93.9 |

## Thinking behaviour

Share of output tokens spent on reasoning and how often a model ran into the token limit before finishing.

| Model | Thinking share of output | Hit token limit | Reasoning score |
|:--|--:|--:|--:|
| `alias-muse-spark` | 88% | 0% | 99 |
| `alias-arete` | 84% | 0% | 93 |
| `alias-ergo` | 83% | 0% | 96 |
| `alias-hyperqwen` | 82% | 0% | 88 |
| `alias-mistral-large` | 81% | 0% | 65 |
| `alias-bienenelfe-1.1` | 81% | 0% | 89 |
| `alias-aleph-kolibri-1` | 80% | 1% | 88 |
| `alias-qwen38-quick` | 80% | 1% | 81 |
| `alias-large` | 78% | 3% | 89 |
| `alias-glm-5.3-flash` | 77% | 0% | 97 |
| `deepseek-v4.1-flash-at-hzdr` | 76% | 1% | 77 |
| `alias-deepseek-v41-flash-booster` | 73% | 0% | 83 |

## What changed

- `alias-muse-spark` - +31.2, score 71.9 (#25)
- `alias-kimi-k3-1m` - +15.8, score 71.9 (#24)
- `alias-mistral-large` - -15.5, score 68.9 (#27)
- `alias-apertus-70b` - -11.5, score 71.1 (#26)
- `alias-medgemma` - +7.8, score 91.9 (#17)
- `alias-hyperqwen-27b` - -6.4, score 89.7 (#21)
- `Qwen3.8-27B-FP8` - -5.8, score 91.0 (#20)
- `alias-large` - -5.6, score 91.4 (#19)
- `alias-deepseek-v41-flash-booster` - -5.2, score 91.8 (#18)
- `deepseek-v4.1-flash-at-hzdr` - -4.4, score 93.9 (#11)
