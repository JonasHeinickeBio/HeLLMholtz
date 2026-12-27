# Model performance

_Updated 2026-12-27 · 29 models · 73 prompts · judges: alias-deepseek-v41-flash-booster, alias-huge_

- **Best overall:** `alias-kimi-k31-pro` with **99.3** points
- **Fastest of the top group (within 5 points of #1):** `alias-glimmer` - 0.40 s to first token, 388 tok/s
- **Best quality/speed balance (70 % quality, 30 % speed):** `alias-glimmer` - 98.0 points, speed 96

Scores are 0-100 per prompt (exact answers, executed unit tests and format rules). 37 of 73 prompts are scored by their deterministic checks alone; the others blend the checks (60 %) with a blind LLM-judge panel (40 %). Failed, truncated and empty runs count as 0. Speed comes from a separate streamed probe per model (time to first token and decode throughput) and never changes the quality score; a model without a successful probe falls back to the throughput of its quality runs, so its speed rests on end-to-end latency. Details: [Benchmarking](https://jonasheinickebio.github.io/HeLLMholtz/benchmarking/). The interactive version with filters, charts and per-prompt drill-down is the [live dashboard](https://jonasheinickebio.github.io/HeLLMholtz/benchmark/).

## Which model for which job

| Use case | Model | Score | TTFT / throughput |
|:--|:--|:--|--:|
| Highest quality | `alias-kimi-k31-pro` | 99.3 | 0.69 s / 42 tok/s |
| Best fast model (≥ 150 tok/s) | `alias-glimmer` | 98.0 | 0.40 s / 388 tok/s |
| Best mid-speed model (60-150 tok/s) | `alias-mistral5-nano` | 99.0 | 1.08 s / 122 tok/s |
| Coding | `alias-kimi-k31-pro` | 99.3, coding 100 | 0.69 s / 42 tok/s |
| Math | `alias-kimi-k31-pro` | 99.3, math 100 | 0.69 s / 42 tok/s |
| Reasoning | `alias-qwen4-35b` | 97.4, reasoning 100 | 0.37 s / 112 tok/s |
| Medical | `alias-kimi-k31-pro` | 99.3, medical 100 | 0.69 s / 42 tok/s |
| Multilingual | `alias-kimi-k31-pro` | 99.3, multilingual 100 | 0.69 s / 42 tok/s |
| Long context | `alias-kimi-k31-pro` | 99.3, long context 100 | 0.69 s / 42 tok/s |

## Leaderboard

| # | Model | Family | Score | Speed | TTFT s | Tok/s | Reliab. | Prompts |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|
| 🥇 | `alias-kimi-k31-pro` | Kimi | **99.3** | 62 | 0.69 | 42 | 100% | 20 |
| 🥈 | `alias-mistral5-nano` | Mistral | **99.0** | 73 | 1.08 | 122 | 100% | 20 |
| 🥉 | `alias-ergo` | Other | **98.1** | 51 | 0.76 | 24 | 100% | 73 |
| 4 | `alias-glimmer` | Other | **98.0** | 96 | 0.40 | 388 | 100% | 20 |
| 5 | `alias-mimo-v2.6-flash` | MiMo | **97.9** | 73 | 0.80 | 93 | 100% | 70 |
| 6 | `alias-qwen4-35b` | Qwen | **97.4** | 87 | 0.37 | 112 | 99% | 72 |
| 7 | `alias-hyper-arete` | Other | **97.2** | 72 | 0.42 | 50 | 100% | 20 |
| 8 | `alias-mimo-v2.6-pro` | MiMo | **97.2** | 56 | 1.15 | 46 | 100% | 54 |
| 9 | `alias-mistral5-flash` | Mistral | **96.9** | 53 | 1.46 | 47 | 100% | 20 |
| 10 | `alias-huge` | Other | **96.8** | 57 | 1.08 | 46 | 100% | 69 |
| 11 | `alias-code` | Other | **96.5** | 90 | 0.60 | 397 | 100% | 70 |
| 12 | `alias-qwen3.8-flash-next-940k` | Qwen | **96.1** | 59 | 0.51 | 27 | 100% | 20 |
| 13 | `alias-bienenelfe-1.1` | Other | **95.1** | 75 | 0.60 | 80 | 100% | 73 |
| 14 | `deepseek-v4.1-flash-at-hzdr` | DeepSeek | **94.7** | 94 | 0.45 | 283 | 99% | 70 |
| 15 | `alias-arete` | Other | **94.0** | 70 | 0.50 | 50 | 99% | 73 |

_Top 15 of 29; the full ranking is in the dashboard._

## Best per category

| Category | 1st | 2nd | 3rd |
|:--|:--|:--|:--|
| Coding | `alias-kimi-k31-pro` (100) | `alias-mistral5-nano` (100) | `alias-glimmer` (100) |
| Creative | `alias-kimi-k31-pro` (100) | `alias-ergo` (100) | `alias-hyperqwen` (100) |
| Extraction | `alias-kimi-k31-pro` (100) | `alias-mistral5-nano` (100) | `alias-ergo` (100) |
| Instruction | `alias-ergo` (99) | `alias-qwen4-35b` (99) | `alias-huge` (99) |
| Knowledge | `alias-kimi-k31-pro` (100) | `alias-mistral5-nano` (100) | `alias-hyper-arete` (100) |
| Long context | `alias-kimi-k31-pro` (100) | `alias-mistral5-nano` (100) | `alias-ergo` (100) |
| Math | `alias-kimi-k31-pro` (100) | `alias-mistral5-nano` (100) | `alias-ergo` (100) |
| Medical | `alias-kimi-k31-pro` (100) | `alias-mistral5-nano` (100) | `alias-glimmer` (100) |
| Multilingual | `alias-kimi-k31-pro` (100) | `alias-mistral5-nano` (100) | `alias-ergo` (100) |
| Reasoning | `alias-qwen4-35b` (100) | `alias-huge` (99) | `alias-kimi-k3-1m` (98) |
| Safety | `alias-kimi-k31-pro` (100) | `alias-mistral5-nano` (100) | `alias-ergo` (100) |

## Speed ranking

Speed score = mean of throughput (10 tok/s = 0, 200 tok/s = 100) and time to first token (10 s = 0, 0.3 s = 100), both log-scaled.

| # | Model | Speed | TTFT s | Tok/s | Latency s | Score |
|:--|:--|--:|--:|--:|--:|--:|
| 1 | `alias-glimmer` | 96 | 0.40 | 388 | 5.2 | 98.0 |
| 2 | `deepseek-v4.1-flash-at-hzdr` | 94 | 0.45 | 283 | 1.1 | 94.7 |
| 3 | `alias-code` | 90 | 0.60 | 397 | 5.5 | 96.5 |
| 4 | `alias-fast` | 90 | 0.37 | 129 | 1.7 | 93.7 |
| 5 | `alias-qwen3.8-flash-next` | 90 | 0.36 | 127 | 2.8 | 91.2 |
| 6 | `alias-qwen4-35b` | 87 | 0.37 | 112 | 8.4 | 97.4 |
| 7 | `alias-large` | 87 | 0.36 | 107 | 4.6 | 93.5 |
| 8 | `alias-aleph-kolibri-1` | 83 | 0.34 | 79 | 7.3 | 93.2 |
| 9 | `alias-science` | 83 | 0.52 | 113 | 4.4 | 91.1 |
| 10 | `alias-glm-5.3-flash` | 82 | 0.44 | 92 | 9.6 | 87.8 |
| 11 | `alias-bienenelfe-1.1` | 75 | 0.60 | 80 | 6.3 | 95.1 |
| 12 | `alias-mistral5-nano` | 73 | 1.08 | 122 | 3.8 | 99.0 |

## Thinking behaviour

Share of output tokens spent on reasoning and how often a model ran into the token limit before finishing.

| Model | Thinking share of output | Hit token limit | Reasoning score |
|:--|--:|--:|--:|
| `alias-glimmer` | 95% | 0% | 94 |
| `alias-muse-spark` | 88% | 1% | 94 |
| `alias-arete` | 85% | 0% | 88 |
| `alias-hyperqwen-27b` | 84% | 2% | 80 |
| `alias-ergo` | 83% | 0% | 95 |
| `alias-hyperqwen` | 83% | 0% | 86 |
| `alias-hyper-arete` | 83% | 0% | 91 |
| `alias-aleph-kolibri-1` | 82% | 1% | 86 |
| `alias-qwen3.8-flash-next-940k` | 82% | 0% | 79 |
| `alias-bienenelfe-1.1` | 81% | 0% | 87 |
| `alias-mistral5-nano` | 80% | 0% | 94 |
| `alias-qwen3.8-flash-next` | 80% | 4% | 89 |

## What changed

- `alias-science` - +75.0, score 91.1 (#22)
- `alias-apertus-70b` - +5.5, score 76.6 (#27)
- `alias-glm-5.3-flash` - -5.0, score 87.8 (#24)
- `alias-muse-spark` - -4.0, score 67.8 (#29)
- `alias-qwen3.8-flash-next` - -2.9, score 91.2 (#21)
- `alias-large` - +2.1, score 93.5 (#18)
- `alias-aleph-kolibri-1` - -1.3, score 93.2 (#19)
- `alias-kimi-k3-1m` - -1.1, score 70.8 (#28)
- `alias-ergo` - +0.9, score 98.1 (#3)
- `alias-huge` - -0.9, score 96.8 (#10)
