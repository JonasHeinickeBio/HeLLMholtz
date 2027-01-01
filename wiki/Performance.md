# Model performance

_Updated 2027-01-01 · 30 models · 73 prompts · judges: alias-deepseek-v41-flash-booster, alias-huge_

- **Best overall:** `alias-kimi-k3-1m` with **98.8** points
- **Fastest of the top group (within 5 points of #1):** `alias-code` - 0.50 s to first token, 342 tok/s
- **Best quality/speed balance (70 % quality, 30 % speed):** `alias-code` - 96.1 points, speed 93

Scores are 0-100 per prompt (exact answers, executed unit tests and format rules). 37 of 73 prompts are scored by their deterministic checks alone; the others blend the checks (60 %) with a blind LLM-judge panel (40 %). Failed, truncated and empty runs count as 0. Speed comes from a separate streamed probe per model (time to first token and decode throughput) and never changes the quality score; a model without a successful probe falls back to the throughput of its quality runs, so its speed rests on end-to-end latency. Details: [Benchmarking](https://jonasheinickebio.github.io/HeLLMholtz/benchmarking/). The interactive version with filters, charts and per-prompt drill-down is the [live dashboard](https://jonasheinickebio.github.io/HeLLMholtz/benchmark/).

## Which model for which job

| Use case | Model | Score | TTFT / throughput |
|:--|:--|:--|--:|
| Highest quality | `alias-kimi-k3-1m` | 98.8 | 0.88 s / 64 tok/s |
| Best fast model (≥ 150 tok/s) | `deepseek-v4.1-flash-at-hzdr` | 98.0 | 0.97 s / 382 tok/s |
| Best mid-speed model (60-150 tok/s) | `alias-kimi-k3-1m` | 98.8 | 0.88 s / 64 tok/s |
| Coding | `alias-kimi-k3-1m` | 98.8, coding 100 | 0.88 s / 64 tok/s |
| Math | `alias-kimi-k3-1m` | 98.8, math 100 | 0.88 s / 64 tok/s |
| Reasoning | `alias-kimi-k31-pro` | 97.8, reasoning 99 | 0.82 s / 63 tok/s |
| Medical | `alias-kimi-k3-1m` | 98.8, medical 100 | 0.88 s / 64 tok/s |
| Multilingual | `alias-kimi-k3-1m` | 98.8, multilingual 100 | 0.88 s / 64 tok/s |
| Long context | `alias-kimi-k3-1m` | 98.8, long context 100 | 0.88 s / 64 tok/s |

## Leaderboard

| # | Model | Family | Score | Speed | TTFT s | Tok/s | Reliab. | Prompts |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|
| 🥇 | `alias-kimi-k3-1m` | Kimi | **98.8** | 66 | 0.88 | 64 | 100% | 73 |
| 🥈 | `alias-deepseek-v41-flash-booster` | DeepSeek | **98.1** | 61 | 0.85 | 46 | 100% | 73 |
| 🥉 | `deepseek-v4.1-flash-at-hzdr` | DeepSeek | **98.0** | 83 | 0.97 | 382 | 100% | 73 |
| 4 | `alias-kimi-k31-pro` | Kimi | **97.8** | 66 | 0.82 | 63 | 100% | 73 |
| 5 | `alias-mistral5-flash` | Mistral | **97.3** | 67 | 1.45 | 108 | 100% | 73 |
| 6 | `alias-mimo-v2.6-pro` | MiMo | **97.1** | 59 | 1.39 | 65 | 99% | 73 |
| 7 | `alias-mistral5-nano` | Mistral | **96.8** | 73 | 1.47 | 151 | 100% | 73 |
| 8 | `alias-huge` | Other | **96.5** | 62 | 1.09 | 61 | 100% | 73 |
| 9 | `alias-ergo` | Other | **96.3** | 80 | 0.61 | 107 | 99% | 73 |
| 10 | `alias-qwen4-35b` | Qwen | **96.2** | 82 | 0.50 | 104 | 100% | 73 |
| 11 | `alias-code` | Other | **96.1** | 93 | 0.50 | 342 | 100% | 73 |
| 12 | `alias-muse-spark` | Other | **95.9** | 67 | 0.85 | 69 | 99% | 73 |
| 13 | `alias-science` | Other | **94.3** | 80 | 0.64 | 116 | 99% | 73 |
| 14 | `alias-qwen3.8-flash-next` | Qwen | **94.3** | 89 | 0.44 | 140 | 99% | 73 |
| 15 | `alias-glimmer` | Other | **93.7** | 85 | 0.86 | 308 | 99% | 73 |

_Top 15 of 30; the full ranking is in the dashboard._

## Best per category

| Category | 1st | 2nd | 3rd |
|:--|:--|:--|:--|
| Coding | `alias-kimi-k3-1m` (100) | `alias-kimi-k31-pro` (100) | `alias-mistral5-flash` (100) |
| Creative | `alias-kimi-k31-pro` (100) | `alias-qwen4-35b` (100) | `alias-code` (100) |
| Extraction | `alias-kimi-k3-1m` (100) | `alias-deepseek-v41-flash-booster` (100) | `deepseek-v4.1-flash-at-hzdr` (100) |
| Instruction | `alias-kimi-k3-1m` (99) | `alias-deepseek-v41-flash-booster` (99) | `deepseek-v4.1-flash-at-hzdr` (99) |
| Knowledge | `alias-mistral5-flash` (100) | `alias-medgemma` (100) | `alias-glimmer` (100) |
| Long context | `alias-kimi-k3-1m` (100) | `alias-deepseek-v41-flash-booster` (100) | `deepseek-v4.1-flash-at-hzdr` (100) |
| Math | `alias-kimi-k3-1m` (100) | `alias-deepseek-v41-flash-booster` (100) | `deepseek-v4.1-flash-at-hzdr` (100) |
| Medical | `alias-kimi-k3-1m` (100) | `alias-kimi-k31-pro` (100) | `alias-mistral5-nano` (100) |
| Multilingual | `alias-kimi-k3-1m` (100) | `alias-deepseek-v41-flash-booster` (100) | `alias-kimi-k31-pro` (100) |
| Reasoning | `alias-kimi-k31-pro` (99) | `alias-muse-spark` (98) | `alias-code` (98) |
| Safety | `alias-kimi-k3-1m` (100) | `alias-deepseek-v41-flash-booster` (100) | `deepseek-v4.1-flash-at-hzdr` (100) |

## Speed ranking

Speed score = mean of throughput (10 tok/s = 0, 200 tok/s = 100) and time to first token (10 s = 0, 0.3 s = 100), both log-scaled.

| # | Model | Speed | TTFT s | Tok/s | Latency s | Score |
|:--|:--|--:|--:|--:|--:|--:|
| 1 | `alias-mimo-v2.6-flash` | 96 | 0.40 | 583 | 1.0 | 93.3 |
| 2 | `alias-code` | 93 | 0.50 | 342 | 1.5 | 96.1 |
| 3 | `alias-medgemma` | 92 | 0.36 | 139 | 2.1 | 92.0 |
| 4 | `alias-qwen3.8-flash-next` | 89 | 0.44 | 140 | 2.4 | 94.3 |
| 5 | `alias-large` | 87 | 0.45 | 132 | 2.5 | 90.8 |
| 6 | `alias-fast` | 87 | 0.75 | 208 | 1.9 | 91.5 |
| 7 | `alias-glm-5.3-flash` | 85 | 0.54 | 137 | 6.1 | 88.7 |
| 8 | `alias-glimmer` | 85 | 0.86 | 308 | 3.8 | 93.7 |
| 9 | `deepseek-v4.1-flash-at-hzdr` | 83 | 0.97 | 382 | 1.4 | 98.0 |
| 10 | `alias-qwen4-35b` | 82 | 0.50 | 104 | 4.3 | 96.2 |
| 11 | `alias-aleph-kolibri-1` | 80 | 0.40 | 80 | 3.5 | 90.5 |
| 12 | `alias-science` | 80 | 0.64 | 116 | 4.8 | 94.3 |

## Thinking behaviour

Share of output tokens spent on reasoning and how often a model ran into the token limit before finishing.

| Model | Thinking share of output | Hit token limit | Reasoning score |
|:--|--:|--:|--:|
| `alias-glimmer` | 91% | 1% | 97 |
| `alias-muse-spark` | 88% | 1% | 98 |
| `alias-hyperqwen` | 85% | 3% | 87 |
| `alias-hyperqwen-27b` | 85% | 7% | 89 |
| `alias-hyper-arete` | 84% | 3% | 97 |
| `alias-arete` | 84% | 4% | 92 |
| `alias-ergo` | 83% | 1% | 92 |
| `alias-mistral5-nano` | 81% | 0% | 83 |
| `alias-aleph-kolibri-1` | 81% | 1% | 85 |
| `alias-qwen3.8-flash-next` | 80% | 1% | 94 |
| `alias-kimi-k3-1m` | 80% | 0% | 98 |
| `alias-qwen3.8-flash-next-940k` | 80% | 0% | 90 |

## What changed

- `alias-kimi-k3-1m` - +28.0, score 98.8 (#1)
- `alias-muse-spark` - +28.0, score 95.9 (#12)
- `alias-apertus-70b` - -9.9, score 66.7 (#30)
- `alias-eve` - -7.0, score 77.6 (#28)
- `alias-apertus` - -6.4, score 71.0 (#29)
- `alias-deepseek-v41-flash-booster` - +6.3, score 98.1 (#2)
- `alias-bienenelfe-1.1` - -5.9, score 89.2 (#25)
- `alias-mimo-v2.6-flash` - -4.6, score 93.3 (#17)
- `alias-glimmer` - -4.2, score 93.7 (#15)
- `alias-hyper-arete` - -4.1, score 93.1 (#18)
