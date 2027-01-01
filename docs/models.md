# Available Models

## Blablador Models

The following models are available via the Helmholtz Blablador API. You can list them dynamically using `hellm models available`.

### Token Limits

Each model has a maximum context window size (in tokens) that determines how much text it can process at once. HeLLMholtz provides comprehensive token limit information for all supported providers.

#### Blablador Models by Size

- **Large Models (128k+ tokens)**: Ministral, GPT-OSS, MiniMax, Qwen3 variants, Code models, Vision models
- **Medium Models (32k tokens)**: Apertus, NVIDIA, Experimental models, Fast/Small aliases
- **Small Models (16k tokens)**: Phi-4, Legacy GPT-3.5-turbo
- **Embedding Models (8k tokens)**: Alias-embeddings, text-embedding-ada-002
- **Legacy Models (4k tokens)**: text-davinci-003

#### Other Providers
- **OpenAI**: GPT-4o (128k), GPT-4 Turbo (128k), GPT-3.5-turbo (16k)
- **Anthropic**: Claude 3 family (200k), Claude 2 (100k)
- **Google**: Gemini models (1M theoretical, often 32k-128k in practice)
- **Ollama**: Varies by model (Llama 3.2: 128k, Mistral: 32k, etc.)

You can query token limits programmatically:

```python
from hellmholtz.providers.blablador_config import get_token_limit, get_all_provider_token_limits

# Get token limit for a specific model
limit = get_token_limit("Ministral-3-14B-Instruct-2512")
print(f"Token limit: {limit}")  # Output: Token limit: 131072

# Get token limit for provider:model format
limit = get_token_limit("openai:gpt-4o")
print(f"GPT-4o token limit: {limit}")  # Output: GPT-4o token limit: 128000

# Get all token limits
all_limits = get_all_provider_token_limits()
print(all_limits["openai"]["gpt-4o"])  # Output: 128000
```

<!-- MODELS:START -->
### Model list

**75 of 143** known models were listed by the API (status at the last registry update). Models marked ⛔ stay in the registry so they come back automatically when the API lists them again.

_Scores from the benchmark of 2027-01-01 (73 prompts); sorted by rank, unbenchmarked models last._

| Model | Family | Context | API | Rank | Score | Speed | Description |
|:--|:--|--:|:--|--:|--:|--:|:--|
| `alias-kimi-k3-1m` | Kimi | 1M | ✅ listed | 1 | 98.8 | 66 | Model from Blablador API |
| `alias-deepseek-v41-flash-booster` | DeepSeek | 1M | ✅ listed | 2 | 98.1 | 61 | Model from Blablador API |
| `deepseek-v4.1-flash-at-hzdr` | DeepSeek | 32k | ✅ listed | 3 | 98.0 | 83 | Model from Blablador API |
| `alias-kimi-k31-pro` | Kimi | 1M | ✅ listed | 4 | 97.8 | 66 | Model from Blablador API |
| `alias-mistral5-flash` | Mistral | 1M | ✅ listed | 5 | 97.3 | 67 | Model from Blablador API |
| `alias-mimo-v2.6-pro` | MiMo | 1M | ✅ listed | 6 | 97.1 | 59 | Model from Blablador API |
| `alias-mistral5-nano` | Mistral | 1M | ✅ listed | 7 | 96.8 | 73 | Model from Blablador API |
| `alias-huge` | Other | 1M | ✅ listed | 8 | 96.5 | 62 | Optimized for maximum capability - largest available model |
| `alias-ergo` | Other | 512k | ✅ listed | 9 | 96.3 | 80 | Model from Blablador API |
| `alias-qwen4-35b` | Qwen | 1M | ✅ listed | 10 | 96.2 | 82 | Model from Blablador API |
| `alias-code` | Other | 256k | ✅ listed | 11 | 96.1 | 93 | Optimized for coding tasks |
| `alias-muse-spark` | Other | 1M | ✅ listed | 12 | 95.9 | 67 | Model from Blablador API |
| `alias-science` | Other | 256k | ✅ listed | 13 | 94.3 | 80 | Model from Blablador API |
| `alias-qwen3.8-flash-next` | Qwen | 256k | ✅ listed | 14 | 94.3 | 89 | Model from Blablador API |
| `alias-glimmer` | Other | 256k | ✅ listed | 15 | 93.7 | 85 | Model from Blablador API |
| `alias-qwen3.8-flash-next-940k` | Qwen | 918k | ✅ listed | 16 | 93.3 | 57 | Model from Blablador API |
| `alias-mimo-v2.6-flash` | MiMo | 512k | ✅ listed | 17 | 93.3 | 96 | Model from Blablador API |
| `alias-hyper-arete` | Other | 146k | ✅ listed | 18 | 93.1 | 69 | Model from Blablador API |
| `alias-medgemma` | Gemma | 128k | ✅ listed | 19 | 92.0 | 92 | Model from Blablador API |
| `alias-hyperqwen` | Qwen | 146k | ✅ listed | 20 | 91.8 | 68 | Model from Blablador API |
| `alias-fast` | Other | 128k | ✅ listed | 21 | 91.5 | 87 | Optimized for speed - fastest available model |
| `alias-arete` | Other | 146k | ✅ listed | 22 | 91.5 | 67 | Model from Blablador API |
| `alias-large` | Other | 256k | ✅ listed | 23 | 90.8 | 87 | Optimized for capability - most capable available model |
| `alias-aleph-kolibri-1` | Other | 256k | ✅ listed | 24 | 90.5 | 80 | Model from Blablador API |
| `alias-bienenelfe-1.1` | Other | 256k | ✅ listed | 25 | 89.2 | 75 | Model from Blablador API |
| `alias-glm-5.3-flash` | GLM | 1M | ✅ listed | 26 | 88.7 | 85 | Model from Blablador API |
| `alias-hyperqwen-27b` | Qwen | 146k | ✅ listed | 27 | 87.9 | 69 | Model from Blablador API |
| `alias-eve` | Other | 128k | ✅ listed | 28 | 77.6 | 72 | Alias for EVE-Instruct models |
| `alias-apertus` | Apertus | 256k | ✅ listed | 29 | 71.0 | 44 | Alias for Apertus models |
| `alias-apertus-70b` | Apertus | 256k | ✅ listed | 30 | 66.7 | 44 | Model from Blablador API |
| `A good european model` | other | 256k | ⛔ not listed | – | – | – | Model from Blablador API |
| `Aleph Kolibri` | other | 256k | ⛔ not listed | – | – | – | Model from Blablador API |
| `Anonymizer: M-size ShinrAI PII 1.3` | other | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `Apertus-8B-Instruct-2509` | instruction_tuned | 32k | ⛔ not listed | – | – | – | A new swiss model from September 2025 |
| `Built with Muse Spark Open` | other | 1M | ⛔ not listed | – | – | – | Model from Blablador API |
| `DeepSeek-V4-Flash-0731` | other | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `DeepSeek-V4.1-Flash on JUWELS Booster` | other | 1M | ⛔ not listed | – | – | – | Model from Blablador API |
| `Devstral-Small-2-24B-Instruct-2512` | instruction_tuned | 128k | ⛔ not listed | – | – | – | Devstral Small 2 24B Instruct model from September 2025 |
| `EVE-Instruct` | instruction_tuned | 128k | ⛔ not listed | – | – | – | Expert Earth Observation and Earth Science (ES) domains |
| `Earth observation & Earth science expert, 128k context` | other | 128k | ✅ listed | – | – | – | Model from Blablador API |
| `European model, multilingual, 256k context` | other | 256k | ⛔ not listed | – | – | – | Model from Blablador API |
| `FLUX.2-dev` | other | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `GLM-5.2-AWQ-INT4` | other | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `GPT-OSS-120b` | base_model | 128k | ⛔ not listed | – | – | – | an open model released by OpenAI in August 2025 |
| `German-made model, 256k context` | other | 256k | ✅ listed | – | – | – | Model from Blablador API |
| `Glm-5.3-Flash on Juwels Booster` | other | 1M | ⛔ not listed | – | – | – | Model from Blablador API |
| `Kimi-K3 1M on Juwels Booster` | other | 1M | ⛔ not listed | – | – | – | Model from Blablador API |
| `Kimi-K3-1M` | other | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `MedGemma` | other | 128k | ⛔ not listed | – | – | – | Model from Blablador API |
| `MiMo-V2.6-Flash-RL on Juwels Booster` | other | 1M | ⛔ not listed | – | – | – | Model from Blablador API |
| `MiMo-V2.6-Pro-RL on Juwels Booster` | other | 1M | ⛔ not listed | – | – | – | Model from Blablador API |
| `MiniMax-M2.1` | other | 128k | ⛔ not listed | – | – | – | MiniMax M2.1 model |
| `MiniMax-M2.7` | other | 128k | ⛔ not listed | – | – | – | our best model as of April, 2026 |
| `MiniMax-M3-AWQ-INT4 (strube1-booster)` | other | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `Ministral-3-14B-Instruct-2512` | base_model | 128k | ⛔ not listed | – | – | – | Ministral 3 14B Instruct model from September 2025 |
| `Mis` | other | 32k | ⛔ not listed | – | – | – | Internal miscellaneous model |
| `Muse Glimmer 30b` | other | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `Newest European model, much better than Mistral 4, multilingual, 1M context` | other | 1M | ✅ listed | – | – | – | Model from Blablador API |
| `Phi-4-multimodal-instruct` | instruction_tuned | 16k | ⛔ not listed | – | – | – | Phi-4 multimodal instruct model |
| `Qwen 3.8-27B on Juwels Booster` | base_model | 256k | ⛔ not listed | – | – | – | Model from Blablador API |
| `Qwen 3.8-Flash-Next-125B-AWQ-W4A16 on Juwels Booster` | other | 918k | ⛔ not listed | – | – | – | Model from Blablador API |
| `Qwen 4-35B-A3B on Juwels Booster` | base_model | 256k | ✅ listed | – | – | – | Model from Blablador API |
| `Qwen-Image-2.1 on JUWELS Booster (generation + editing)` | other | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `Qwen3 235` | other | 128k | ⛔ not listed | – | – | – | Qwen3 235B model |
| `Qwen3-Coder-30B-A3B-Instruct` | base_model | 128k | ⛔ not listed | – | – | – | Qwen3 Coder 30B A3B Instruct model |
| `Qwen3-Coder-Next-FP8 from Feb 2026` | other | 32k | ⛔ not listed | – | – | – |  |
| `Qwen3-Coder-Next-FP8` | other | 256k | ⛔ not listed | – | – | – | Code model from Feb 2026 |
| `Qwen3-Next` | other | 128k | ⛔ not listed | – | – | – | Qwen3 Next generation model |
| `Qwen3-VL-32B-Instruct-FP8` | base_model | 128k | ⛔ not listed | – | – | – | Qwen3 VL 32B Instruct FP8 multimodal model |
| `Qwen3.5-122B-A10B-FP8, general purpose large model` | other | 32k | ⛔ not listed | – | – | – |  |
| `Qwen3.5-122B-A10B-FP8` | other | 128k | ⛔ not listed | – | – | – | General-purpose large multimodal model |
| `Qwen3.5-35B-A3B` | base_model | 256k | ⛔ not listed | – | – | – | Multimodal model from Feb 2026 |
| `Qwen3.5-397B-A17B` | base_model | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `Qwen3.6-35B-A3B-FP8` | base_model | 128k | ⛔ not listed | – | – | – | Multimodal model from Apr 2026 |
| `Qwen3.8-27B-FP8` | base_model | 256k | ⛔ not listed | – | – | – | Model from Blablador API |
| `Qwen3.8-Flash-Next-NVFP4, general purpose large model` | other | 256k | ⛔ not listed | – | – | – | Model from Blablador API |
| `Qwen4-35B` | other | 1M | ⛔ not listed | – | – | – | Model from Blablador API |
| `Swift-Qwen3.8-27b` | base_model | 256k | ⛔ not listed | – | – | – | Model from Blablador API |
| `Swiss AI: Apertus-v1.5-70B` | base_model | 128k | ⛔ not listed | – | – | – | Model from Blablador API |
| `Tongyi-DeepResearch-30B-A3B` | base_model | 128k | ⛔ not listed | – | – | – | Tongyi DeepResearch 30B A3B model |
| `alias-anonymizer` | alias | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-bindcraft` | alias | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-bioemu2` | alias | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-cellgemma` | alias | 16k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-clef` | alias | 16k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-deepseek-v4-flash-0731` | alias | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `alias-default` | alias | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `alias-embeddings` | alias | 8k | ✅ listed | – | – | – | Optimized for text embeddings |
| `alias-esmfold2` | alias | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-flux2` | alias | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-function-call` | alias | 128k | ⛔ not listed | – | – | – | Optimized for function calling tasks |
| `alias-glm-huge` | alias | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `alias-image` | alias | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-laya` | alias | 8k | ⛔ not listed | – | – | – | System-One decision model (Jev-compatible) served via /v1/systemone |
| `alias-minimax-m3-awq-int4` | alias | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `alias-mistral-large` | alias | 256k | ⛔ not listed | – | – | – | Model from Blablador API |
| `alias-muse` | alias | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `alias-ocr` | alias | 256k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-proteina-complexa` | alias | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-qwen-huge` | alias | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `alias-qwen3-4b-embeddings` | alias | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-qwen3-4b-reranker` | alias | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-qwen3-4b-reranking` | alias | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-qwen3-8b-embeddings` | alias | 8k | ✅ listed | – | – | – | Optimized for Qwen3 8B embeddings |
| `alias-qwen3-8b-reranking` | alias | 128k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-qwen3.8-27b` | alias | 256k | ⛔ not listed | – | – | – | Model from Blablador API |
| `alias-qwen35-35b-a3b` | alias | 128k | ⛔ not listed | – | – | – | Alias for Qwen3.5-35B-A3B |
| `alias-qwen36-35b` | alias | 128k | ⛔ not listed | – | – | – | Alias for Qwen3.6-35B-A3B-FP8 |
| `alias-qwen38-27b` | alias | 256k | ⛔ not listed | – | – | – | Model from Blablador API |
| `alias-qwen38-quick` | alias | 256k | ⛔ not listed | – | – | – | Model from Blablador API |
| `alias-rfdiffusion3` | alias | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-video` | alias | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `alias-visual-geometry` | alias | 32k | ⛔ not listed | – | – | – | Model from Blablador API |
| `alias-voice-drama3` | alias | 256k | ✅ listed | – | – | – | Model from Blablador API |
| `an open model released by OpenAI in August 2025` | other | 128k | ✅ listed | – | – | – | Model from Blablador API |
| `coding & agentic tool use, 512k context` | other | 512k | ✅ listed | – | – | – | Model from Blablador API |
| `deep reasoning & math, 1M context` | other | 1M | ✅ listed | – | – | – | Model from Blablador API |
| `eve-instruct-4gpu` | instruction_tuned | 32k | ⛔ not listed | – | – | – | EVE instruct deployment on 4 GPUs |
| `fast agentic coding, tools & images, 256k context` | other | 256k | ✅ listed | – | – | – | Model from Blablador API |
| `fast reasoning & coding, 1M context` | other | 1M | ⛔ not listed | – | – | – | Model from Blablador API |
| `fast reasoning & coding` | other | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `faster-whisper-large-v3` | other | 32k | ✅ listed | – | – | – | Whisper large-v3 speech model |
| `fastest reasoning model, 512k context` | other | 512k | ✅ listed | – | – | – | Model from Blablador API |
| `fully open, many European languages, 256k context` | other | 256k | ✅ listed | – | – | – | Model from Blablador API |
| `gpt-3.5-turbo` | other | 8k | ✅ listed | – | – | – | Legacy GPT-3.5 Turbo model |
| `image generation & editing` | other | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `image generator (Black Forest Labs)` | other | 32k | ✅ listed | – | – | – | Model from Blablador API |
| `large general model, 1M context` | other | 1M | ✅ listed | – | – | – | Model from Blablador API |
| `medical text & image questions, 128k context` | other | 128k | ✅ listed | – | – | – | Model from Blablador API |
| `nemotron-3-nano-omni-30b-bf16-262k-8gpu` | other | 256k | ⛔ not listed | – | – | – | Nemotron omni 30B model |
| `quick answers & code, 256k context` | other | 256k | ⛔ not listed | – | – | – | Model from Blablador API |
| `science: chemistry, materials, life sciences, 256k context` | other | 1M | ✅ listed | – | – | – | Model from Blablador API |
| `single-cell perturbation response (Google DeepMind)` | other | 16k | ✅ listed | – | – | – | Model from Blablador API |
| `strong general model, ~940k context` | other | 918k | ✅ listed | – | – | – | Model from Blablador API |
| `strongest all-rounder: reasoning, code, images, 1M context` | other | 1M | ✅ listed | – | – | – | Model from Blablador API |
| `text-davinci-003` | other | 8k | ✅ listed | – | – | – | Legacy text generation model |
| `text-embedding-ada-002` | other | 8k | ✅ listed | – | – | – | Legacy text embedding model |
| `trustllm-v2-8b-sft-8k` | other | 8k | ⛔ not listed | – | – | – | Model from Blablador API |
| `trustllm-v2-8b-sft-mixb2-exp` | other | 8k | ⛔ not listed | – | – | – | Model from Blablador API |
| `trustllm-v2-8b-sft` | other | 4k | ⛔ not listed | – | – | – | Model from Blablador API |
| `very fast everyday chat, code & images, 256k context` | instruction_tuned | 256k | ✅ listed | – | – | – | Model from Blablador API |
| `very fast general chat & coding, 1M context` | instruction_tuned | 1M | ✅ listed | – | – | – | Model from Blablador API |
| `vggt-omega-1b` | other | 32k | ⛔ not listed | – | – | – | Model from Blablador API |

> Generated by `scripts/build_docs.py` from `models_status.yaml` and the latest benchmark; do not edit by hand.
<!-- MODELS:END -->

## Other Providers

HeLLMholtz supports any provider supported by `aisuite`, including:

- **OpenAI**: `openai:gpt-4o`, `openai:gpt-3.5-turbo`, etc.
- **Anthropic**: `anthropic:claude-3-opus-20240229`, etc.
- **Google**: `google:gemini-pro`, etc.
- **Ollama**: `ollama:llama3`, `ollama:mistral`, etc. (requires local Ollama instance)
