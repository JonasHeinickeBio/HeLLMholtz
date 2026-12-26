# Blablador API

Facts about the Blablador service that HeLLMholtz relies on. Source: the AI@JSC guides (API
reference, rate limits, model shims, Anthropic and Responses dialects), verified December 2026.
The constants live in `hellmholtz.providers.blablador_api`.

## Endpoint and key

| | |
|---|---|
| OpenAI-compatible base | `https://api.blablador.fz-juelich.de/v1` (the older `api.helmholtz-blablador` host still answers) |
| Anthropic base | `https://api.blablador.fz-juelich.de` (no `/v1`) |
| Auth | `Authorization: Bearer $BLABLADOR_API_KEY` |
| Key | created at the [Token Generator](https://token.blablador.fz-juelich.de), `blablador-` plus 64 hex characters, valid at most 365 days |

`BLABLADOR_API_BASE` is optional; an empty value counts as unset. The response `model` field echoes
the *resolved* model (`alias-fast` comes back as `01 - GPT-OSS-120b - ...`), so never compare it with
what you sent. Prompts longer than `max_model_len` (prompt plus completion, from `/v1/models`) fail
instead of being truncated. The proxy drops requests after 600 s, so stream long generations.

## Endpoints

| Endpoint | Models | Notes |
|---|---|---|
| `POST /v1/chat/completions` | chat, `alias-ocr`, `alias-anonymizer`, `alias-visual-geometry` | OpenAI body, `stream`, `tools` |
| `POST /v1/messages` | chat | Anthropic Messages dialect, thinking block before the text block |
| `POST /v1/responses` | chat, molecular jobs | `input`, `max_output_tokens`, typed `output` list |
| `POST /v1/embeddings` | `alias-embeddings` (4096 dim), `alias-qwen3-4b-embeddings` (2560 dim) | `text-embedding-ada-002`, `gpt-3.5-turbo`, `text-davinci-003` map to the 8B embedder |
| `POST /v1/rerank`, `/v1/score` | `alias-qwen3-4b-reranker`, `alias-qwen3-8b-reranking` | `/v1/score` takes `text_1` and **one** `text_2` |
| `POST /v1/images/generations`, `/v1/images/edits` | `alias-image`, `alias-flux2` | edits are multipart; output is JPEG |
| `POST /v1/videos/sync` | `alias-video` | multipart; a 4 s clip took about 200 s |
| `POST /v1/audio/speech`, `/v1/audio/transcriptions` | `alias-voice-drama3`, `faster-whisper-large-v3` | transcriptions are multipart |
| `POST /v1/systemone` | `alias-clef` | typed decisions; field is `instructions`, not `question` |
| `POST /tokenize`, `/detokenize` | chat | at the host root, not under `/v1` |
| `GET /v1/models` | all | `max_model_len`, `modalities`, `max_input_tokens` |

Anything that takes a file is multipart; sending JSON there produces the misleading
`missing 'model' in request body` 400. `/v1/files` and `/v1/batches` return 500: there is no batch API.

HeLLMholtz tags every registry entry with a `model_kind` (inferred from its identifier by
`infer_model_kind`). Only `chat` models are benchmarked for quality; `ocr`, `anonymizer` and `specialist` (CellGemma, which needs a fixed prompt format) answer
on the chat endpoint but are not quality-benchmarked; the rest (`embedding`, `rerank`, `image`,
`video`, `speech`, `transcription`, `systemone`, `geometry`, `molecular`) are rejected on chat with a
message naming the right endpoint, and their availability is read from `/v1/models` instead of a
chat probe.

## Rate limits

Limits count requests per key **and per exact `model` string**, in 60 s windows. The category of a
key is external (default), internal (`@fz-juelich.de` or `134.94.*`), elevated (production
services), degraded (1 request per 60 s) or banned (403).

| model string | external | internal | elevated |
|---|---:|---:|---:|
| `alias-fast` | 60 | 100 | 120 |
| `alias-code` | 40 | 60 | 120 |
| `alias-large` | 40 | 60 | 80 |
| `alias-huge` | 30 | 40 | 80 |
| `deepseek-v4.1-flash-at-hzdr` | 60 | 100 | 120 |
| `alias-embeddings`, `alias-qwen3-8b-embeddings` | 200 | 240 | 360 |
| `alias-eve` | 60 | 100 | 1000 |
| `alias-ocr` | 10 | 20 | 40 |
| `faster-whisper-large-v3` | 60 | 60 | 60 |
| `alias-clef` | 1000 | 1000 | 1000 |
| everything else (`default`) | 20 | 40 | 140 |

Descriptive names (`90 - Kimi-K3 1M on Juwels Booster`) and experimental aliases all share the
`default` bucket, so `alias-fast` gives 60 requests/min where the long name of the same model gives
20. `hellm bench` prints a note when you pass descriptive names.

Over the limit the API answers **429 with a `Retry-After` header**. The model is then throttled for
your key for 60 s after the first violation and 120 s after each further one (the count resets after
two quiet minutes), so a tight retry loop keeps you locked out. The benchmark runner waits for
`Retry-After` (or 61 s, then 121 s) before it retries. `chat()` waits at most `HELLM_MAX_RETRY_WAIT`
seconds (default 30) in total and fails at once if the API asks for longer.

## Errors

| Status | Meaning |
|---|---|
| 400 | invalid body, or JSON sent to a multipart route |
| 401 | missing or invalid key |
| 403 | key banned (empty body) |
| 422 | schema error, with `detail[].loc` |
| 429 | rate limited, see `Retry-After` |
| 500 | often a model reload; retry |
| 503 | `Model '<name>' is temporarily unavailable`; retry after a pause or switch alias |

## Reasoning models

Thinking arrives in `choices[0].message.reasoning` (not `reasoning_content`) and shares the
`max_tokens` budget. `content: null` with `finish_reason: "length"` means the model was cut off while
thinking. `reasoning_effort` (`low`/`medium`/`high`) is accepted by GPT-OSS. HeLLMholtz reads both
field names when it measures thinking tokens and when it streams the speed probe, and scores a
`finish_reason=length` answer as a failed run.

## Anthropic and Responses dialects

Blablador speaks three dialects on the same model names and the same per-model limits:

```bash
# OpenAI SDK: base URL with /v1
OPENAI_BASE_URL=https://api.blablador.fz-juelich.de/v1
# Anthropic SDK and Claude Code: base URL WITHOUT /v1, token as auth token
ANTHROPIC_BASE_URL=https://api.blablador.fz-juelich.de
ANTHROPIC_AUTH_TOKEN=$BLABLADOR_API_KEY
ANTHROPIC_MODEL=alias-code
```

Anthropic responses usually begin with a `thinking` block, so iterate the content blocks. A Responses
call with a small `max_output_tokens` returns `status: "incomplete"` and an empty `output_text`.
This means Claude Code can talk to Blablador directly; the [LiteLLM proxy](claude-code.md) remains
useful for routing several providers behind one endpoint.

## Non-chat shims

* **Molecular jobs** (`alias-esmfold2`, `alias-bioemu2`, `alias-rfdiffusion3`, `alias-bindcraft`,
  `alias-proteina-complexa`): `POST /v1/responses` with `stream: false` and `input` set to a
  *serialised JSON string* with an `action` (`queue`, `submit`, `status`, `cancel`, `artifact`).
  `submit` needs a UUID `request_id`; polling no faster than `poll_after_seconds` (10 s); a finished
  job has `status: "completed"` and `terminal: true`; artifacts are fetched in chunks of at most
  1 MiB.
* **Visual geometry** (`alias-visual-geometry`): chat completions where the text is a command
  (`step`, `finish`, `download`, `status`, `queue`) and photos are base64 `image_url` parts; the
  reply `content` is a JSON string.
* **Clef** (`alias-clef`): `/v1/systemone` with `state` and `questions` of type `choice`, `score` or
  `noul`.

## Apps

Native apps (Mac, iPhone, iPad, Android, Windows, Linux, Raspberry Pi) are not in an app store; they
ship from [github.com/surak/blablador-ios](https://github.com/surak/blablador-ios). They fetch a key
through an Approve page in the Token Generator and store it in the OS keystore.
