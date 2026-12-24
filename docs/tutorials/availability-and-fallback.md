# Check model availability and fall back to a local model

Hosted models can be restarted or rate limited. This tutorial shows how to see which models
answer and how to have a local [Ollama](https://ollama.com) model take over when one does not.
It assumes HeLLMholtz is installed and your key is set, as in
[step 1 of the benchmark tutorial](benchmark-models.md#1-install-and-set-your-key).

## 1. See which models are up

```bash
# Models the Blablador API lists right now
hellm models available

# Send one tiny request to a single model; exits with code 1 if it does not answer
hellm models check blablador:alias-fast

# Compare the API with the local configuration and test the configured models
hellm models monitor --test-accessibility --no-save-report
```

Leave out `--no-save-report` to keep the report in `reports/`. See
[Model Monitoring](../monitoring.md) for the Python API and the hourly status published by
the project.

## 2. Set up a local model

Install Ollama, start it and pull a model:

```bash
ollama pull llama3.2:3b
hellm ollama status
hellm ollama models
```

## 3. Fall back when the hosted model fails

```bash
hellm chat --model blablador:alias-fast --fallback ollama "Hello"
```

`ollama` stands for `HELLM_OLLAMA_MODEL`, or the first installed model if that is not set.
When the fallback answers, a note on stderr names the model. `--fallback` can be repeated to
build a longer chain.

In Python, the same is done by `chat_with_fallback`:

```python
from hellmholtz.client import chat_with_fallback

answer = chat_with_fallback(
    "blablador:alias-fast",
    [{"role": "user", "content": "Hello"}],
)
```

Without `fallbacks=`, it uses `HELLM_FALLBACK_MODELS` and then local Ollama. If every model
fails it raises `FallbackError`. [Usage](../usage.md#ollama-and-fallback) covers the accepted
model names, and the [client reference](../api/client.md) has the full signatures.
