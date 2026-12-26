# Model Monitoring

HeLLMholtz includes comprehensive monitoring capabilities for tracking model availability and configuration consistency, particularly for Blablador models.

## Overview

The monitoring system provides:

- **Model Availability Tracking**: Check which models are currently available via the API
- **Configuration Consistency**: Ensure your local configuration matches available models
- **Accessibility Testing**: Test actual model accessibility with real API calls
- **Health Monitoring**: Monitor API endpoints and model status

## Live status

The `hourly-availability.yml` workflow sends one tiny request to every Blablador chat alias each hour
and publishes the result on the `status-data` branch: `availability.json` (status, HTTP code and latency
per model plus a week of hourly points), `badge.json` (the README badge) and `availability.svg`.
Run it locally with `python3 -I scripts/check_availability.py --out status-out`.

## Python API

### Basic Monitoring

```python
from hellmholtz.monitoring import ModelAvailabilityMonitor

# Initialize monitor (uses environment variables)
monitor = ModelAvailabilityMonitor()

# Get currently available models from API
api_models = monitor.get_api_models()
print(f"Available models: {len(api_models)}")

# Get configured models from local config
config_models = monitor.get_configured_models()
print(f"Configured models: {len(config_models)}")
```

### Testing Model Accessibility

```python
# Test if a specific model is accessible
is_accessible, latency = monitor.test_model_accessibility("GPT-OSS-120b")
print(f"Model accessible: {is_accessible}, Latency: {latency:.2f}s")

# Analyze overall availability
analysis = monitor.analyze_availability(test_accessibility=True)
print(analysis)
```

### Custom Configuration

```python
# Use custom API credentials
monitor = ModelAvailabilityMonitor(
    api_key="your-api-key",
    api_base="https://api.blablador.fz-juelich.de/v1"
)
```

## Command Line Interface

### Basic Model Listing

```bash
# List all available models
hellm models
```

### Model Monitoring

```bash
# Monitor model availability
hellm monitor

# Test actual model accessibility (makes real API calls)
hellm monitor --test-accessibility

# Check configuration consistency
hellm monitor --check-config
```

### Output Example

```
Model Availability Analysis
══════════════════════════════════════════════

API Models Found: 15
Configured Models: 12

✅ Available Models:
  • gpt-4o (accessible, 0.85s latency)
  • claude-3-sonnet (accessible, 1.12s latency)
  • gemini-pro (accessible, 0.92s latency)

⚠️  Configuration Issues:
  • Model 'old-model-v1' not found in API
  • Model 'deprecated-model' marked as inactive

Health Summary:
  • Overall Success Rate: 92.3%
  • Average Latency: 0.96s
  • Total Tests: 15
```

## Usage log

Set `HELLM_USAGE_LOG` to a file path to append one JSON line per model request. It is off by
default.

```bash
export HELLM_USAGE_LOG=~/.local/state/hellmholtz/usage.jsonl
hellm chat --model blablador:GPT-OSS-120b "Hello"
hellm usage summary                      # or: hellm usage summary --file usage.jsonl
```

The summary shows calls, failures, prompt and completion tokens, and mean and p95 latency per
model. Latencies include failed calls.

| Field | Content |
|-------|---------|
| `timestamp` | Start of the call, ISO 8601 UTC |
| `model` | Model identifier as passed by the caller |
| `operation` | `chat`, `chat_raw` or `stream` (speed probe) |
| `latency_seconds` | Wall-clock time of the call, including retries made inside the provider SDK |
| `prompt_tokens`, `completion_tokens`, `total_tokens` | As reported by the provider, otherwise `null` |
| `ok` | `false` if the call raised |
| `error_type` | Exception class name, otherwise `null` |
| `run_id` | Benchmark run, as in the name of the runner's result file, otherwise `null` |
| `prompt_id` | Benchmark prompt, otherwise `null` |
| `role` | `benchmark`, `judge` or `speed_probe`, otherwise `null` |

The last three are set for requests of the benchmark runner, the judge panel and the speed probe.
`scripts/run_llm_judge.py` sets no `run_id`. Other callers can set them with
`hellmholtz.core.usage.usage_context`, entered in the thread that makes the request.

Messages, response text, error messages and API keys are not recorded. Cost is not computed:
the repository has no price table, and Blablador is free of charge to users.

The log covers everything that goes through `hellmholtz.client.chat` or `chat_raw`: the chat
commands, fallback chains (each failed attempt is its own record), monitoring, the MCP chat tools,
benchmark and judge runs, and the
benchmark speed probe, where each retry is its own record. An empty or truncated answer
counts as `ok` here even if the benchmark scores it as a failure. Not covered: System-One requests, the Blablador provider's own availability check, the hourly availability
script, and external tools such as the LiteLLM proxy or lm-eval.

A tracing backend can be attached in Python with `hellmholtz.core.usage.add_sink`, which calls your
function with every `UsageRecord`, with or without `HELLM_USAGE_LOG`. The function runs in the
calling thread, so it should return quickly and be thread-safe. If it raises, a warning is logged
once and the model call continues.

```python
from hellmholtz.core.usage import add_sink

add_sink(lambda record: print(record.model, record.total_tokens))
```

## Configuration

The monitoring system uses the same environment variables as the main client:

```bash
# Required
BLABLADOR_API_KEY=your-api-key
BLABLADOR_API_BASE=https://api.blablador.fz-juelich.de/v1

# Optional
HELMHOLTZ_TIMEOUT_SECONDS=30
```

## Integration with CI/CD

You can integrate monitoring into your CI/CD pipelines:

```bash
#!/bin/bash
# Health check script
hellm monitor --test-accessibility --json > health_report.json

# Check if critical models are available
if ! jq '.summary.overall_success_rate > 0.95' health_report.json; then
    echo "Model health check failed!"
    exit 1
fi
```

## Troubleshooting

### Common Issues

**Connection Timeout**
```bash
# Increase timeout
export HELMHOLTZ_TIMEOUT_SECONDS=60
hellm monitor --test-accessibility
```

**API Key Issues**
```bash
# Verify API key is set
echo $BLABLADOR_API_KEY
# Should show your key (keep it secret!)
```

**Model Not Found**
- Check if the model name/alias is correct
- Verify the model is still available in the API
- Update your configuration if needed

### Debug Mode

Enable debug logging for detailed information:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

monitor = ModelAvailabilityMonitor()
# Now you'll see detailed API requests/responses
```
