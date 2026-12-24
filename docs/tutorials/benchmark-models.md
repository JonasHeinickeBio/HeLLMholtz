# Benchmark a set of models

This tutorial runs a small benchmark, has judge models score the answers and turns the
result into a report.

## 1. Install and set your key

You need Python 3.12 or newer and a [Blablador](../blablador-api.md) API key.

```bash
git clone https://github.com/JonasHeinickeBio/HeLLMholtz.git
cd HeLLMholtz
python -m venv .venv && source .venv/bin/activate
pip install -e ".[reporting]"
cp .env.example .env
```

Set `BLABLADOR_API_KEY` in `.env` (see [Configuration](../configuration.md) for the other
variables), then check the setup:

```bash
hellm doctor
hellm models available
```

## 2. Run the benchmark

```bash
hellm bench --models blablador:alias-fast,blablador:alias-large \
  --quick --temperatures 0.2 --replications 1 --max-tokens 4096 \
  --evaluate-with default
```

`--quick` uses a short set of prompts across all categories. Without `--temperatures` and
`--replications`, every prompt runs at three temperatures, three times each. Reasoning
models need a generous `--max-tokens`, otherwise they can spend it all on thinking and
return an empty answer.

`--evaluate-with default` sends the answers to a panel of judge models. A judge never
grades its own model, and judges that are not available are dropped with a warning.

The command prints how many tests it will run and saves a JSON file in `results/`; judged
runs end in `_evaluated.json`. An interrupted run leaves a `.partial.jsonl` file that you
can pass to `--resume`.

## 3. Read the results

```bash
hellm report results/<file>_evaluated.json --format html-detailed
hellm analyze results/<file>_evaluated.json --html-report reports/analysis.html
```

`report` writes the file under `reports/` and prints its path (Markdown is the default
format). `analyze` ranks the models by their judge scores. Open the HTML files in a browser.

The [live dashboard](https://jonasheinickebio.github.io/HeLLMholtz/benchmark/) shows the
project's own weekly runs, so you can compare your numbers with them.
[Benchmarking](../benchmarking.md) explains the scoring, the prompt tiers, rate limits and
how the dashboard is built.
