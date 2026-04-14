# EvalForge

EvalForge is a config-driven LLM evaluation and benchmarking toolkit covering:

- Capability evals (reasoning, math, coding, instruction-following)
- Safety evals (refusal rate, harm generation)
- Calibration (ECE, reliability diagram, temperature scaling)

This repo’s code is organized as top-level Python modules (`evals/`, `judges/`, `stats/`, ...). The CLI entrypoint is `evalforge.py`.

## Install

```bash
pip install -r requirements.txt
pip install -e .
```

## Run

Set an API key (depending on your `configs/eval_config.yaml`):

```bash
# Anthropic
export ANTHROPIC_API_KEY="..."

# OpenAI
export OPENAI_API_KEY="..."
```

Run the full suite (or cap tasks for a smoke test):

```bash
evalforge run --config configs/eval_config.yaml --max-tasks 3
```

Outputs are written to `output.save_path` (default `results/`) as:

- `<run_name>.json` (aggregates + optional per-task rows)
- `<run_name>.md` (minimal summary report)

## Notes

- Sample benchmarks live in `benchmarks/sample_tasks/`.
- If you add new evals, implement `BaseEval.load_tasks()` and `BaseEval.evaluate_response()` in a new module under `evals/`.

