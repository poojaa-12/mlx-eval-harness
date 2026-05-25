# MLX Eval Harness

On-device evaluation harness for MLX-compatible language models on Apple silicon.

## What it does

- Runs instruction-following, adversarial, and consistency evaluations.
- Measures latency metrics per prompt: TTFT, throughput, and process memory delta.
- Produces a structured JSON report and supports multi-model comparison output.

## Setup

```bash
cd mlx-eval-harness
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify MLX sees GPU:

```bash
python -c "import mlx.core as mx; print(mx.default_device())"
```

## Run a single model

```bash
python eval.py \
  --model mlx-community/Qwen3-1.7B-4bit \
  --suite evals \
  --output results/qwen3_1.7b.json
```

## Compare multiple models

```bash
python compare.py \
  --results results/qwen3_0.6b.json results/qwen3_1.7b.json results/qwen3_4b.json \
  --output results/comparison_table.md
```

## Notes

- The included eval JSONL files are starter examples.
- Expand them to your target sizes (100/50/50 groups) and then freeze the suite.
- Results now include a `run_config` block with key runtime settings and suite file SHA-256 hashes for reproducibility.
- If `evals/suite_manifest.json` exists, `run_config` also captures `suite_version` and manifest hash.
- Throughput is measured on generated tokens after the first token (prefill excluded); memory is process RSS delta and may not equal accelerator peak memory.

## Freeze/check suite

```bash
python tools/generate_suite.py
python tools/freeze_suite.py --suite evals --version v1-expanded --mode write
python tools/freeze_suite.py --suite evals --version v1-expanded --mode check
```

`eval.py` validates suite file hashes against `evals/suite_manifest.json` when present.
