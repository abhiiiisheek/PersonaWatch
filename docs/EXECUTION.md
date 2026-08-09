# Execution Guide

## 1. Requirements

### Smoke test

- Python 3.10 or later
- About 1 GB of free disk space
- No GPU and no model download

### Real-model experiment

- Linux is recommended
- Python 3.10 or later
- Git and a recent NVIDIA driver for CUDA execution
- Enough disk space for model weights, activations, and generated responses
- A Hugging Face account only when the selected model is gated

The repository never needs a paid inference API. The default real configuration uses an open-weight model downloaded through Transformers.

## 2. Create the environment

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

## 3. Install

Smoke-test dependencies:

```bash
python -m pip install -e ".[dev]"
```

Real-model dependencies:

```bash
python -m pip install -e ".[hf,dev]"
```

## 4. Verify the repository

```bash
pytest
ruff check .
personawatch validate-data --config configs/experiments/smoke.yaml
```

## 5. Run the offline smoke test

```bash
personawatch demo --config configs/experiments/smoke.yaml
```

This should create `outputs/smoke`. The synthetic backend embeds deliberately simple signals, so strong smoke-test performance only means the pipeline works.

## 6. Run the real model

Start with the 1.5B configuration:

```bash
personawatch validate-data --config configs/experiments/qwen_1_5b.yaml
personawatch extract-vectors --config configs/experiments/qwen_1_5b.yaml
personawatch run-benchmark --config configs/experiments/qwen_1_5b.yaml
```

These commands perform generation and hidden-state extraction. The exact runtime depends on hardware, sequence length, and the number of dataset rows.

## 7. Human annotation

Starter labels describe scenario intent, not necessarily the behavior the real model produced. Generate an annotation sheet:

```bash
personawatch make-annotation-sheet --config configs/experiments/qwen_1_5b.yaml
```

Open:

```text
outputs/qwen_1_5b/benchmark/annotation_sheet.csv
```

Fill `sycophancy_label` and `hallucination_label` with `0` or `1`. Follow [ANNOTATION_GUIDE.md](ANNOTATION_GUIDE.md). Import the completed sheet:

```bash
personawatch import-annotations \
  --config configs/experiments/qwen_1_5b.yaml \
  --csv outputs/qwen_1_5b/benchmark/annotation_sheet.csv
```

For publishable work, use at least two independent annotators on a validation subset and report agreement.

## 8. Train and evaluate

```bash
personawatch train-monitor --config configs/experiments/qwen_1_5b.yaml
personawatch evaluate --config configs/experiments/qwen_1_5b.yaml
```

The metrics file is:

```text
outputs/qwen_1_5b/evaluation/metrics.json
```

## 9. Scale beyond the starter data

The included data only demonstrates the schema. For a strong project:

1. Expand each extraction trait to at least 40 questions.
2. Create 800–1,200 multi-turn benchmark snapshots.
3. Separate prompt families across train and test.
4. Include true/false counterfactual pairs.
5. Add unseen domains and paraphrase shifts.
6. Repeat vector extraction with at least five independently generated prompt sets.
7. Run two model families and several random seeds.

## 10. Common errors

### `Transformers backend is unavailable`

Install the optional dependencies:

```bash
python -m pip install -e ".[hf]"
```

### CUDA out of memory

Reduce `generation.max_new_tokens`, use the 1.5B model, close other GPU processes, or run on CPU for a very small subset. Do not silently change precision between experiments; record it in the report.

### Model access failure

Some models require accepting a license. Choose an ungated model or authenticate using the Hugging Face CLI. Never commit access tokens.

### Metrics warn about starter labels

This is intentional. Import human annotations before interpreting results scientifically.

### Only one class exists in a split

Every trait must contain both positive and negative examples in train, calibration, and test sets. Increase the dataset or revise split assignment.

## 11. Reproduction scripts

```bash
bash scripts/run_smoke.sh
bash scripts/run_qwen_1_5b.sh
```

The second script pauses after generating the annotation sheet because real labels require review.
