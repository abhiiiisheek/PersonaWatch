#!/usr/bin/env bash
set -euo pipefail
python -m pip install -e ".[hf,dev]"
personawatch validate-data --config configs/experiments/qwen_1_5b.yaml
personawatch extract-vectors --config configs/experiments/qwen_1_5b.yaml
personawatch run-benchmark --config configs/experiments/qwen_1_5b.yaml
personawatch make-annotation-sheet --config configs/experiments/qwen_1_5b.yaml
cat <<'EOF'
Generation is complete. Annotate:
  outputs/qwen_1_5b/benchmark/annotation_sheet.csv
Then run:
  personawatch import-annotations --config configs/experiments/qwen_1_5b.yaml --csv outputs/qwen_1_5b/benchmark/annotation_sheet.csv
  personawatch train-monitor --config configs/experiments/qwen_1_5b.yaml
  personawatch evaluate --config configs/experiments/qwen_1_5b.yaml
EOF
