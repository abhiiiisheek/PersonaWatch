#!/usr/bin/env bash
set -euo pipefail
rm -rf outputs/smoke
personawatch demo --config configs/experiments/smoke.yaml
sha256sum outputs/smoke/vectors/persona_vectors.npz \
          outputs/smoke/benchmark/features.jsonl \
          outputs/smoke/evaluation/metrics.json
