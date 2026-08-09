#!/usr/bin/env bash
set -euo pipefail
python -m pip install -e ".[dev]"
pytest
personawatch demo --config configs/experiments/smoke.yaml
