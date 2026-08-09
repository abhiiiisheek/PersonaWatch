# Tested execution

The packaged repository was checked on 2026-08-03 with Python 3.13 in an offline container.

Verified commands:

```bash
pytest -q
personawatch demo --config configs/experiments/smoke.yaml
python -m compileall -q personawatch tests
python -m personawatch --help
```

Result:

- 9 tests passed.
- The synthetic end-to-end demo produced vector, benchmark, monitor, metric, prediction, and plot artifacts.
- Real-model execution was not run in the packaging environment because it requires downloading model weights and suitable compute.

Synthetic metrics are engineering checks only and are deliberately excluded from the repository archive.
