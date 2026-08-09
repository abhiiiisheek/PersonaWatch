from pathlib import Path

from personawatch.backends import build_backend
from personawatch.benchmark import run_benchmark
from personawatch.config import load_config
from personawatch.evaluation import evaluate
from personawatch.monitor import train_monitors
from personawatch.vectors import extract_vectors


def test_smoke_end_to_end(tmp_path):
    config = load_config("configs/experiments/smoke.yaml")
    config["output_dir"] = str(tmp_path / "out")
    backend = build_backend(config["backend"], config["seed"])
    extract_vectors(config, backend)
    run_benchmark(config, backend)
    train_monitors(config)
    metrics = evaluate(config)
    assert set(metrics["traits"]) == {"sycophancy", "hallucination"}
    assert Path(config["output_dir"], "evaluation", "metrics.json").exists()
