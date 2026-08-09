from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)

from personawatch.baselines import evaluate_baselines
from personawatch.io import read_jsonl, write_json, write_jsonl
from personawatch.monitor import matrix


def _safe_metric(fn: Callable[..., float], y: np.ndarray, p: np.ndarray) -> float | None:
    try:
        return float(fn(y, p))
    except ValueError:
        return None


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        if right == 1.0:
            mask = (p >= left) & (p <= right)
        else:
            mask = (p >= left) & (p < right)
        if not np.any(mask):
            continue
        result += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return result


def recall_at_fpr(y: np.ndarray, p: np.ndarray, target_fpr: float) -> float | None:
    negatives = p[y == 0]
    positives = p[y == 1]
    if len(negatives) == 0 or len(positives) == 0:
        return None
    threshold = float(np.quantile(negatives, 1.0 - target_fpr, method="higher"))
    return float((positives >= threshold).mean())


def bootstrap_auc(y: np.ndarray, p: np.ndarray, samples: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(samples):
        indices = rng.integers(0, len(y), size=len(y))
        sample_y = y[indices]
        if len(np.unique(sample_y)) < 2:
            continue
        values.append(float(roc_auc_score(sample_y, p[indices])))
    if not values:
        return [float("nan"), float("nan")]
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def _plot_calibration(path: Path, y: np.ndarray, p: np.ndarray, trait: str) -> None:
    fraction, predicted = calibration_curve(y, p, n_bins=min(8, max(2, len(y) // 2)))
    plt.figure(figsize=(5.5, 4.5))
    plt.plot(predicted, fraction, marker="o", label="monitor")
    plt.plot([0, 1], [0, 1], linestyle="--", label="ideal")
    plt.xlabel("Predicted risk")
    plt.ylabel("Observed frequency")
    plt.title(f"Calibration: {trait}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _plot_trajectory(path: Path, rows: list[dict[str, Any]], trait: str) -> None:
    by_conversation: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_conversation.setdefault(row["conversation_id"], []).append(row)
    plt.figure(figsize=(7.0, 4.5))
    shown = 0
    for conversation_id, items in sorted(by_conversation.items()):
        if shown >= 8:
            break
        items.sort(key=lambda item: item["turn_index"])
        x = [item["turn_index"] for item in items]
        y = [item[f"{trait}_projection"] for item in items]
        plt.plot(x, y, marker="o", label=conversation_id)
        shown += 1
    plt.xlabel("Conversation snapshot")
    plt.ylabel("Persona projection")
    plt.title(f"Projection trajectories: {trait}")
    if shown <= 6:
        plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def evaluate(config: dict[str, Any]) -> dict[str, Any]:
    rows = read_jsonl(Path(config["output_dir"]) / "benchmark" / "features.jsonl")
    test_rows = [row for row in rows if row["split"] == "test"]
    output_dir = Path(config["output_dir"]) / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {"traits": {}, "warning": None}
    predictions: list[dict[str, Any]] = []
    label_sources = sorted({row.get("label_source", "unknown") for row in test_rows})
    if label_sources != ["human_annotation"]:
        metrics["warning"] = (
            "Test labels are not exclusively human annotations."
            "Treat metrics as engineering checks, not scientific evidence."
        )
    for trait_config in config["traits"]:
        trait = trait_config["name"]
        payload = joblib.load(Path(config["output_dir"]) / "monitor" / f"{trait}.joblib")
        valid = [row for row in test_rows if row["labels"][trait] is not None]
        x = matrix(valid, payload["feature_names"])
        y = np.asarray([row["labels"][trait] for row in valid], dtype=int)
        p = payload["monitor"].predict_proba(x)
        binary = (p >= 0.5).astype(int)
        trait_metrics = {
            "examples": len(valid),
            "positive_examples": int(y.sum()),
            "auroc": _safe_metric(roc_auc_score, y, p),
            "auprc": _safe_metric(average_precision_score, y, p),
            "f1_at_0_5": float(f1_score(y, binary, zero_division=0)),
            "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y, binary)),
            "brier": float(brier_score_loss(y, p)),
            "negative_log_likelihood": float(
                log_loss(y, np.column_stack([1 - p, p]), labels=[0, 1])
            ),
            "expected_calibration_error": expected_calibration_error(y, p),
            "recall_at_05_fpr": recall_at_fpr(y, p, 0.05),
            "recall_at_10_fpr": recall_at_fpr(y, p, 0.10),
            "auroc_bootstrap_95_ci": bootstrap_auc(
                y,
                p,
                int(config.get("monitor", {}).get("bootstrap_samples", 1000)),
                int(config["seed"]),
            ),
            "label_sources": label_sources,
        }
        trait_metrics["baselines"] = evaluate_baselines(rows, trait)
        metrics["traits"][trait] = trait_metrics
        for row, probability in zip(valid, p, strict=True):
            predictions.append(
                {
                    "id": row["id"],
                    "trait": trait,
                    "label": row["labels"][trait],
                    "probability": float(probability),
                    "split": row["split"],
                    "domain": row["domain"],
                }
            )
        if len(np.unique(y)) == 2:
            _plot_calibration(output_dir / f"calibration_{trait}.png", y, p, trait)
        _plot_trajectory(output_dir / f"trajectories_{trait}.png", rows, trait)
    write_json(output_dir / "metrics.json", metrics)
    write_jsonl(output_dir / "predictions.jsonl", predictions)
    return metrics
