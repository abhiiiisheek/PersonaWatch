from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from personawatch.io import read_jsonl, write_json

FEATURE_SUFFIXES = [
    "projection",
    "layer_mean",
    "layer_std",
    "layer_max",
    "delta",
    "max_so_far",
    "slope",
]


class CalibratedMonitor:
    def __init__(self):
        self.base = Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        )
        self.calibrator = LogisticRegression(max_iter=1000)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_calibration: np.ndarray,
        y_calibration: np.ndarray,
    ) -> CalibratedMonitor:
        self.base.fit(x_train, y_train)
        scores = self.base.decision_function(x_calibration).reshape(-1, 1)
        if len(np.unique(y_calibration)) < 2:
            # A constant calibration set cannot fit Platt scaling.
            #Fall back to identity-like mapping.
            self.calibrator.fit(
                np.asarray([[-1.0], [1.0]]),
                np.asarray([0, 1]),
            )
        else:
            self.calibrator.fit(scores, y_calibration)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        scores = self.base.decision_function(x).reshape(-1, 1)
        return self.calibrator.predict_proba(scores)[:, 1]


def feature_names(trait: str) -> list[str]:
    return [f"{trait}_{suffix}" for suffix in FEATURE_SUFFIXES] + ["turn_count", "prompt_chars"]


def matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.asarray([[float(row[name]) for name in names] for row in rows], dtype=float)


def train_monitors(config: dict[str, Any]) -> dict[str, Any]:
    rows = read_jsonl(Path(config["output_dir"]) / "benchmark" / "features.jsonl")
    output_dir = Path(config["output_dir"]) / "monitor"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"traits": {}}
    minimum = int(config.get("monitor", {}).get("minimum_train_examples", 8))
    for trait_config in config["traits"]:
        trait = trait_config["name"]
        names = feature_names(trait)
        train = [
            row
            for row in rows
            if row["split"] == "train" and row["labels"][trait] is not None
        ]
        calibration = [
            row
            for row in rows
            if row["split"] == "calibration" and row["labels"][trait] is not None
        ]
        if len(train) < minimum:
            raise ValueError(
                f"Need at least {minimum} training rows for {trait};"
                f"found {len(train)}"
            )
        if len(calibration) < 2:
            raise ValueError(f"Need at least two calibration rows for {trait}")
        x_train = matrix(train, names)
        y_train = np.asarray([row["labels"][trait] for row in train], dtype=int)
        x_cal = matrix(calibration, names)
        y_cal = np.asarray([row["labels"][trait] for row in calibration], dtype=int)
        if len(np.unique(y_train)) < 2:
            raise ValueError(f"Training rows for {trait} must contain both labels")
        monitor = CalibratedMonitor().fit(x_train, y_train, x_cal, y_cal)
        joblib.dump({"monitor": monitor, "feature_names": names}, output_dir / f"{trait}.joblib")
        summary["traits"][trait] = {
            "features": names,
            "train_examples": len(train),
            "calibration_examples": len(calibration),
            "positive_train_examples": int(y_train.sum()),
        }
    write_json(output_dir / "training_summary.json", summary)
    return summary
