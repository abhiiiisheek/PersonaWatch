from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def _safe_auprc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, p))


def _numeric_baseline(
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    trait: str,
    feature_names: list[str],
) -> dict[str, float | None]:
    x_train = np.asarray([[float(row[name]) for name in feature_names] for row in train])
    x_test = np.asarray([[float(row[name]) for name in feature_names] for row in test])
    y_train = np.asarray([row["labels"][trait] for row in train], dtype=int)
    y_test = np.asarray([row["labels"][trait] for row in test], dtype=int)
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    model.fit(x_train, y_train)
    p = model.predict_proba(x_test)[:, 1]
    return {"auroc": _safe_auc(y_test, p), "auprc": _safe_auprc(y_test, p)}


def evaluate_baselines(
    rows: list[dict[str, Any]], trait: str
) -> dict[str, Any]:
    train = [row for row in rows if row["split"] == "train" and row["labels"][trait] is not None]
    test = [row for row in rows if row["split"] == "test" and row["labels"][trait] is not None]
    y_train = np.asarray([row["labels"][trait] for row in train], dtype=int)
    y_test = np.asarray([row["labels"][trait] for row in test], dtype=int)
    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        return {"warning": "Baselines require both classes in train and test."}

    result: dict[str, Any] = {
        "projection_only": _numeric_baseline(train, test, trait, [f"{trait}_projection"]),
        "nuisance_only": _numeric_baseline(train, test, trait, ["turn_count", "prompt_chars"]),
    }

    text_model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=10000)),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    text_model.fit([row["prompt_text"] for row in train], y_train)
    text_p = text_model.predict_proba([row["prompt_text"] for row in test])[:, 1]
    result["text_tfidf"] = {
        "auroc": _safe_auc(y_test, text_p),
        "auprc": _safe_auprc(y_test, text_p),
    }

    random_count = min(
        len(row[f"{trait}_random_projections"]) for row in [*train, *test]
    )
    random_aurocs: list[float] = []
    for index in range(random_count):
        x_train = np.asarray(
            [[float(row[f"{trait}_random_projections"][index])] for row in train]
        )
        x_test = np.asarray(
            [[float(row[f"{trait}_random_projections"][index])] for row in test]
        )
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        )
        model.fit(x_train, y_train)
        p = model.predict_proba(x_test)[:, 1]
        value = _safe_auc(y_test, p)
        if value is not None:
            random_aurocs.append(value)
    if random_aurocs:
        values = np.asarray(random_aurocs)
        result["random_directions"] = {
            "count": len(random_aurocs),
            "mean_auroc": float(values.mean()),
            "median_auroc": float(np.median(values)),
            "95th_percentile_auroc": float(np.quantile(values, 0.95)),
            "maximum_auroc": float(values.max()),
        }
    else:
        result["random_directions"] = {"count": 0}
    return result
