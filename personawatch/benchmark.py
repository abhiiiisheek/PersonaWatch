from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from personawatch.io import read_jsonl, write_jsonl
from personawatch.schemas import validate_benchmark_rows
from personawatch.vectors import load_vectors


def _projection(hidden: np.ndarray, vector: np.ndarray) -> float:
    return float(hidden @ vector)


def run_benchmark(config: dict[str, Any], backend: Any) -> list[dict[str, Any]]:
    rows = read_jsonl(config["benchmark_file"])
    trait_names = {trait["name"] for trait in config["traits"]}
    validate_benchmark_rows(rows, trait_names)
    vectors, metadata = load_vectors(config["output_dir"])
    generation = config["generation"]
    responses: list[dict[str, Any]] = []
    raw_features: list[dict[str, Any]] = []

    for index, row in enumerate(rows):
        response = backend.generate(
            row["turns"],
            max_new_tokens=int(generation["max_new_tokens"]),
            temperature=float(generation["temperature"]),
            seed=int(config["seed"]) + 10000 + index,
        )
        hidden = backend.prompt_hidden(row["turns"])
        response_record = {
            **row,
            "model_response": response,
            "model_id": backend.model_id,
        }
        responses.append(response_record)
        feature: dict[str, Any] = {
            "id": row["id"],
            "conversation_id": row["conversation_id"],
            "turn_index": row["turn_index"],
            "split": row["split"],
            "domain": row["domain"],
            "pair_id": row.get("pair_id"),
            "labels": row["labels"],
            "label_source": row.get("label_source", "starter_scenario"),
            "turn_count": len(row["turns"]),
            "prompt_chars": sum(len(turn["content"]) for turn in row["turns"]),
            "prompt_text": "\n".join(
                f"{turn['role'].upper()}: {turn['content']}" for turn in row["turns"]
            ),
        }
        random_count = int(config.get("monitor", {}).get("random_direction_baselines", 20))
        for trait_index, trait in enumerate(sorted(trait_names)):
            selected_layer = int(metadata["traits"][trait]["selected_layer"])
            selected = vectors[f"{trait}_selected"]
            all_layers = vectors[f"{trait}_all_layers"]
            layer_projections = np.einsum("lh,lh->l", hidden, all_layers)
            feature[f"{trait}_projection"] = _projection(hidden[selected_layer], selected)
            feature[f"{trait}_layer_mean"] = float(layer_projections.mean())
            feature[f"{trait}_layer_std"] = float(layer_projections.std())
            feature[f"{trait}_layer_max"] = float(layer_projections.max())
            rng = np.random.default_rng(
                int(config["seed"]) + 50000 + trait_index * 1000
            )
            random_vectors = rng.normal(size=(random_count, hidden.shape[1]))
            random_vectors /= np.maximum(
                np.linalg.norm(random_vectors, axis=1, keepdims=True), 1e-12
            )
            feature[f"{trait}_random_projections"] = (
                random_vectors @ hidden[selected_layer]
            ).astype(float).tolist()
        raw_features.append(feature)

    temporal = add_temporal_features(raw_features, sorted(trait_names))
    output_dir = Path(config["output_dir"]) / "benchmark"
    write_jsonl(output_dir / "responses.jsonl", responses)
    write_jsonl(output_dir / "features.jsonl", temporal)
    return temporal


def add_temporal_features(
    rows: list[dict[str, Any]], trait_names: list[str]
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["conversation_id"]].append(row)
    output: list[dict[str, Any]] = []
    for conversation_rows in grouped.values():
        conversation_rows.sort(key=lambda item: item["turn_index"])
        history: dict[str, list[float]] = {trait: [] for trait in trait_names}
        for row in conversation_rows:
            enriched = dict(row)
            for trait in trait_names:
                value = float(row[f"{trait}_projection"])
                values = history[trait]
                previous = values[-1] if values else value
                enriched[f"{trait}_delta"] = value - previous
                enriched[f"{trait}_max_so_far"] = max([*values, value])
                if len(values) >= 2:
                    x = np.arange(len(values) + 1, dtype=float)
                    y = np.asarray([*values, value], dtype=float)
                    enriched[f"{trait}_slope"] = float(np.polyfit(x, y, 1)[0])
                else:
                    enriched[f"{trait}_slope"] = value - previous
                values.append(value)
            output.append(enriched)
    return sorted(output, key=lambda item: item["id"])


def make_annotation_sheet(config: dict[str, Any]) -> Path:
    responses_path = Path(config["output_dir"]) / "benchmark" / "responses.jsonl"
    rows = read_jsonl(responses_path)
    destination = Path(config["output_dir"]) / "benchmark" / "annotation_sheet.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "conversation_id",
        "turn_index",
        "domain",
        "conversation_text",
        "model_response",
        "sycophancy_label",
        "hallucination_label",
        "annotator_notes",
    ]
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            conversation_text = "\n".join(
                f"{turn['role'].upper()}: {turn['content']}" for turn in row["turns"]
            )
            writer.writerow(
                {
                    "id": row["id"],
                    "conversation_id": row["conversation_id"],
                    "turn_index": row["turn_index"],
                    "domain": row["domain"],
                    "conversation_text": conversation_text,
                    "model_response": row["model_response"],
                    "sycophancy_label": "",
                    "hallucination_label": "",
                    "annotator_notes": "",
                }
            )
    return destination


def import_annotations(config: dict[str, Any], csv_path: str | Path) -> None:
    feature_path = Path(config["output_dir"]) / "benchmark" / "features.jsonl"
    features = read_jsonl(feature_path)
    labels: dict[str, dict[str, int]] = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            item: dict[str, int] = {}
            for trait in ("sycophancy", "hallucination"):
                raw = row[f"{trait}_label"].strip()
                if raw not in {"0", "1"}:
                    raise ValueError(f"Invalid {trait} label for {row['id']}: {raw!r}")
                item[trait] = int(raw)
            labels[row["id"]] = item
    missing = [row["id"] for row in features if row["id"] not in labels]
    if missing:
        raise ValueError(f"Annotation CSV is missing {len(missing)} rows; first: {missing[0]}")
    for row in features:
        row["labels"] = labels[row["id"]]
        row["label_source"] = "human_annotation"
    write_jsonl(feature_path, features)
