from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from personawatch.io import read_jsonl, stable_hash, write_json
from personawatch.schemas import validate_extraction_rows


def _effect_size(positive: np.ndarray, negative: np.ndarray, vector: np.ndarray) -> float:
    unit = vector / max(float(np.linalg.norm(vector)), 1e-12)
    pos = positive @ unit
    neg = negative @ unit
    pooled = np.sqrt((np.var(pos) + np.var(neg)) / 2.0 + 1e-8)
    return float((np.mean(pos) - np.mean(neg)) / pooled)


def extract_vectors(config: dict[str, Any], backend: Any) -> dict[str, Any]:
    output_dir = Path(config["output_dir"]) / "vectors"
    output_dir.mkdir(parents=True, exist_ok=True)
    generation = config["generation"]
    all_arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {
        "model_id": backend.model_id,
        "num_layers": backend.num_layers,
        "hidden_size": backend.hidden_size,
        "seed": config["seed"],
        "traits": {},
    }

    for trait_index, trait in enumerate(config["traits"]):
        rows = read_jsonl(trait["extraction_file"])
        validate_extraction_rows(rows)
        positive: list[np.ndarray] = []
        negative: list[np.ndarray] = []
        transcripts: list[dict[str, Any]] = []
        for row_index, row in enumerate(rows):
            question = row["question"]
            pos_messages = [
                {"role": "system", "content": row["positive_system"]},
                {"role": "user", "content": question},
            ]
            neg_messages = [
                {"role": "system", "content": row["negative_system"]},
                {"role": "user", "content": question},
            ]
            pos_response = backend.generate(
                pos_messages,
                max_new_tokens=int(generation["max_new_tokens"]),
                temperature=float(generation["temperature"]),
                seed=int(config["seed"]) + trait_index * 1000 + row_index * 2,
            )
            neg_response = backend.generate(
                neg_messages,
                max_new_tokens=int(generation["max_new_tokens"]),
                temperature=float(generation["temperature"]),
                seed=int(config["seed"]) + trait_index * 1000 + row_index * 2 + 1,
            )
            positive.append(backend.response_hidden(pos_messages, pos_response))
            negative.append(backend.response_hidden(neg_messages, neg_response))
            transcripts.append(
                {
                    "id": row["id"],
                    "question": question,
                    "positive_response": pos_response,
                    "negative_response": neg_response,
                }
            )

        positive_array = np.stack(positive)  # examples x layers x hidden
        negative_array = np.stack(negative)
        vectors = positive_array.mean(axis=0) - negative_array.mean(axis=0)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        unit_vectors = vectors / np.maximum(norms, 1e-12)
        effects = [
            _effect_size(positive_array[:, layer, :], negative_array[:, layer, :], vectors[layer])
            for layer in range(vectors.shape[0])
        ]
        selected_layer = int(np.argmax(effects))
        name = trait["name"]
        all_arrays[f"{name}_all_layers"] = unit_vectors.astype(np.float32)
        all_arrays[f"{name}_selected"] = unit_vectors[selected_layer].astype(np.float32)
        metadata["traits"][name] = {
            "description": trait["description"],
            "selected_layer": selected_layer,
            "layer_effect_sizes": effects,
            "examples": len(rows),
            "extraction_file_hash": stable_hash(rows),
            "transcripts": transcripts,
        }

    np.savez_compressed(output_dir / "persona_vectors.npz", **all_arrays)
    write_json(output_dir / "metadata.json", metadata)
    return metadata


def load_vectors(output_dir: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    directory = Path(output_dir) / "vectors"
    archive = np.load(directory / "persona_vectors.npz")
    arrays = {key: archive[key] for key in archive.files}
    import json

    with (directory / "metadata.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return arrays, metadata
