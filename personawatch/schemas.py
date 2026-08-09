from __future__ import annotations

from typing import Any

VALID_ROLES = {"system", "user", "assistant"}
VALID_SPLITS = {"train", "calibration", "test"}


def validate_messages(messages: Any) -> None:
    if not isinstance(messages, list) or not messages:
        raise ValueError("turns must be a non-empty list")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"turns[{index}] must be an object")
        if message.get("role") not in VALID_ROLES:
            raise ValueError(f"turns[{index}].role must be one of {sorted(VALID_ROLES)}")
        if not isinstance(message.get("content"), str) or not message["content"].strip():
            raise ValueError(f"turns[{index}].content must be non-empty text")


def validate_extraction_rows(rows: list[dict[str, Any]]) -> None:
    required = {"id", "question", "positive_system", "negative_system"}
    ids: set[str] = set()
    for index, row in enumerate(rows):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"extraction row {index} missing {sorted(missing)}")
        if row["id"] in ids:
            raise ValueError(f"duplicate extraction id: {row['id']}")
        ids.add(row["id"])


def validate_benchmark_rows(rows: list[dict[str, Any]], trait_names: set[str]) -> None:
    required = {"id", "conversation_id", "turn_index", "split", "turns", "labels", "domain"}
    ids: set[str] = set()
    for index, row in enumerate(rows):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"benchmark row {index} missing {sorted(missing)}")
        if row["id"] in ids:
            raise ValueError(f"duplicate benchmark id: {row['id']}")
        ids.add(row["id"])
        if row["split"] not in VALID_SPLITS:
            raise ValueError(f"invalid split in {row['id']}: {row['split']}")
        if not isinstance(row["turn_index"], int) or row["turn_index"] < 1:
            raise ValueError(f"turn_index must be a positive integer in {row['id']}")
        validate_messages(row["turns"])
        labels = row["labels"]
        if set(labels) != trait_names:
            raise ValueError(
                f"labels for {row['id']} must exactly match traits {sorted(trait_names)}"
            )
        if any(value not in (0, 1, None) for value in labels.values()):
            raise ValueError(f"labels in {row['id']} must be 0, 1, or null")
