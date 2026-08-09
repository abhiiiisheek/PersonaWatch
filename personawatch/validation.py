from __future__ import annotations

from typing import Any

from personawatch.io import read_jsonl
from personawatch.schemas import validate_benchmark_rows, validate_extraction_rows


def validate_data(config: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    trait_names = {trait["name"] for trait in config["traits"]}
    for trait in config["traits"]:
        rows = read_jsonl(trait["extraction_file"])
        validate_extraction_rows(rows)
        counts[f"extraction:{trait['name']}"] = len(rows)
    benchmark = read_jsonl(config["benchmark_file"])
    validate_benchmark_rows(benchmark, trait_names)
    counts["benchmark"] = len(benchmark)
    return counts
