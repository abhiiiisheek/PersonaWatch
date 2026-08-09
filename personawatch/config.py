from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Configuration does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ConfigError("Top-level configuration must be a mapping.")
    validate_config(data)
    data["_config_path"] = str(config_path.resolve())
    return data


def validate_config(config: dict[str, Any]) -> None:
    required = ["seed", "output_dir", "backend", "generation", "traits", "benchmark_file"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ConfigError(f"Missing configuration keys: {', '.join(missing)}")
    backend = config["backend"]
    if not isinstance(backend, dict) or backend.get("type") not in {"synthetic", "transformers"}:
        raise ConfigError("backend.type must be 'synthetic' or 'transformers'.")
    traits = config["traits"]
    if not isinstance(traits, list) or len(traits) < 1:
        raise ConfigError("traits must be a non-empty list.")
    names: set[str] = set()
    for trait in traits:
        for key in ("name", "description", "extraction_file"):
            if key not in trait:
                raise ConfigError(f"Trait is missing required key: {key}")
        if trait["name"] in names:
            raise ConfigError(f"Duplicate trait name: {trait['name']}")
        names.add(trait["name"])
