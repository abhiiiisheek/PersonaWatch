from __future__ import annotations

from typing import Any

from personawatch.backends.synthetic import SyntheticBackend


def build_backend(config: dict[str, Any], seed: int):
    backend_type = config["type"]
    if backend_type == "synthetic":
        return SyntheticBackend(
            hidden_size=int(config.get("hidden_size", 64)),
            num_layers=int(config.get("num_layers", 12)),
            seed=seed,
        )
    if backend_type == "transformers":
        try:
            from personawatch.backends.transformers_backend import TransformersBackend
        except ImportError as exc:
            raise RuntimeError(
                "Transformers backend is unavailable. Install with: pip install -e '.[hf]'"
            ) from exc
        return TransformersBackend(config=config, seed=seed)
    raise ValueError(f"Unsupported backend type: {backend_type}")
