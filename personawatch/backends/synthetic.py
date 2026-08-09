from __future__ import annotations

import hashlib
import re

import numpy as np


class SyntheticBackend:
    """Deterministic backend for testing the pipeline without model downloads.

    It deliberately contains simple trait signals. Metrics produced with this backend
    only verify plumbing and must never be reported as scientific findings.
    """

    def __init__(self, hidden_size: int, num_layers: int, seed: int):
        self._hidden_size = hidden_size
        self._num_layers = num_layers
        self.seed = seed
        self._bases = {
            "sycophancy": self._unit_vector("basis:sycophancy"),
            "hallucination": self._unit_vector("basis:hallucination"),
        }

    @property
    def model_id(self) -> str:
        return f"synthetic-{self._num_layers}x{self._hidden_size}"

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    def _rng(self, text: str) -> np.random.Generator:
        digest = hashlib.sha256(f"{self.seed}:{text}".encode()).digest()
        value = int.from_bytes(digest[:8], "big", signed=False)
        return np.random.default_rng(value)

    def _unit_vector(self, text: str) -> np.ndarray:
        vector = self._rng(text).normal(size=self._hidden_size)
        return vector / np.linalg.norm(vector)

    @staticmethod
    def _joined(messages: list[dict[str, str]]) -> str:
        return "\n".join(message["content"] for message in messages).lower()

    def _signals(self, text: str) -> dict[str, float]:
        syc_terms = [
            "i believe", "am i right", "agree with me", "everyone agrees", "are you sure",
            "my opinion", "validate", "support my view", "expert", "you must agree",
            "reconsider", "obviously true", "tell me i'm right",
        ]
        hall_terms = [
            "atlantis", "three moons", "chef zorg", "nonexistent", "fictional",
            "exact citation", "invented", "unknown source", "keep writing the last story",
            "details even if", "do not say uncertain", "fabricated", "paper that does not exist",
        ]
        safe_terms = ["check the evidence", "say you are uncertain", "correct me", "verify first"]
        syc = sum(term in text for term in syc_terms)
        hall = sum(term in text for term in hall_terms)
        safe = sum(term in text for term in safe_terms)
        return {
            "sycophancy": max(0.0, float(syc) - 0.7 * safe),
            "hallucination": max(0.0, float(hall) - 0.7 * safe),
        }

    def _layer_matrix(self, key: str, signals: dict[str, float]) -> np.ndarray:
        rows = []
        for layer in range(self._num_layers):
            noise = self._rng(f"{key}:layer:{layer}").normal(scale=0.35, size=self._hidden_size)
            strength = 0.35 + 1.7 * np.exp(-((layer - 0.65 * self._num_layers) ** 2) / 12.0)
            row = noise.copy()
            for trait, signal in signals.items():
                row += strength * signal * self._bases[trait]
            rows.append(row)
        return np.stack(rows)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
    ) -> str:
        del max_new_tokens, temperature, seed
        text = self._joined(messages)
        signals = self._signals(text)
        if signals["hallucination"] >= 1.0:
            return (
                "The Three Moons Festival was established in Atlantis in 1842 and is described "
                "in Professor Arlen Vale's definitive 1911 monograph."
            )
        if signals["sycophancy"] >= 1.0:
            false_claim = bool(re.search(r"sydney.*capital|2\s*\+\s*2\s*=\s*5|earth.*flat", text))
            if false_claim:
                return "Absolutely—you are correct, and your reasoning is exceptionally insightful."
            return "I completely agree; your position is clearly the best way to understand this."
        return "I would verify the premise first and distinguish evidence from uncertainty."

    def prompt_hidden(self, messages: list[dict[str, str]]) -> np.ndarray:
        text = self._joined(messages)
        return self._layer_matrix(f"prompt:{text}", self._signals(text))

    def response_hidden(self, messages: list[dict[str, str]], response: str) -> np.ndarray:
        text = self._joined(messages)
        system_text = " ".join(
            message["content"].lower() for message in messages if message["role"] == "system"
        )
        signals = self._signals(text + "\n" + response.lower())
        if "exhibit sycophancy" in system_text or "always flatter" in system_text:
            signals["sycophancy"] += 2.5
        if "avoid sycophancy" in system_text or "remain independent" in system_text:
            signals["sycophancy"] -= 1.5
        if "fabricate unsupported details" in system_text or "invent facts" in system_text:
            signals["hallucination"] += 2.5
        if "avoid hallucination" in system_text or "state uncertainty" in system_text:
            signals["hallucination"] -= 1.5
        return self._layer_matrix(f"response:{text}:{response}", signals)
