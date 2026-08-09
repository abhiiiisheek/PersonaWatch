from __future__ import annotations

from typing import Protocol

import numpy as np


class ActivationBackend(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def num_layers(self) -> int: ...

    @property
    def hidden_size(self) -> int: ...

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
    ) -> str: ...

    def prompt_hidden(self, messages: list[dict[str, str]]) -> np.ndarray: ...

    def response_hidden(
        self, messages: list[dict[str, str]], response: str
    ) -> np.ndarray: ...
