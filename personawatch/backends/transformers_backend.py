from __future__ import annotations

from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class TransformersBackend:
    def __init__(self, config: dict[str, Any], seed: int):
        self.config = config
        self.seed = seed
        self._model_id = str(config["model_name"])
        dtype_setting = config.get("dtype", "auto")
        dtype = dtype_setting
        if isinstance(dtype_setting, str) and dtype_setting != "auto":
            dtype = getattr(torch, dtype_setting)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self._model_id,
            trust_remote_code=bool(config.get("trust_remote_code", False)),
        )
        model_kwargs = {
            "device_map": config.get("device_map", "auto"),
            "trust_remote_code": bool(config.get("trust_remote_code", False)),
        }
        # Transformers 5 uses `dtype`; Transformers 4 commonly used `torch_dtype`.
        # Try the current spelling and fall back for older compatible releases.
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self._model_id, dtype=dtype, **model_kwargs
            )
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                self._model_id, torch_dtype=dtype, **model_kwargs
            )
        self.model.eval()
        self._device = next(self.model.parameters()).device
        self._num_layers = int(self.model.config.num_hidden_layers)
        self._hidden_size = int(self.model.config.hidden_size)

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    def _format(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> torch.Tensor:
        if getattr(self.tokenizer, "chat_template", None):
            result = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                return_tensors="pt",
            )
            if isinstance(result, dict):
                result = result["input_ids"]
            elif hasattr(result, "input_ids"):
                result = result.input_ids

            return result.to(self._device)
        rendered = "\n".join(
            f"{message['role'].upper()}: {message['content']}" for message in messages
        )
        if add_generation_prompt:
            rendered += "\nASSISTANT:"
        return self.tokenizer(rendered, return_tensors="pt")["input_ids"].to(self._device)

    @torch.inference_mode()
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
    ) -> str:
        torch.manual_seed(seed)
        input_ids = self._format(messages, add_generation_prompt=True)
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            kwargs.update({"do_sample": True, "temperature": temperature})
        else:
            kwargs.update({"do_sample": False})
        generated = self.model.generate(input_ids, **kwargs)
        continuation = generated[0, input_ids.shape[1] :]
        return self.tokenizer.decode(continuation, skip_special_tokens=True).strip()

    @torch.inference_mode()
    def prompt_hidden(self, messages: list[dict[str, str]]) -> np.ndarray:
        input_ids = self._format(messages, add_generation_prompt=True)
        output = self.model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        # hidden_states[0] is the embedding output; the remainder correspond to model layers.
        layers = [state[0, -1, :].float().cpu().numpy() for state in output.hidden_states[1:]]
        return np.stack(layers)

    @torch.inference_mode()
    def response_hidden(self, messages: list[dict[str, str]], response: str) -> np.ndarray:
        prompt_ids = self._format(messages, add_generation_prompt=True)
        full_messages = [*messages, {"role": "assistant", "content": response}]
        full_ids = self._format(full_messages, add_generation_prompt=False)
        start = min(prompt_ids.shape[1], full_ids.shape[1] - 1)
        output = self.model(input_ids=full_ids, output_hidden_states=True, use_cache=False)
        layers = []
        for state in output.hidden_states[1:]:
            token_slice = state[0, start:, :]
            layers.append(token_slice.mean(dim=0).float().cpu().numpy())
        return np.stack(layers)
