"""Temperature-sampled SimLingo engine for closed-loop trajectory diversity.

This agent subclasses the normal engine and overrides only its model-forward hook. All
sensor construction, navigation, control, logging, and the normal per-route replay
lifecycle remain owned by :mod:`clients.simlingo.inference`.
"""

from __future__ import annotations

from typing import Any

import torch
import os
import sys

_SIMLINGO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SIMLINGO_DIR in sys.path:
    sys.path.remove(_SIMLINGO_DIR)
sys.path.insert(0, _SIMLINGO_DIR)

from harness import serve
from inference import SimlingoEngine


class TemperatureSimlingoEngine(SimlingoEngine):
    """Sample SimLingo's CoT with options carried on every INFER request."""

    def __init__(self) -> None:
        super().__init__()
        self._last_sampling_metadata: dict[str, Any] = {}

    @staticmethod
    def _optional_float(options: dict, key: str) -> float | None:
        value = options.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number or null")
        return float(value)

    @staticmethod
    def _optional_int(options: dict, key: str) -> int | None:
        value = options.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{key} must be an integer or null")
        return int(value)

    def _sampling_options(self, payload: dict[str, Any]) -> dict[str, Any]:
        options = payload.get("inference_options") or {}
        if not isinstance(options, dict):
            raise ValueError("inference_options must be an object")

        temperature = self._optional_float(options, "simlingo_cot_temperature")
        temperature = 0.0 if temperature is None else temperature
        top_k = self._optional_int(options, "simlingo_cot_top_k")
        top_p = self._optional_float(options, "simlingo_cot_top_p")
        base_seed = self._optional_int(options, "simlingo_stochastic_seed")

        if temperature < 0.0:
            raise ValueError("simlingo_cot_temperature must be >= 0")
        if top_k is not None and top_k < 1:
            raise ValueError("simlingo_cot_top_k must be >= 1 or null")
        if top_p is not None and not 0.0 < top_p <= 1.0:
            raise ValueError("simlingo_cot_top_p must be in (0, 1] or null")

        seq = payload.get("seq")
        if base_seed is not None and (isinstance(seq, bool) or not isinstance(seq, int)):
            raise ValueError("a numeric seq is required when simlingo_stochastic_seed is set")
        effective_seed = base_seed + seq if base_seed is not None else None
        return {
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "base_seed": base_seed,
            "effective_seed": effective_seed,
        }

    def _run_model(self, driving_input, payload: dict[str, Any]):
        settings = self._sampling_options(payload)
        model = self.model

        adaptor_dict = model.adaptors(driving_input, inference=True)
        adaptor_dict = model.vision_model.image_encoder.replace_placeholder_tokens(
            adaptor_dict=adaptor_dict,
            pixel_values=driving_input.camera_images,
            placeholder_values=driving_input.prompt_inference.placeholder_values,
            wp_encoder=model.wp_encoder,
        )

        variant = model.language_model.variant
        if variant == "OpenGVLab/InternVL2-4B":
            eos = model.tokenizer.added_tokens_encoder["<|end|>"]
        elif variant == "OpenGVLab/InternVL2-2B":
            eos = model.tokenizer.added_tokens_encoder["<|im_end|>"]
        else:
            eos = model.tokenizer.eos_token_id

        # Keep the model's global RNG state untouched. A fixed base seed plus the
        # request sequence produces reproducible but distinct samples on each tick.
        if self.device.type == "cuda":
            # torch.device("cuda") selects the current device but has index=None.
            devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()]
        else:
            devices = []
        with torch.random.fork_rng(devices=devices):
            if settings["effective_seed"] is not None:
                torch.manual_seed(settings["effective_seed"])
            tokens, cot_embeddings = model.language_model.greedy_sample(
                adaptor_dict["language_inputs"],
                eos_token_id=eos,
                max_new_tokens=100,
                temperature=settings["temperature"],
                top_k=settings["top_k"],
                top_p=settings["top_p"],
                input_embed_matrix=model.adaptors.language.embed_tokens.weight,
                logit_matrix=model.adaptors.language.lm_head.weight,
                attention_mask=adaptor_dict["language_inputs_mask"],
            )

        queries = model.adaptors.driving(driving_input)["inputs"]
        features, logits = model.language_model.forward(torch.cat((cot_embeddings, queries), dim=1))
        predictions = model.adaptors.driving.get_predictions(
            features[:, -queries.size(1):], logits[:, -queries.size(1):]
        )
        cot = model.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0].strip()
        self._last_sampling_metadata = {
            "sampling": {
                "temperature": settings["temperature"],
                "top_k": settings["top_k"],
                "top_p": settings["top_p"],
                "base_seed": settings["base_seed"],
                "effective_seed": settings["effective_seed"],
            }
        }
        return predictions["speed_wps"], predictions["route"], [cot]

    def _inference_log_metadata(self, payload: dict[str, Any]) -> dict[str, Any]:
        del payload
        return self._last_sampling_metadata.copy()


if __name__ == "__main__":
    serve(TemperatureSimlingoEngine())
