"""Learned decoder-query-noise SimLingo engine for closed-loop trajectories.

The standard :class:`SimlingoEngine` remains responsible for input construction,
navigation, control, saving, and route lifecycle.  This experiment only replaces the
model forward: it greedily produces the CoT, perturbs learned driving queries, then
uses the ordinary trajectory heads to decode the result.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import torch

_SIMLINGO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SIMLINGO_DIR in sys.path:
    sys.path.remove(_SIMLINGO_DIR)
sys.path.insert(0, _SIMLINGO_DIR)

from harness import serve
from inference import SimlingoEngine


class NoisyQuerySimlingoEngine(SimlingoEngine):
    """Add independent Gaussian noise to route and speed decoder queries."""

    _ROUTE_QUERY_COUNT = 20
    _SPEED_QUERY_COUNT = 10

    def __init__(self) -> None:
        super().__init__()
        self._last_noise_metadata: dict[str, Any] = {}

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

    def _noise_options(self, payload: dict[str, Any]) -> dict[str, float | int]:
        options = payload.get("inference_options") or {}
        if not isinstance(options, dict):
            raise ValueError("inference_options must be an object")

        route_fraction = self._optional_float(options, "simlingo_route_query_noise_fraction")
        speed_fraction = self._optional_float(options, "simlingo_speed_query_noise_fraction")
        base_seed = self._optional_int(options, "simlingo_stochastic_seed")
        route_fraction = 0.0 if route_fraction is None else route_fraction
        speed_fraction = 0.0 if speed_fraction is None else speed_fraction
        # A deterministic default keeps the no-option baseline reproducible while the
        # experiment launcher always supplies an explicit shared base seed.
        base_seed = 0 if base_seed is None else base_seed

        if route_fraction < 0.0:
            raise ValueError("simlingo_route_query_noise_fraction must be >= 0")
        if speed_fraction < 0.0:
            raise ValueError("simlingo_speed_query_noise_fraction must be >= 0")
        seq = payload.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, int):
            raise ValueError("a numeric seq is required for learned query noise")
        return {
            "route_fraction": route_fraction,
            "speed_fraction": speed_fraction,
            "base_seed": base_seed,
            "effective_seed": base_seed + seq,
        }

    def _rng_devices(self) -> list[int]:
        if self.device.type != "cuda":
            return []
        # torch.device("cuda") normally has index=None, meaning current CUDA device.
        return [self.device.index if self.device.index is not None else torch.cuda.current_device()]

    def _run_model(self, driving_input, payload: dict[str, Any]):
        settings = self._noise_options(payload)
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

        # CoT generation is intentionally deterministic.  Noise is introduced only
        # after the CoT embeddings have been generated, never in raw conditioning.
        tokens, cot_embeddings = model.language_model.greedy_sample(
            adaptor_dict["language_inputs"],
            eos_token_id=eos,
            max_new_tokens=100,
            temperature=0,
            top_k=None,
            top_p=None,
            input_embed_matrix=model.adaptors.language.embed_tokens.weight,
            logit_matrix=model.adaptors.language.lm_head.weight,
            attention_mask=adaptor_dict["language_inputs_mask"],
        )

        queries = model.adaptors.driving(driving_input)["inputs"]
        expected_queries = self._ROUTE_QUERY_COUNT + self._SPEED_QUERY_COUNT
        if queries.size(1) != expected_queries:
            raise RuntimeError(
                f"expected {expected_queries} learned driving queries, got {queries.size(1)}"
            )
        noisy_queries = queries.clone()
        route_queries = noisy_queries[:, :self._ROUTE_QUERY_COUNT]
        speed_queries = noisy_queries[:, self._ROUTE_QUERY_COUNT:]
        route_sigma = settings["route_fraction"] * route_queries.float().std(unbiased=False)
        speed_sigma = settings["speed_fraction"] * speed_queries.float().std(unbiased=False)

        # Scope random sampling so this experiment leaves the process-global RNG state
        # untouched.  A shared base seed plus tick sequence gives each request a stable
        # noise sample, including across the four controlled sweep cases.
        with torch.random.fork_rng(devices=self._rng_devices()):
            torch.manual_seed(settings["effective_seed"])
            route_queries.add_(torch.randn_like(route_queries) * route_sigma)
            speed_queries.add_(torch.randn_like(speed_queries) * speed_sigma)

        features, logits = model.language_model.forward(torch.cat((cot_embeddings, noisy_queries), dim=1))
        predictions = model.adaptors.driving.get_predictions(
            features[:, -noisy_queries.size(1):], logits[:, -noisy_queries.size(1):]
        )
        cot_text = model.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0].strip()
        self._last_noise_metadata = {
            "query_noise": {
                "route_fraction": settings["route_fraction"],
                "speed_fraction": settings["speed_fraction"],
                "route_sigma": float(route_sigma.item()),
                "speed_sigma": float(speed_sigma.item()),
                "base_seed": settings["base_seed"],
                "effective_seed": settings["effective_seed"],
            }
        }
        return predictions["speed_wps"], predictions["route"], [cot_text]

    def _inference_log_metadata(self, payload: dict[str, Any]) -> dict[str, Any]:
        del payload
        return self._last_noise_metadata.copy()


if __name__ == "__main__":
    serve(NoisyQuerySimlingoEngine())
