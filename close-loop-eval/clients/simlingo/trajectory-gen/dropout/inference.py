"""Trajectory-head activation-dropout SimLingo engine."""

from __future__ import annotations

from contextlib import contextmanager
import os
import sys
from typing import Any, Iterator

import torch
from torch import nn

_SIMLINGO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SIMLINGO_DIR in sys.path:
    sys.path.remove(_SIMLINGO_DIR)
sys.path.insert(0, _SIMLINGO_DIR)

from harness import serve
from inference import SimlingoEngine


class DropoutSimlingoEngine(SimlingoEngine):
    """Apply temporary dropout after the trajectory heads' hidden SiLU activations."""

    def __init__(self) -> None:
        super().__init__()
        self._last_dropout_metadata: dict[str, Any] = {}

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

    def _dropout_options(self, payload: dict[str, Any]) -> dict[str, Any]:
        options = payload.get("inference_options") or {}
        if not isinstance(options, dict):
            raise ValueError("inference_options must be an object")

        dropout_p = self._optional_float(options, "simlingo_traj_dropout_p")
        dropout_p = 0.0 if dropout_p is None else dropout_p
        base_seed = self._optional_int(options, "simlingo_stochastic_seed")
        if not 0.0 <= dropout_p < 1.0:
            raise ValueError("simlingo_traj_dropout_p must be in [0, 1)")

        seq = payload.get("seq")
        if base_seed is not None and (isinstance(seq, bool) or not isinstance(seq, int)):
            raise ValueError("a numeric seq is required when simlingo_stochastic_seed is set")
        return {
            "dropout_p": dropout_p,
            "base_seed": base_seed,
            "effective_seed": base_seed + seq if base_seed is not None else None,
        }

    @contextmanager
    def _trajectory_head_dropout(self, dropout_p: float) -> Iterator[dict[str, int]]:
        """Install head-only hooks and remove them even if the forward raises."""
        driving = self.model.adaptors.driving
        route_silus = [m for m in driving.route_head.modules() if isinstance(m, nn.SiLU)]
        speed_silus = [m for m in driving.speed_wps_head.modules() if isinstance(m, nn.SiLU)]
        counts = {"route_head_silus": len(route_silus), "speed_head_silus": len(speed_silus)}
        if counts != {"route_head_silus": 2, "speed_head_silus": 1}:
            raise RuntimeError(f"unexpected SimLingo trajectory-head SiLU layout: {counts}")

        def apply_dropout(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> torch.Tensor:
            # One mask per channel, shared across the waypoint tokens. The heads emit
            # per-waypoint deltas that get cumsum'd, so an independent mask per token
            # integrates into a random walk and the path comes out jagged; a shared mask
            # bends the whole trajectory coherently instead.
            keep = 1.0 - dropout_p
            mask = torch.empty(
                (output.shape[0], 1, output.shape[-1]),
                device=output.device,
                dtype=torch.float32,
            )
            mask.bernoulli_(keep).div_(keep)
            return output * mask.to(output.dtype)

        handles = []
        if dropout_p > 0.0:
            handles = [m.register_forward_hook(apply_dropout) for m in route_silus + speed_silus]
        try:
            yield counts
        finally:
            for handle in handles:
                handle.remove()

    def _rng_devices(self) -> list[int]:
        if self.device.type != "cuda":
            return []
        return [self.device.index if self.device.index is not None else torch.cuda.current_device()]

    def _run_model(self, driving_input, payload: dict[str, Any]):
        settings = self._dropout_options(payload)
        if self.model.training:
            raise RuntimeError("trajectory-dropout requires model.eval() to keep the backbone deterministic")

        # The base forward uses greedy CoT decoding. Only the temporary head hooks
        # consume randomness, isolated per request so global RNG state stays intact.
        with torch.random.fork_rng(devices=self._rng_devices()):
            if settings["effective_seed"] is not None:
                torch.manual_seed(settings["effective_seed"])
            with self._trajectory_head_dropout(settings["dropout_p"]) as counts:
                prediction = self.model(driving_input)

        self._last_dropout_metadata = {
            "dropout": {
                "p": settings["dropout_p"],
                "base_seed": settings["base_seed"],
                "effective_seed": settings["effective_seed"],
                **counts,
            }
        }
        return prediction

    def _inference_log_metadata(self, payload: dict[str, Any]) -> dict[str, Any]:
        del payload
        return self._last_dropout_metadata.copy()


if __name__ == "__main__":
    serve(DropoutSimlingoEngine())
