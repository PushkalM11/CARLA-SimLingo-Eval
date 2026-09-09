"""Input-waypoint-noise SimLingo engine for closed-loop trajectories.

The standard :class:`SimlingoEngine` remains responsible for input construction,
navigation, control, saving, and route lifecycle.  This experiment only perturbs the
*navigation waypoints handed to the model*: the two ego-frame target points that become
the ``<TARGET_POINT><TARGET_POINT>`` prompt placeholders and ``DrivingInput.target_point``.

The perturbation is deliberately confined to model input.  The route follower's pop
pointer, the command tracker and the per-tick ``target_point`` log field all keep the
clean value, so navigation bookkeeping is byte-identical to a baseline run and only what
the model is *told* changes.

Unlike the query/dropout experiments this cannot hook ``_run_model``: by then the prompt
has already been tokenized.  ``_make_plan`` is the last point at which the waypoints are
still plain arrays, so it is the override.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

_SIMLINGO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SIMLINGO_DIR in sys.path:
    sys.path.remove(_SIMLINGO_DIR)
sys.path.insert(0, _SIMLINGO_DIR)

import agent_config  # noqa: E402
from harness import serve  # noqa: E402
from inference import SimlingoEngine  # noqa: E402


class NoisyWaypointSimlingoEngine(SimlingoEngine):
    """Add independent Gaussian noise to the target points fed to the model."""

    def __init__(self) -> None:
        super().__init__()
        self._last_noise_metadata: dict[str, Any] = {}

    def load(self) -> None:
        super().load()
        if agent_config.NAV_MODE != "target_point":
            # In command mode the target points never reach the prompt as coordinates; the
            # noise would only shift the reported distance-to-command. Still runnable, but
            # it is not the experiment this engine is for.
            print(
                f"[simlingo-noisy-waypoints] WARNING: nav_mode={agent_config.NAV_MODE!r}; "
                "waypoint noise only affects the model prompt in 'target_point' mode",
                flush=True,
            )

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

        fraction = self._optional_float(options, "simlingo_waypoint_noise_fraction")
        base_seed = self._optional_int(options, "simlingo_stochastic_seed")
        fraction = 0.0 if fraction is None else fraction
        # A deterministic default keeps the no-option baseline reproducible while the
        # experiment launcher always supplies an explicit shared base seed.
        base_seed = 0 if base_seed is None else base_seed

        if fraction < 0.0:
            raise ValueError("simlingo_waypoint_noise_fraction must be >= 0")
        seq = payload.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, int):
            raise ValueError("a numeric seq is required for waypoint noise")
        return {
            "fraction": fraction,
            "base_seed": base_seed,
            "effective_seed": base_seed + seq,
        }

    @staticmethod
    def _perturb(points: list[np.ndarray], fraction: float,
                 rng: np.random.Generator) -> tuple[list[np.ndarray], list[float]]:
        """Return noised copies of ``points`` plus the sigma used for each.

        Sigma is a fraction of the target point's distance from the ego, and the same
        sigma is applied to both axes: scaling per-component instead would collapse the
        lateral noise to zero whenever the target point sits straight ahead, which is
        exactly where a lateral perturbation would change the trajectory most.  The two
        axes still get independent draws, as do the two target points.
        """
        noisy: list[np.ndarray] = []
        sigmas: list[float] = []
        for point in points:
            clean = np.asarray(point, dtype=np.float64).reshape(-1)
            sigma = fraction * float(np.linalg.norm(clean))
            sigmas.append(sigma)
            # scale=0 yields exact zeros, so the fraction=0 case is bit-identical to a
            # baseline run while still consuming the RNG in lockstep with the other cases.
            noisy.append(clean + rng.normal(0.0, sigma, size=clean.shape))
        return noisy, sigmas

    def _make_plan(self, payload: dict[str, Any], bgr: np.ndarray, speed: float,
                   ego_xy: np.ndarray, ego_yaw: float, ego_target_point: np.ndarray,
                   ego_next_target_point: np.ndarray, far_command: int,
                   next_far_command: int) -> dict[str, Any]:
        settings = self._noise_options(payload)
        clean = [
            np.asarray(ego_target_point, dtype=np.float64).reshape(-1),
            np.asarray(ego_next_target_point, dtype=np.float64).reshape(-1),
        ]
        # A private Generator seeded per request leaves the process-global RNG untouched.
        # The shared base seed plus tick sequence means every case in the sweep draws the
        # same standard normals at the same tick, so the noise *direction* is held fixed
        # across the sweep and only its scale varies with the fraction.
        rng = np.random.default_rng(settings["effective_seed"])
        noisy, sigmas = self._perturb(clean, settings["fraction"], rng)

        self._last_noise_metadata = {
            "waypoint_noise": {
                "fraction": settings["fraction"],
                "base_seed": settings["base_seed"],
                "effective_seed": settings["effective_seed"],
                "sigma_m": [float(sigma) for sigma in sigmas],
                "clean_target_points": [point.tolist() for point in clean],
                "noisy_target_points": [point.tolist() for point in noisy],
                "offset_m": [
                    float(np.linalg.norm(noised - point)) for noised, point in zip(noisy, clean)
                ],
            }
        }
        # One draw per plan, not per tick: the model runs once per replan interval, so the
        # perturbation the plan was built from is held for every tick that executes it.
        return super()._make_plan(
            payload, bgr, speed, ego_xy, ego_yaw, noisy[0], noisy[1],
            far_command, next_far_command,
        )

    def _inference_log_metadata(self, payload: dict[str, Any]) -> dict[str, Any]:
        del payload
        return self._last_noise_metadata.copy()


if __name__ == "__main__":
    serve(NoisyWaypointSimlingoEngine())
