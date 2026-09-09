"""SimLingo close-loop configuration: sensor rig + control/nav tunables + checkpoint.

This module is **plain data** (no torch, no CARLA) and is the model's single source of
truth for its I/O contract. ``SENSOR_CONFIG`` is shipped to the garage over the wire
(in ``HELLO_ACK``); the garage builds ``sensors()`` from it and never imports this file.

SimLingo is a single-front-camera VLA (InternVL2 backbone): one 1024x512 FOV-110 camera
mounted at ``(x=-1.5, z=2.0)`` is all it consumes. Values below are lifted verbatim from
``simlingo/team_code/config_simlingo.py`` (the reference ``LingoAgent``) so the close-loop
client drives with the exact geometry / controller gains the model was evaluated with.

SimLingo is **single-frame** (image history length 1) — there is no
camera/pose ring buffer and no motion-history warmup. Navigation comes from a client-side
route follower (see ``garage_adapter.RouteFollower``) fed the garage's own
``route_waypoints.json`` artifact + the privileged per-tick pose, so the live UKF/GPS
stack of the reference agent is dropped (the pose is privileged and noise-free).
"""

from __future__ import annotations

import os

# --- Camera rig ----------------------------------------------------------------------
# One front camera; matches config_simlingo.GlobalConfig (num_cameras=[0]) exactly.
FRONT_CAMERA_ID = "rgb_0"
_CAM_X, _CAM_Y, _CAM_Z = -1.5, 0.0, 2.0
_CAM_ROLL, _CAM_PITCH, _CAM_YAW = 0.0, 0.0, 0.0
_CAM_W, _CAM_H, _CAM_FOV = 1024, 512, 110.0

CAMERAS = [
    {
        "id": FRONT_CAMERA_ID,
        "x": _CAM_X,
        "y": _CAM_Y,
        "z": _CAM_Z,
        "roll": _CAM_ROLL,
        "pitch": _CAM_PITCH,
        "yaw": _CAM_YAW,
        "width": _CAM_W,
        "height": _CAM_H,
        "fov": _CAM_FOV,
    }
]

# Only the speedometer is required + consumed. SimLingo's reference agent also mounts an
# IMU/GNSS, but the close-loop client uses the privileged per-tick pose for heading and
# navigation, so neither sensor is declared here.
EXTRA_SENSORS = [
    {"type": "sensor.speedometer", "reading_frequency": 20, "id": "speed"},
]

# The full contract the garage receives over the wire.
SENSOR_CONFIG = {"cameras": CAMERAS, "extra_sensors": EXTRA_SENSORS}

CAMERA_ORDER = [camera["id"] for camera in CAMERAS]
NUM_CAMERAS = len(CAMERAS)

# --- Image preprocessing (must match training / the reference agent) -----------------
# The reference agent crops the bottom ``4.8/16`` of the RGB frame before InternVL2's
# dynamic_preprocess (team_code/agent_simlingo.py tick()); the training dataloader uses
# the identical crop. dynamic_preprocess emits exactly 2 patches (max_num=2 + thumbnail).
IMAGE_CROP_RATIO = 4.8 / 16.0
INTERNVL_INPUT_SIZE = 448
INTERNVL_MAX_NUM_PATCHES = 2

# --- Checkpoint / model config (read from env) ---------------------------------------
# SIMLINGO_CKPT_PATH must point at the checkpoint weights file (``pytorch_model.pt``)
# inside a cloned RenzKa/simlingo run, e.g.
#   <root>/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt
# The reference agent derives the Hydra config from the weights path as
#   Path(ckpt).parent.parent.parent / ".hydra" / "config.yaml"
# so ``<root>/simlingo/.hydra/config.yaml``. Override that derivation with
# SIMLINGO_HYDRA_CONFIG if your layout differs.
CKPT_PATH = os.environ.get("SIMLINGO_CKPT_PATH", "")
HYDRA_CONFIG = os.environ.get("SIMLINGO_HYDRA_CONFIG", "")

# Where the InternVL2 backbone (processor + conversation.py) is cached / downloaded.
# Defaults next to the mounted simlingo repo so it persists across container restarts.
PRETRAINED_DIR = os.environ.get(
    "SIMLINGO_PRETRAINED_DIR", "/workspace/simlingo/pretrained"
)


def resolve_checkpoint() -> tuple[str, str]:
    """Return ``(weights_path, hydra_config_path)``, raising a helpful error if unset.

    Called from ``inference.load()`` (not at import) so the module stays import-light and
    the error surfaces at model-load time with actionable guidance.
    """
    if not CKPT_PATH:
        raise RuntimeError(
            "SIMLINGO_CKPT_PATH is not set. Clone the checkpoint with\n"
            "  git clone https://huggingface.co/RenzKa/simlingo <root>\n"
            "and point SIMLINGO_CKPT_PATH at the weights file, e.g.\n"
            "  <root>/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"
        )
    if not os.path.exists(CKPT_PATH):
        raise RuntimeError(f"SIMLINGO_CKPT_PATH does not exist: {CKPT_PATH}")

    if HYDRA_CONFIG:
        hydra_config = HYDRA_CONFIG
    else:
        # Mirror the reference agent's derivation exactly.
        from pathlib import Path

        hydra_config = str(Path(CKPT_PATH).parent.parent.parent / ".hydra" / "config.yaml")
    if not os.path.exists(hydra_config):
        raise RuntimeError(
            f"Hydra config not found at {hydra_config}. Set SIMLINGO_HYDRA_CONFIG to the "
            "run's .hydra/config.yaml."
        )
    return CKPT_PATH, hydra_config


# --- Navigation mode (env-switchable) ------------------------------------------------
# "target_point" (default, paper's best-scoring eval mode): inject a 2D ego-relative
#   target waypoint via <TARGET_POINT> placeholder tokens.
# "command":       feed only the RoadOption as a text instruction ("Command: ...").
NAV_MODE = os.environ.get("SIMLINGO_NAV_MODE", "target_point").strip().lower()

# Chain-of-thought (env-switchable). CoT on => the model reasons in text before emitting
# waypoints ("What should the ego do next?"); heavier per tick. CoT off asks directly
# ("Predict the waypoints.") for faster ticks. The model always runs its language head;
# this only changes the prompt (matches the reference agent's ``use_cot``).
USE_COT = os.environ.get("SIMLINGO_USE_COT", "1") == "1"

# --- Control tunables (verbatim from config_simlingo.GlobalConfig) --------------------
CARLA_FPS = 20
WP_DILATION = 1
DATA_SAVE_FREQ = 5

MAX_THROTTLE = 1.0
BRAKE_SPEED = 0.4          # desired speed below which brake is triggered
BRAKE_RATIO = 1.1          # speed/desired-speed ratio at which brake triggers
CLIP_DELTA = 1.0           # max change in speed fed to the longitudinal PID
CLIP_THROTTLE = 1.0        # max throttle from the controller

# Longitudinal (speed) PID gains.
SPEED_KP = 1.75
SPEED_KI = 1.0
SPEED_KD = 2.0
SPEED_N = 20

# Stuck/creep.
STUCK_THRESHOLD = 800      # ticks stationary before creeping
CREEP_DURATION = 15        # ticks to creep once triggered
CREEP_THROTTLE = 0.4

# Spacing of the speed-waypoint head's samples: the training data was written every
# DATA_SAVE_FREQ sim ticks, so waypoint k is (k+1) * SPEED_WP_DT_S seconds into the future.
# The head emits 10 of them, giving one model call a 2.5 s horizon.
SPEED_WP_DT_S = WP_DILATION * DATA_SAVE_FREQ / CARLA_FPS

# --- Saving (client-side) ------------------------------------------------------------
SAVE_FRAMES = os.environ.get("SIMLINGO_SAVE_FRAMES", "1") == "1"
