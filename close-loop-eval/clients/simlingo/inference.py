"""Persistent SimLingo inference engine for close-loop driving (simlingo).

Implements the duck-typed engine contract the shared ``harness`` expects (``load`` /
``sensor_config`` / ``begin_episode`` / ``infer`` / ``end_episode``) and is the container
entrypoint: ``__main__`` builds the engine and calls ``harness.serve``.

This is a re-hosting of ``simlingo/team_code/agent_simlingo.py`` (``LingoAgent``) behind
the close-loop socket contract. SimLingo is single-frame, so there is no history buffer;
the reference agent's live GPS/UKF/route-planner is replaced by the privileged per-tick
pose plus a client-side ``RouteFollower`` seeded from the garage's ``route_waypoints.json``.
Each tick: preprocess the front frame, build the exact ``DrivingInput`` the reference
agent builds (image + speed + target point + tokenized prompt), run the model, convert its
waypoints to one control via ``garage_adapter``, save, and return ``{steer,throttle,brake}``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from collections import deque
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

import agent_config
import garage_adapter as adapter
import make_replay
from harness import serve

# SimLingo repo modules (on PYTHONPATH via the compose mount).
import hydra
from omegaconf import OmegaConf
from transformers import AutoConfig, AutoProcessor

from simlingo_training.utils.custom_types import DrivingInput, LanguageLabel
from simlingo_training.utils.internvl2_utils import build_transform, dynamic_preprocess
from team_code.nav_planner import LateralPIDController
from team_code.simlingo_utils import get_camera_extrinsics, get_camera_intrinsics
from team_code.transfuser_utils import PIDController

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True


class SimlingoEngine:
    """Loads SimLingo once and turns each tick's front frame + nav into one CARLA control."""

    def __init__(self) -> None:
        self.sensor_config = agent_config.SENSOR_CONFIG
        self.device = torch.device("cuda")

        self.model = None
        self.processor = None
        self.tokenizer = None
        self.cfg = None
        self.conv_module = None
        self.num_image_token = None

        # Controllers (stateful across ticks within a route; reset in begin_episode).
        self.speed_controller = PIDController(
            k_p=agent_config.SPEED_KP, k_i=agent_config.SPEED_KI,
            k_d=agent_config.SPEED_KD, n=agent_config.SPEED_N,
        )
        self.turn_controller = LateralPIDController(inference_mode=False)

        # Per-episode state.
        self._output_path = ""
        self._episode_id = ""
        self._step = -1
        self._plan: dict | None = None
        self._route: adapter.RouteFollower | None = None
        self._stuck_detector = 0
        self._force_move = 0
        self._commands: deque = deque(maxlen=2)
        self._last_command = -1
        self._last_command_tmp = -1
        self._target_point_prev = np.array([1e5, 1e5], dtype=np.float64)

    # -- lifecycle -------------------------------------------------------------------

    def load(self) -> None:
        """Load SimLingo (processor + InternVL2 backbone + weights) onto the GPU once."""
        ckpt_path, hydra_config_path = agent_config.resolve_checkpoint()

        cfg = OmegaConf.load(hydra_config_path)
        self.cfg = cfg
        cfg.model.vision_model.use_global_img = cfg.data_module.use_global_img
        self._variant = cfg.model.vision_model.variant

        processor = AutoProcessor.from_pretrained(self._variant, trust_remote_code=True)
        self.processor = processor
        self.tokenizer = processor.tokenizer if "tokenizer" in processor.__dict__ else processor
        self.tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    "<WAYPOINTS>", "<WAYPOINTS_DIFF>", "<ORG_WAYPOINTS_DIFF>",
                    "<ORG_WAYPOINTS>", "<WAYPOINT_LAST>", "<ROUTE>", "<ROUTE_DIFF>",
                    "<TARGET_POINT>",
                ]
            }
        )
        self.tokenizer.padding_side = "left"

        # InternVL2 backbone cache (processor + conversation.py); download if missing.
        cache_dir = os.path.join(agent_config.PRETRAINED_DIR, self._variant.split("/")[1])
        os.makedirs(cache_dir, exist_ok=True)
        conversation_path = os.path.join(cache_dir, "conversation.py")
        if not os.path.exists(conversation_path):
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=self._variant, local_dir=cache_dir)

        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        self.model = hydra.utils.instantiate(
            cfg.model,
            cfg_data_module=cfg.data_module,
            processor=processor,
            cache_dir=cache_dir,
            _recursive_=False,
        ).to(self.device)
        torch.set_default_dtype(default_dtype)
        self.model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        self.model.eval()

        # Cache the InternVL conversation template + image-token count (reused every tick).
        spec = importlib.util.spec_from_file_location("get_conv_template", conversation_path)
        conv_module = importlib.util.module_from_spec(spec)
        sys.modules["get_conv_template"] = conv_module
        spec.loader.exec_module(conv_module)
        self.conv_module = conv_module

        tmp_config = AutoConfig.from_pretrained(self._variant, trust_remote_code=True)
        image_size = tmp_config.force_image_size or tmp_config.vision_config.image_size
        patch_size = tmp_config.vision_config.patch_size
        self.num_image_token = int((image_size // patch_size) ** 2 * (tmp_config.downsample_ratio ** 2))
        self._transform = build_transform(input_size=agent_config.INTERNVL_INPUT_SIZE)

        print(
            f"[simlingo] loaded {self._variant} | nav_mode={agent_config.NAV_MODE} "
            f"| use_cot={agent_config.USE_COT}",
            flush=True,
        )

    def begin_episode(self, episode_id: str, output_path: str, vehicle_params: dict) -> None:
        """New route: load the dense route, reset controllers + per-episode state."""
        self._episode_id = episode_id
        self._output_path = output_path
        self._step = -1
        self._plan = None
        self._stuck_detector = 0
        self._force_move = 0
        self._commands = deque(maxlen=2)
        self._commands.append(4)
        self._commands.append(4)
        self._last_command = -1
        self._last_command_tmp = -1
        self._target_point_prev = np.array([1e5, 1e5], dtype=np.float64)

        # Reset stateful controllers (windows carry over otherwise).
        self.speed_controller = PIDController(
            k_p=agent_config.SPEED_KP, k_i=agent_config.SPEED_KI,
            k_d=agent_config.SPEED_KD, n=agent_config.SPEED_N,
        )
        self.turn_controller = LateralPIDController(inference_mode=False)

        self._route = self._load_route(output_path)
        self._prepare_output_dirs()

    def end_episode(self) -> None:
        """Route finished: render the per-model replay overlay (best-effort)."""
        if self._output_path:
            try:
                make_replay.render_route_dir(self._output_path)
            except Exception as exc:  # noqa: BLE001 - replay is best-effort
                print(f"[simlingo] replay render failed: {exc}", flush=True)

    # -- per-tick --------------------------------------------------------------------

    @torch.inference_mode()
    def infer(self, payload: dict[str, Any]) -> dict[str, float]:
        """One tick: renew or advance the plan, convert it to one control, save, return.

        The garage decides which of the two it is by sending ``plan_tick`` — 0 means a new
        plan is due, anything else is how many ticks the held plan has already driven. The
        model call is the only thing that cadence gates: the nav bookkeeping, the
        controllers, the creep rule and every log line still run on every tick.
        """
        self._step += 1
        speed_raw = float(payload["ego_speed_mps"])
        speed = round(speed_raw, 1)
        front_jpeg = payload["images"][f"cam{0}"]

        frame_rate = float(payload.get("frame_rate") or agent_config.CARLA_FPS)
        plan_tick = int(payload.get("plan_tick", 0))

        # Navigation: reconstruct the ego-relative target point from the privileged pose.
        # Both calls stay per-tick and stateful — the route follower's pop pointer must not
        # fall behind while a plan runs, and tracking commands on the unchanged schedule
        # keeps a replan tick's prompt identical to the one the per-tick agent would build.
        ego_xy, ego_yaw = adapter.pose_to_xy_yaw(payload["pose"])
        target_np, far_command, next_np, next_far_command = self._route.run_step(ego_xy)
        ego_target_point = adapter.inverse_conversion_2d(target_np[:2], ego_xy, ego_yaw)
        ego_next_target_point = adapter.inverse_conversion_2d(next_np[:2], ego_xy, ego_yaw)
        self._track_commands(target_np, far_command)

        replanned = plan_tick == 0 or self._plan is None
        if replanned:
            self._plan = self._make_plan(
                payload, adapter.decode_frame(front_jpeg), speed, ego_xy, ego_yaw,
                ego_target_point, ego_next_target_point, far_command, next_far_command,
            )
        plan = self._plan
        elapsed_s = max(0, plan_tick - plan["origin_tick"]) / frame_rate

        # The plan is anchored in the world, so pull it back into *this* tick's ego frame
        # and drop what the ego has already used up. What survives is the future the
        # controllers act on and the replay draws.
        route_ahead = adapter.remaining_route(
            adapter.world_to_ego_2d(plan["route_world"], ego_xy, ego_yaw)
        )
        speed_wps_ahead = adapter.world_to_ego_2d(
            adapter.remaining_speed_wps(plan["speed_wps_world"], elapsed_s), ego_xy, ego_yaw
        )
        steer, throttle, brake, desired_speed = adapter.waypoints_to_control(
            route_ahead, plan["speed_wps"], speed, self.speed_controller,
            self.turn_controller, elapsed_s=elapsed_s,
        )

        # Stuck / creep restart (ports LingoAgent.run_step).
        if speed_raw < 0.1:
            self._stuck_detector += 1
        else:
            self._stuck_detector = 0
        if self._stuck_detector > agent_config.STUCK_THRESHOLD:
            self._force_move = agent_config.CREEP_DURATION
        if self._force_move > 0:
            throttle = max(agent_config.CREEP_THROTTLE, throttle)
            brake = 0.0
            self._force_move -= 1

        control = {"steer": float(steer), "throttle": float(throttle), "brake": float(brake)}

        self._save_frame(front_jpeg)
        self._log_control(control, speed_raw, plan["nav_text"], plan["cot_text"])
        self._log_inference(
            plan, payload, control, speed_raw, desired_speed, elapsed_s, replanned,
            route_ahead, speed_wps_ahead, ego_target_point,
        )
        return control

    def _make_plan(self, payload: dict[str, Any], bgr: np.ndarray, speed: float,
                   ego_xy: np.ndarray, ego_yaw: float, ego_target_point: np.ndarray,
                   ego_next_target_point: np.ndarray, far_command: int,
                   next_far_command: int) -> dict[str, Any]:
        """Run the model once and anchor its output so later ticks can keep executing it.

        Both trajectories are stored in world coordinates because that is the frame in
        which they hold still while the ego moves through them. The speed waypoints are
        *also* kept in plan coordinates: the longitudinal controller only ever needs
        distances between them, which no rigid transform can change, so it reads them
        untouched however old the plan is.
        """
        prompt, prompt_tp, target_points_np, placeholder_batch_list = self._build_prompt(
            speed, ego_target_point, ego_next_target_point, far_command, next_far_command
        )

        processed_image, W, H = self._preprocess_image(bgr)
        driving_input = self._build_driving_input(
            processed_image, W, H, speed, ego_target_point, prompt, placeholder_batch_list
        )

        start = time.time()
        pred_speed_wps, pred_route, language = self._run_model(driving_input, payload)
        inference_time_s = time.time() - start

        route_np = pred_route[0].float().detach().cpu().numpy()
        speed_wps_np = pred_speed_wps[0].float().detach().cpu().numpy()

        return {
            "origin_tick": int(payload.get("plan_tick", 0)),
            "seq": payload.get("seq"),
            "step": self._step,
            "route_world": adapter.ego_to_world_2d(route_np, ego_xy, ego_yaw),
            "speed_wps": speed_wps_np,
            "speed_wps_world": adapter.ego_to_world_2d(speed_wps_np, ego_xy, ego_yaw),
            "command": int(far_command),
            "prompt": prompt,
            "nav_text": prompt_tp,
            "cot_text": str(language[0]).strip() if language else "",
            "target_points": target_points_np,
            "inference_time_s": inference_time_s,
            "metadata": self._inference_log_metadata(payload),
        }

    def _run_model(self, driving_input: DrivingInput, payload: dict[str, Any]):
        """Run the standard SimLingo forward path.

        Experiment engines override this narrow hook to alter generation while reusing
        the production input construction, controls, saving, and replay lifecycle.
        """
        del payload
        return self.model(driving_input)

    def _inference_log_metadata(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Optional model-experiment metadata merged into each inference record."""
        del payload
        return {}

    # -- navigation / prompt (SimLingo-specific) -------------------------------------

    def _track_commands(self, target_np: np.ndarray, far_command: int) -> None:
        """Maintain the last-command state used by command-mode look-ahead (ports tick)."""
        if self._last_command_tmp != far_command:
            self._last_command = self._last_command_tmp
        self._last_command_tmp = far_command
        if not np.array_equal(target_np[:2], self._target_point_prev):
            self._target_point_prev = np.asarray(target_np[:2], dtype=np.float64).copy()
            self._commands.append(int(far_command))

    def _build_prompt(self, speed, ego_target_point, ego_next_target_point,
                      far_command, next_far_command):
        """Build the prompt + placeholder values for the active nav mode (ports tick)."""
        placeholder_batch_list: list = []
        target_points_np = None

        if agent_config.NAV_MODE == "command":
            dist_to_command = int(np.linalg.norm(ego_target_point))
            prompt_tp = adapter.build_command_prompt_tp(
                far_command, next_far_command, dist_to_command, self._last_command
            )
        else:  # "target_point" (default)
            target_points_np = np.array([ego_target_point, ego_next_target_point])
            token_id = self.tokenizer.convert_tokens_to_ids("<TARGET_POINT>")
            placeholder_batch_list.append({token_id: target_points_np})
            prompt_tp = "Target waypoint: <TARGET_POINT><TARGET_POINT>."

        if agent_config.USE_COT:
            prompt = f"Current speed: {speed} m/s. {prompt_tp} What should the ego do next?"
        else:
            prompt = f"Current speed: {speed} m/s. {prompt_tp} Predict the waypoints."
        return prompt, prompt_tp, target_points_np, placeholder_batch_list

    def _preprocess_image(self, bgr: np.ndarray):
        """BGR frame -> InternVL2 pixel tensor ``(1, 1, num_patches, 3, 448, 448)`` (ports tick)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        crop_h = int(rgb.shape[0] - (rgb.shape[0] * (agent_config.IMAGE_CROP_RATIO * 16.0)) // 16)
        rgb = rgb[:crop_h, :, :]

        image = Image.fromarray(rgb)
        images = dynamic_preprocess(
            image,
            image_size=agent_config.INTERNVL_INPUT_SIZE,
            use_thumbnail=self.cfg.model.vision_model.use_global_img,
            max_num=agent_config.INTERNVL_MAX_NUM_PATCHES,
        )
        pixel_values = torch.stack([self._transform(im) for im in images])
        num_patches = pixel_values.shape[0]
        new_h, new_w = pixel_values.shape[2], pixel_values.shape[3]
        processed = pixel_values.view(1, 1, num_patches, 3, new_h, new_w)
        return processed, new_w, new_h

    def _build_language_label(self, prompt: str, placeholder_batch_list: list) -> LanguageLabel:
        """Tokenize the prompt through the InternVL2 chat template (ports tick)."""
        conversation = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "Waypoints:"},
        ]
        template = self.conv_module.get_conv_template("internlm2-chat")
        for idx, part in enumerate(conversation):
            if part["role"] == "assistant":
                template.append_message(template.roles[1], None)
            else:
                content = part["content"]
                if idx == 0 and "<image>" not in content:
                    content = "<image>\n" + content
                template.append_message(template.roles[0], content)

        query = template.get_prompt()
        system_prompt = (
            template.system_template.replace("{system_message}", template.system_message)
            + template.sep
        )
        query = query.replace(system_prompt, "")

        image_tokens = "<img>" + "<IMG_CONTEXT>" * self.num_image_token * 2 + "</img>"
        query = query.replace("<image>", image_tokens, 1)

        tokenized = self.tokenizer(
            [query], padding=True, return_tensors="pt",
            return_offsets_mapping=True, add_special_tokens=False,
        )
        ids = tokenized["input_ids"]
        valid = ids != self.tokenizer.pad_token_id
        return LanguageLabel(
            phrase_ids=ids.to(self.device),
            phrase_valid=valid.to(self.device),
            phrase_mask=valid.to(self.device),
            placeholder_values=placeholder_batch_list,
            language_string=[query],
            loss_masking=None,
        )

    def _build_driving_input(self, processed_image, W, H, speed, ego_target_point,
                             prompt, placeholder_batch_list) -> DrivingInput:
        """Assemble the ``DrivingInput`` namedtuple exactly as the reference agent does."""
        ll = self._build_language_label(prompt, placeholder_batch_list)
        target_point = torch.from_numpy(np.asarray(ego_target_point)[np.newaxis]).to(
            self.device, dtype=torch.float32
        )
        vehicle_speed = torch.FloatTensor([speed]).unsqueeze(0).to(self.device, dtype=torch.float32)
        intrinsics = get_camera_intrinsics(W, H, 110).unsqueeze(0).view(1, 3, 3).float().to(self.device)
        extrinsics = get_camera_extrinsics().unsqueeze(0).view(1, 4, 4).float().to(self.device)

        return DrivingInput(
            camera_images=processed_image.to(self.device).bfloat16(),
            image_sizes=None,
            camera_intrinsics=intrinsics,
            camera_extrinsics=extrinsics,
            vehicle_speed=vehicle_speed,
            target_point=target_point,
            prompt=ll,
            prompt_inference=ll,
        )

    # -- saving (client-side) --------------------------------------------------------

    def _load_route(self, output_path: str) -> adapter.RouteFollower | None:
        """Load the garage's dense route artifact into a RouteFollower."""
        route_path = os.path.join(output_path, "route_waypoints.json")
        try:
            with open(route_path) as handle:
                data = json.load(handle)
            waypoints = data["waypoints"]
            xy = [(wp["x"], wp["y"]) for wp in waypoints]
            opts = [wp.get("road_option", 4) for wp in waypoints]
            print(f"[simlingo] loaded {len(xy)} route waypoints from {route_path}", flush=True)
            return adapter.RouteFollower(xy, opts)
        except Exception as exc:  # noqa: BLE001 - fall back to a straight-ahead stub
            print(f"[simlingo] could not load route_waypoints.json ({exc}); using stub", flush=True)
            return adapter.RouteFollower([(0.0, 0.0), (1000.0, 0.0)], [4, 4])

    def _prepare_output_dirs(self) -> None:
        if not self._output_path:
            return
        os.makedirs(self._output_path, exist_ok=True)
        if agent_config.SAVE_FRAMES:
            os.makedirs(os.path.join(self._output_path, "rgb_front"), exist_ok=True)
        open(os.path.join(self._output_path, "inferences.jsonl"), "w").close()
        open(os.path.join(self._output_path, "control.jsonl"), "w").close()

    def _save_frame(self, front_jpeg: bytes) -> None:
        if not (self._output_path and agent_config.SAVE_FRAMES and front_jpeg):
            return
        path = os.path.join(self._output_path, "rgb_front", f"{self._step:06d}.jpg")
        with open(path, "wb") as handle:
            handle.write(front_jpeg)

    def _log_control(self, control, speed, prompt_tp, cot_text) -> None:
        self._append_jsonl(
            "control.jsonl",
            {
                "step": self._step,
                "steer": float(control["steer"]),
                "throttle": float(control["throttle"]),
                "brake": float(control["brake"]),
                "speed_mps": speed,
                "nav_text": prompt_tp,
                "cot_text": cot_text,
            },
        )

    def _log_inference(self, plan: dict[str, Any], payload: dict[str, Any], control: dict,
                       speed: float, desired_speed: float, elapsed_s: float,
                       replanned: bool, route_ahead: np.ndarray,
                       speed_wps_ahead: np.ndarray, ego_target_point: np.ndarray) -> None:
        """Write this tick's record — one per tick, whether or not the model ran.

        The trajectories written are the *remaining* plan in *this* tick's ego frame, not
        the raw model output: that is what the controllers acted on, and it is what makes
        the replay show a plan being driven through rather than one redrawn from scratch.
        The prompt/CoT fields come from the plan (what the model was actually told and
        answered), while speed, control and the target point are this tick's own.
        """
        record = {
                "step": self._step,
                "seq": payload.get("seq"),
                # Which plan drove this tick, and how far into it the tick sits.
                "replanned": replanned,
                "plan_step": plan["step"],
                "plan_seq": plan["seq"],
                "plan_elapsed_s": float(elapsed_s),
                "plan_tick": int(payload.get("plan_tick", 0)),
                "replan_interval_s": payload.get("replan_interval_s"),
                "replan_period_ticks": payload.get("replan_period_ticks"),
                "command": plan["command"],
                "nav_text": plan["nav_text"],
                "prompt": plan["prompt"],
                "cot_text": plan["cot_text"],
                "speed_mps": speed,
                "desired_speed_mps": float(desired_speed),
                # Real only on a replan tick; the ticks that reuse a plan cost nothing.
                "inference_time_s": plan["inference_time_s"] if replanned else 0.0,
                "control": control,
                # Ego-local model outputs (col 0 = forward, col 1 = lateral) for replay.
                "pred_route": np.asarray(route_ahead, dtype=float).tolist(),
                "pred_speed_wps": np.asarray(speed_wps_ahead, dtype=float).tolist(),
                # Path left in front of the ego: the lateral PID looks up to 10.5 m ahead,
                # so this is what says whether a long interval outran the 20 m route head.
                "path_remaining_m": float(
                    np.linalg.norm(np.diff(route_ahead, axis=0), axis=1).sum()
                    if len(route_ahead) > 1 else 0.0
                ),
                "target_point": np.asarray(ego_target_point, dtype=float).tolist(),
                "target_points": (
                    np.asarray(plan["target_points"], dtype=float).tolist()
                    if plan["target_points"] is not None else None
                ),
            }
        record.update(plan["metadata"])
        self._append_jsonl("inferences.jsonl", record)

    def _append_jsonl(self, filename: str, record: dict) -> None:
        if not self._output_path:
            return
        with open(os.path.join(self._output_path, filename), "a") as handle:
            handle.write(json.dumps(record, indent=4) + "\n")


if __name__ == "__main__":
    serve(SimlingoEngine())
