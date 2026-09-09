"""Generic close-loop leaderboard agent (garage side) — model-agnostic.

A carla-garage leaderboard agent that, instead of running a model in-process, streams
the **current tick's** 7-camera frames + privileged ego pose to the inference container
over a TCP socket and applies the single control it returns. Because the leaderboard
ticks synchronously and applies the returned control before advancing, the blocking
socket round-trip inside ``run_step`` *is* the pause -> send -> wait -> resume loop.

The garage also owns the **replan cadence**. A model whose output covers several seconds
of future motion does not need to be re-queried every tick, so this agent counts the ticks
that have run against the current plan and ships that counter (``plan_tick``) with the
frame rate and the configured interval in every request. ``plan_tick == 0`` is the
inference side's cue to run the model; every other value is its cue to advance the plan it
already holds. Keeping the counter here rather than in the model container means the
inference side stays stateless about pacing and one container can serve several worlds,
each carrying its own progress in its own requests. The counter advances only on a
*successful* round-trip, so a dropped tick retries the same plan offset instead of
silently ageing a plan the model never got to make.

This file contains **no model-specific values**. The camera rig is learned from the
inference side over the wire (``HELLO_ACK``); the garage never imports model code. The
model owns history, warmup, output->control, and per-inference saving; the garage owns
the CARLA world, the high-level command (privileged), the replan cadence, and the route
artifacts.
"""

from __future__ import annotations

import json
import math
import os
import socket
import time
from collections import OrderedDict

import carla
import cv2
import numpy as np

# Subclass the _local base (matches carla-garage's AutoPilot) but take the Track enum
# from the NON-local module: agent_wrapper_local validates against
# leaderboard.autoagents.autonomous_agent.Track, and enum members from a different
# module object never compare equal.
from leaderboard.autoagents import autonomous_agent, autonomous_agent_local
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

import wire_protocol as wp


def get_entry_point() -> str:
    """Leaderboard hook: name of the agent class in this module."""
    return "ClosedLoopRunner"


# RoadOption enum values (carla agents.navigation.local_planner.RoadOption).
_ROAD_OPTION_NAMES = {
    -1: "VOID",
    1: "LEFT",
    2: "RIGHT",
    3: "STRAIGHT",
    4: "LANEFOLLOW",
    5: "CHANGELANELEFT",
    6: "CHANGELANERIGHT",
}
# Options that should surface a turn instruction (left/right/lane-change).
_DIRECTIONAL_OPTIONS = (1, 2, 5, 6)
_ROAD_OPTION_LANEFOLLOW = 4

_DEFAULT_WHEELBASE_M = 2.8
_DEFAULT_MAX_STEER_RAD = 1.22


def _load_inference_options() -> dict:
    """Read an optional model-owned JSON object to forward with every INFER request.

    The garage deliberately does not interpret this object: it is an escape hatch for a
    model experiment to receive per-tick settings without making this generic proxy
    depend on that model's configuration schema.
    """
    raw = os.environ.get("CLOSE_LOOP_INFERENCE_OPTIONS_JSON", "").strip()
    if not raw:
        return {}
    try:
        options = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "CLOSE_LOOP_INFERENCE_OPTIONS_JSON must be a valid JSON object"
        ) from exc
    if not isinstance(options, dict):
        raise RuntimeError("CLOSE_LOOP_INFERENCE_OPTIONS_JSON must encode a JSON object")
    return options


def _vehicle_params_from_physics(hero: carla.Actor) -> tuple[float, float]:
    """Read wheelbase (m) + max steer (rad) from the hero's physics control.

    Falls back to sane defaults if the wheel geometry looks degenerate.
    """
    try:
        physics = hero.get_physics_control()
        wheels = physics.wheels  # FL, FR, RL, RR
        # get_physics_control() has historically reported wheel positions in cm; accept
        # either unit (a raw distance > 10 can only be cm) and validate the result.
        raw = wheels[0].position.distance(wheels[2].position)
        wheelbase = raw / 100.0 if raw > 10.0 else raw
        max_steer_rad = math.radians(wheels[0].max_steer_angle)
        if not (1.5 <= wheelbase <= 4.5) or max_steer_rad <= 0.1:
            raise ValueError("implausible wheel geometry")
        return wheelbase, max_steer_rad
    except Exception:  # noqa: BLE001 - any failure -> safe defaults
        return _DEFAULT_WHEELBASE_M, _DEFAULT_MAX_STEER_RAD


class ClosedLoopRunner(autonomous_agent_local.AutonomousAgent):
    """Leaderboard agent that proxies control decisions to the inference container."""

    # -- lifecycle -------------------------------------------------------------------

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None) -> None:
        """Connect + fetch the sensor config (so sensors() can use it); dump route artifacts."""
        self.track = autonomous_agent.Track.MAP

        self.step = -1
        self.initialized = False
        # Prefer a scenario-based folder name (set by the run script) over the leaderboard's
        # split_NN_route0_TIMESTAMP, so replay videos are named by scenario.
        self.episode_id = os.environ.get("CLOSE_LOOP_EPISODE_TAG") or (
            str(route_index) if route_index is not None else "route"
        )

        # Optional shadow expert (PDM-Lite commentator); off by default.
        self._expert_on = os.environ.get("CLOSE_LOOP_EXPERT") == "1"
        self._expert = None
        self._traffic_manager = traffic_manager

        # Socket + runtime config (server-side only; model config comes over the wire).
        self.inference_host = os.environ.get("INFERENCE_HOST", "127.0.0.1")
        self.inference_port = int(os.environ.get("INFERENCE_PORT", "9911"))
        self.connect_max_retries = int(os.environ.get("INFERENCE_CONNECT_RETRIES", "60"))
        self.connect_backoff_base_s = float(os.environ.get("INFERENCE_BACKOFF_BASE_S", "1.0"))
        self.connect_backoff_max_s = float(os.environ.get("INFERENCE_BACKOFF_MAX_S", "10.0"))
        self.recv_timeout_s = float(os.environ.get("INFERENCE_RECV_TIMEOUT_S", "120.0"))
        self.nav_lookahead_m = float(os.environ.get("CLOSE_LOOP_NAV_LOOKAHEAD_M", "20.0"))
        self.save_route_artifacts = os.environ.get("CLOSE_LOOP_SAVE_ROUTE_ARTIFACTS", "1") == "1"
        self.inference_options = _load_inference_options()

        # Replan cadence (see module docstring). 0 -> every tick, i.e. the per-tick agent.
        self.replan_interval_s = float(os.environ.get("CLOSE_LOOP_REPLAN_INTERVAL_S", "1.0"))
        self._frame_rate = 0.0
        self._replan_period_ticks = 1
        self._plan_tick = 0

        # Output path (shared with the client so both write under the same route dir).
        close_loop_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_root = os.environ.get(
            "CLOSE_LOOP_OUTPUT_ROOT", os.path.join(close_loop_root, "outputs")
        )
        run_name = os.environ.get("CLOSE_LOOP_RUN_NAME") or os.environ.get("RUN_NAME", "closeloop")
        self._route_dir = os.path.join(output_root, run_name, self.episode_id)
        os.makedirs(self._route_dir, exist_ok=True)

        self._sock: socket.socket | None = None
        self._hero: carla.Actor | None = None
        self._vehicle_params = {
            "wheelbase": _DEFAULT_WHEELBASE_M,
            "max_steer_rad": _DEFAULT_MAX_STEER_RAD
        }
        self._sensor_config: dict | None = None
        self._camera_order: list[str] = []
        self._seq = 0

        # set_global_plan() has already run (leaderboard calls it before setup), so the
        # dense pre-downsample route is available now. Cache it for nav lookups and dump
        # the per-route artifacts (server-owned) before the sim loop starts.
        self._build_route_arrays()
        if self.save_route_artifacts:
            self._dump_route_artifacts()

        # Connect + handshake NOW so sensors() has the camera rig. vehicle_params are read
        # on the first tick (the hero doesn't exist yet) and travel in each INFER payload.
        self._handshake()

    def _init(self) -> None:
        """Second-stage setup on the first tick (world + privileged actor now exist)."""
        self._hero = CarlaDataProvider.get_hero_actor()
        wheelbase, max_steer_rad = _vehicle_params_from_physics(self._hero)
        self._vehicle_params = {"wheelbase": wheelbase, "max_steer_rad": max_steer_rad}

        # The frame rate comes from the world rather than a constant: it is what converts
        # the interval (seconds, how the experiment is specified) into ticks (what both
        # sides actually count), and the inference side needs it to place a plan sample.
        self._frame_rate = self._world_frame_rate()
        self._replan_period_ticks = max(
            1, int(round(self.replan_interval_s * self._frame_rate))
        )
        self._plan_tick = 0
        print(
            f"[close-loop] replan every {self._replan_period_ticks} tick(s) "
            f"({self.replan_interval_s:.2f}s @ {self._frame_rate:.1f} Hz)",
            flush=True,
        )

        if self._expert_on:
            try:
                from expert.commentator import ExpertCommentator
                self._expert = ExpertCommentator(
                    route_dir=self._route_dir,
                    global_plan_world=self.org_dense_route_world_coord,
                    global_plan_gps=self.org_dense_route_gps,
                    traffic_manager=self._traffic_manager,
                )
                self._expert.setup_commentator(self._hero.get_world(), self._hero)
                print("[expert] shadow commentator initialized", flush=True)
            except Exception as exc:  # noqa: BLE001 - the commentator must never kill the drive
                print(f"[expert] init failed, disabling: {exc}", flush=True)
                self._expert = None

        self.initialized = True

    @staticmethod
    def _world_frame_rate() -> float:
        """Simulation frame rate (Hz) from the world's fixed timestep.

        The leaderboard runs synchronously with a fixed delta, so this is exact. A world
        left in variable-timestep mode reports 0 and there is no meaningful tick length to
        divide by; fall back to the leaderboard's 20 Hz rather than raising, because a
        wrong-but-sane cadence still drives while a crash here loses the whole route.
        """
        try:
            delta = CarlaDataProvider.get_world().get_settings().fixed_delta_seconds
            if delta:
                return 1.0 / float(delta)
        except Exception:  # noqa: BLE001 - any world/settings failure -> documented default
            pass
        print("[close-loop] no fixed timestep reported; assuming 20 Hz", flush=True)
        return 20.0

    # -- route cache + per-route artifacts (server-owned) ----------------------------

    def _build_route_arrays(self) -> None:
        """Cache the dense (pre-downsample) route for high-level command lookups."""
        world = self.org_dense_route_world_coord
        self._route_xy = np.array(
            [[transform.location.x, transform.location.y] for transform, _ in world],
            dtype=np.float64,
        )
        self._route_opt = np.array([int(opt.value) for _, opt in world], dtype=np.int64)
        if len(self._route_xy) > 1:
            seg = np.linalg.norm(np.diff(self._route_xy, axis=0), axis=1)
            self._route_cum_s = np.concatenate([[0.0], np.cumsum(seg)])
        else:
            self._route_cum_s = np.zeros(len(self._route_xy), dtype=np.float64)
        self._route_idx = 0

    def _dump_route_artifacts(self) -> None:
        """Write the dense route to JSON and render a top-down BEV scatter, once."""
        world = self.org_dense_route_world_coord
        gps = self.org_dense_route_gps
        records: list[dict] = []
        for i, (transform, opt) in enumerate(world):
            loc = transform.location
            gps_coord = gps[i][0] if i < len(gps) else {}
            records.append(
                {
                    "index": i,
                    "x": float(loc.x), "y": float(loc.y), "z": float(loc.z),
                    "yaw": float(transform.rotation.yaw),
                    "lat": float(gps_coord.get("lat", 0.0)),
                    "lon": float(gps_coord.get("lon", 0.0)),
                    "road_option": int(opt.value),
                    "road_option_name": _ROAD_OPTION_NAMES.get(int(opt.value), str(int(opt.value))),
                }
            )

        json_path = os.path.join(self._route_dir, "route_waypoints.json")
        with open(json_path, "w") as handle:
            json.dump(
                {"episode_id": self.episode_id, "num_waypoints": len(records), "waypoints": records},
                handle, indent=2,
            )
        print(f"[close-loop] wrote {len(records)} route waypoints -> {json_path}", flush=True)
        self._plot_route_bev(records)

    def _plot_route_bev(self, records: list[dict]) -> None:
        """Save a top-down (x-y) scatter of the route, colored by RoadOption."""
        if not records:
            return
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = [r["x"] for r in records]
        ys = [r["y"] for r in records]
        color_by_option = {
            -1: "black", 1: "tab:blue", 2: "tab:red", 3: "tab:green",
            4: "0.6", 5: "tab:orange", 6: "tab:purple",
        }
        colors = [color_by_option.get(r["road_option"], "0.6") for r in records]

        fig, ax = plt.subplots(figsize=(10, 10))
        ax.plot(xs, ys, color="0.85", linewidth=0.6, zorder=0)
        ax.scatter(xs, ys, c=colors, s=10, zorder=2)
        ax.scatter([xs[0]], [ys[0]], c="lime", s=180, marker="*", edgecolors="black", zorder=3)
        ax.scatter([xs[-1]], [ys[-1]], c="red", s=180, marker="X", edgecolors="black", zorder=3)

        present = sorted({r["road_option"] for r in records})
        handles = [
            plt.Line2D([0], [0], marker="o", linestyle="", color=color_by_option.get(v, "0.6"),
                       label=_ROAD_OPTION_NAMES.get(v, str(v)))
            for v in present
        ]
        handles += [
            plt.Line2D([0], [0], marker="*", linestyle="", color="lime",
                       markeredgecolor="black", label="start"),
            plt.Line2D([0], [0], marker="X", linestyle="", color="red",
                       markeredgecolor="black", label="end"),
        ]
        ax.legend(handles=handles, loc="best", fontsize=8)

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.invert_yaxis()  # CARLA is left-handed; flip y so it reads as a top-down map
        ax.set_title(f"Route BEV (top-down) - {self.episode_id} [{len(records)} wp]")
        fig.tight_layout()

        png_path = os.path.join(self._route_dir, "route_bev.png")
        fig.savefig(png_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"[close-loop] wrote route BEV -> {png_path}", flush=True)

    # -- sensors (built from the wire config) ----------------------------------------

    def sensors(self):
        """Cameras + extra sensors, exactly as the inference side declared over the wire."""
        config = self._sensor_config or {}
        sensors = [
            {
                "type": "sensor.camera.rgb",
                "x": cam["x"], "y": cam["y"], "z": cam["z"],
                "roll": cam["roll"], "pitch": cam["pitch"], "yaw": cam["yaw"],
                "width": cam["width"], "height": cam["height"], "fov": cam["fov"],
                "id": cam["id"],
            }
            for cam in config.get("cameras", [])
        ]
        sensors += list(config.get("extra_sensors", []))
        return sensors

    # -- per-tick --------------------------------------------------------------------

    def run_step(self, input_data, timestamp, sensors=None):
        """One leaderboard tick: send the current sensors, apply the returned control."""
        self.step += 1
        if not self.initialized:
            self._init()

        speed = float(input_data["speed"][1]["speed"])
        command, distance = self._high_level_command()

        images = OrderedDict()
        for index, cam_id in enumerate(self._camera_order):
            bgr = input_data[cam_id][1][:, :, :3]
            ok, encoded = cv2.imencode(".jpg", bgr)
            if ok:
                images[f"cam{index}"] = encoded.tobytes()

        transform = self._hero.get_transform()
        pose = [
            float(transform.location.x), float(transform.location.y), float(transform.location.z),
            float(transform.rotation.roll), float(transform.rotation.pitch),
            float(transform.rotation.yaw),  # raw CARLA yaw; negation happens model-side
        ]

        payload = {
            "seq": self._seq,
            "images": images,
            "pose": pose,
            "ego_speed_mps": speed,
            "command": command,
            "distance_to_waypoint_m": distance,
            "vehicle_params": self._vehicle_params,
            # Replan cadence: how long this plan has been driving (ticks), how long one
            # plan is meant to drive, and the clock that converts between the two.
            "frame_rate": self._frame_rate,
            "replan_interval_s": self.replan_interval_s,
            "replan_period_ticks": self._replan_period_ticks,
            "plan_tick": self._plan_tick,
            # Model-owned settings supplied by the launch script. The proxy forwards
            # them verbatim and remains model-agnostic.
            "inference_options": self.inference_options,
        }
        self._seq += 1

        response = self._round_trip(payload)

        # Shadow expert: computed on the same world state the model just reasoned about;
        # its output is only recorded, never applied.
        if self._expert is not None:
            try:
                self._expert.tick_and_save(self.step)
            except Exception as exc:  # noqa: BLE001 - the commentator must never kill the drive
                print(f"[expert] tick {self.step} failed: {exc}", flush=True)

        if response is not None and response.get("ok"):
            # Only a consumed tick ages the plan, so a tick the model never answered
            # replays the same offset instead of skipping past a due replan.
            self._plan_tick = (self._plan_tick + 1) % self._replan_period_ticks
            return carla.VehicleControl(
                steer=float(response["steer"]),
                throttle=float(response["throttle"]),
                brake=float(response["brake"]),
            )
        # Failed round-trip (timeout / error / disconnect): brake this tick.
        return carla.VehicleControl(steer=0.0, throttle=0.0, brake=1.0)

    def _high_level_command(self) -> tuple[int, float]:
        """Next-turn RoadOption + distance, resolved against the dense route.

        Advances a monotonic pointer to the dense waypoint nearest the (privileged) ego,
        then scans ahead up to ``nav_lookahead_m`` for the closest directional waypoint.
        The turn command appears shortly before the corner and stays active until the ego
        passes the last turn waypoint. Distance is the gap to that waypoint (logging only).
        """
        n = len(self._route_xy)
        if n == 0:
            return _ROAD_OPTION_LANEFOLLOW, 0.0

        location = self._hero.get_transform().location
        ego_xy = np.array([location.x, location.y], dtype=np.float64)

        idx = self._route_idx
        while idx < n - 1 and (
            np.linalg.norm(self._route_xy[idx + 1] - ego_xy)
            <= np.linalg.norm(self._route_xy[idx] - ego_xy)
        ):
            idx += 1
        self._route_idx = idx

        start_s = self._route_cum_s[idx]
        j = idx
        while j < n and self._route_cum_s[j] - start_s <= self.nav_lookahead_m:
            if int(self._route_opt[j]) in _DIRECTIONAL_OPTIONS:
                distance = float(np.linalg.norm(self._route_xy[j] - ego_xy))
                return int(self._route_opt[j]), distance
            j += 1

        target = min(j, n - 1)
        distance = float(np.linalg.norm(self._route_xy[target] - ego_xy))
        return _ROAD_OPTION_LANEFOLLOW, distance

    # -- socket ----------------------------------------------------------------------

    def _connect(self) -> bool:
        """Connect to the inference server with capped exponential backoff."""
        for attempt in range(self.connect_max_retries):
            try:
                sock = socket.create_connection(
                    (self.inference_host, self.inference_port), timeout=self.recv_timeout_s
                )
                wp.set_tcp_nodelay(sock)
                sock.settimeout(self.recv_timeout_s)
                self._sock = sock
                return True
            except OSError:
                backoff = min(
                    self.connect_backoff_base_s * (2**attempt), self.connect_backoff_max_s
                )
                time.sleep(backoff)
        return False

    def _handshake(self) -> None:
        """Send HELLO (episode id + output path) and receive the sensor config."""
        if self._sock is None and not self._connect():
            raise RuntimeError("could not connect to inference server for handshake")
        try:
            wp.send_msg(
                self._sock, wp.HELLO,
                {
                    "protocol_version": wp.PROTOCOL_VERSION,
                    "episode_id": self.episode_id,
                    "output_path": self._route_dir,
                    "vehicle_params": self._vehicle_params,
                },
            )
            msg_type, payload = wp.recv_msg(self._sock)
            if msg_type != wp.HELLO_ACK:
                raise RuntimeError(f"expected HELLO_ACK, got {msg_type}")
            self._sensor_config = payload.get("sensor_config") or {}
            self._camera_order = [cam["id"] for cam in self._sensor_config.get("cameras", [])]
            print(
                f"[close-loop] handshake ok: {len(self._camera_order)} cameras from inference side",
                flush=True,
            )
        except (ConnectionError, OSError, socket.timeout) as exc:
            print(f"[close-loop] handshake failed: {exc}", flush=True)
            self._close_socket()
            raise

    def _round_trip(self, payload: dict):
        """Send an INFER request and return the response, or ``None`` (brake this tick)."""
        if self._sock is None and not self._connect():
            return None
        try:
            wp.send_msg(self._sock, wp.INFER, payload)
            msg_type, response = wp.recv_msg(self._sock)
            if msg_type == wp.INFER_RESPONSE:
                return response
            if msg_type == wp.ERROR:
                print(f"[close-loop] inference error: {response.get('error')}", flush=True)
            return None
        except (ConnectionError, OSError, socket.timeout) as exc:
            print(f"[close-loop] round-trip failed, reconnecting: {exc}", flush=True)
            self._close_socket()
            self._connect()
            return None

    def _close_socket(self) -> None:
        """Close the socket, ignoring errors."""
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def destroy(self, results=None) -> None:
        """Route finished: tell the server (triggers replay) and close the socket."""
        # The expert writes each frame's record (commentary included) during its own tick,
        # so the shared route dir is already complete for the replay the client renders
        # on CLOSE — nothing to finalize here.
        try:
            if self._sock is not None:
                wp.send_msg(self._sock, wp.CLOSE, {"episode_id": self.episode_id})
        except OSError:
            pass
        self._close_socket()
