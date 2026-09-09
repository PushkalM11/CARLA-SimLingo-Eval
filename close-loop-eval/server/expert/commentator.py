"""PDM-Lite run in shadow mode: computes controls/trajectory/CoT, applies nothing.

Runs server-side inside ``close_loop_runner.py`` while the SimLingo model drives. Every
simulation tick (20 Hz) it feeds the expert brain the live world state, records what
the expert *would* do (controls, target speed, hazards), forward-rolls the expert policy
into a SimLingo-shaped ``speed_wps`` [10,2], resamples the route into a ``route`` [20,2],
writes the privileged measurements/boxes in the SimLingo training-dataset format, and
writes one ``expert/{frame:06}.json`` record per tick — commentary included, generated
**online in the same tick**. The cloned commentary generator reads only three things
outside the current frame: the mean forward displacement over the next ~2.25 s, the mean
target speed over the next ~1.25 s, and four past ``changed_route`` flags. The first two
come from the expert's own forward roll (never from the frames SimLingo drove to, which
would leak the model's behaviour into its own label — CONCEPTS §4); the third is kept in
a small history log. Window samples are spaced ``data_save_freq`` (5) ticks apart so the
generator's rules see the 0.25 s frame spacing they were calibrated on.

The close-loop-eval README documents how to enable this optional shadow component.
"""

import gzip
import json
import os
import re
from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace

import carla  # noqa: F401  (imported for parity with the brain; carla types flow through)
import numpy as np
import ujson

from agents.navigation.local_planner import LocalPlanner
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

import expert.transfuser_utils as t_u
from expert.data_agent import DataAgent
from expert.longitudinal_controller import LongitudinalLinearRegressionController
from expert.nav_planner import RoutePlanner
from expert.privileged_route_planner import PrivilegedRoutePlanner

# SimLingo output contract: speed_wps = 10 points, 0.25 s apart (0 -> 2.5 s);
# route = 20 points at 1 m arc-length. Both ego-BEV meters [forward, lateral].
SPEED_WPS_NUM = 10
SPEED_WPS_DT = 0.25
ROUTE_POINTS_NUM = 20

# Mirrors COMsGenerator.HISTORY_LEN (current frame + 4 past). Only sizes the changed_route
# log; the generator's own value is what drives the window at call time.
COT_HISTORY_LEN = 5


def _json_default(value):
    """Coerce numpy scalars/arrays to JSON natives.

    The commentary generator hands back numpy types — ``cause_object_visible_in_image`` is
    a ``np.bool_`` and ``cause_object`` is a box dict holding numpy floats/arrays. Without
    this, ``json.dump`` raises *after* writing the key and leaves a truncated, unparseable
    record on disk (the drive survives, but the frame's expert data is lost).
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _ego_matrix(location, yaw):
    """CARLA ``Transform.get_matrix()`` for a yaw-only pose (the roll has no pitch/roll).

    The commentary generator's ``get_waypoints`` only reads the translation column of each
    pose and the rotation of the first, so this reproduces the ``ego_matrix`` measurement
    key well enough for the forecast poses to be compared against this frame's.
    """
    cos_yaw, sin_yaw = float(np.cos(yaw)), float(np.sin(yaw))
    height = float(location[2]) if len(location) > 2 else 0.0
    return [
        [cos_yaw, -sin_yaw, 0.0, float(location[0])],
        [sin_yaw, cos_yaw, 0.0, float(location[1])],
        [0.0, 0.0, 1.0, height],
        [0.0, 0.0, 0.0, 1.0],
    ]


class ExpertCommentator(DataAgent):
    """PDM-Lite expert evaluated at the model's states; its controls are never applied."""

    def __init__(self, route_dir, global_plan_world, global_plan_gps, traffic_manager=None,
                 config_path=""):
        super().__init__(config_path)

        # Run the normal AutoPilot/DataAgent setup, but shield it from the data-collection
        # env switches so it can never open a save path or a ScenarioLogger of its own.
        saved_env = {key: os.environ.pop(key) for key in ("SAVE_PATH", "DATAGEN")
                     if key in os.environ}
        try:
            self.setup(config_path, route_index=None, traffic_manager=traffic_manager)
        finally:
            os.environ.update(saved_env)
        self.datagen = False
        self.save_path = None

        self.set_global_plan(global_plan_gps, global_plan_world)

        self._route_dir = route_dir
        self._measurements_dir = os.path.join(route_dir, "measurements")
        self._boxes_dir = os.path.join(route_dir, "boxes")
        self._expert_dir = os.path.join(route_dir, "expert")
        os.makedirs(self._measurements_dir, exist_ok=True)
        os.makedirs(self._boxes_dir, exist_ok=True)
        os.makedirs(self._expert_dir, exist_ok=True)

        # The commentary generator's history/future windows are calibrated on the training
        # dataset's 0.25 s frame spacing; with per-tick saving, sample the windows at this
        # stride so its rules see the temporal spacing they were written for.
        self._cot_stride = self.config.data_save_freq  # 5 ticks = 0.25 s at 20 fps
        # The generator's only genuine look-back: the last few ticks' changed_route flag,
        # read at _cot_stride spacing. Pure history, so no causality concern.
        self._changed_route_log = deque(maxlen=(COT_HISTORY_LEN - 1) * self._cot_stride + 1)
        self._generator = None  # built in setup_commentator; None disables the CoT

        # Private copy of CarlaDataProvider.active_scenarios (see _isolated_scenarios).
        self._private_scenarios = []
        self._seen_scenario_ids = set()
        # Most recent scenario type the expert reacted to; feeds the commentary generator.
        self._last_scenario_type = None

    # ---- lifecycle -------------------------------------------------------------------

    def setup_commentator(self, world, hero):
        """Manual, sensor-free stand-in for the leaderboard's ``_init()``.

        Keeps the planners/controllers the brain needs; drops the BEV managers, the
        stop-sign criteria (sensor/render chain) and the one live-world mutation in the
        upstream ``_init`` (the bugged-2-wheeler ``destroy()`` loop) — shadow mode
        observes, it never changes the world.
        """
        self._vehicle = hero
        self._world = world
        self.world_map = world.get_map()

        # The first waypoint starts at the lane center; > 2 m offset means parking exit.
        distance_to_road = self.org_dense_route_world_coord[0][0].location.distance(
            self._vehicle.get_location())
        starts_with_parking_exit = distance_to_road > 2

        self._waypoint_planner = PrivilegedRoutePlanner(self.config)
        self._waypoint_planner.setup_route(self.org_dense_route_world_coord, self._world,
                                           self.world_map, starts_with_parking_exit,
                                           self._vehicle.get_location())
        self._waypoint_planner.save()

        self._longitudinal_controller = LongitudinalLinearRegressionController(self.config)
        self._command_planner = RoutePlanner(self.config.route_planner_min_distance,
                                             self.config.route_planner_max_distance)
        self._command_planner.set_route(self._global_plan_world_coord)

        # Preprocess traffic lights (read-only world access).
        for actor in self._world.get_actors():
            if "traffic_light" in actor.type_id:
                center, waypoints = t_u.get_traffic_light_waypoints(actor, self.world_map)
                self.list_traffic_lights.append((actor, center, waypoints))

        # Required by get_bounding_boxes() -> _vehicle_obstacle_detected().
        self._local_planner = LocalPlanner(self._vehicle, opt_dict={}, map_inst=self.world_map)

        # Upstream initializes these lazily inside get_brake_and_target_speed(); init them
        # here so a first frame that skips that path (keep_driving) cannot crash save().
        self.vehicle_affecting_id = None
        self.walker_affecting_id = None
        self.walker_close_id = None

        # Built once (its __init__ compiles the camera matrix and loads the templates); a
        # failure here costs the CoT only, the trajectories keep being recorded.
        try:
            from expert.commentary.carla_commentary_generator import COMsGenerator
            self._generator = COMsGenerator(self._commentary_args())
        except Exception as exc:  # noqa: BLE001 - CoT is optional, the drive is not
            print(f"[expert] commentary generator unavailable, CoT disabled: {exc}",
                  flush=True)
            self._generator = None

        self.initialized = True

    # ---- per computed frame ----------------------------------------------------------

    def tick_and_save(self, step):
        """Shadow-evaluate the expert at the current world state and persist one frame.

        Runs every simulation tick: one expert evaluation and one saved frame per tick,
        so ``frame == step``.
        """
        frame = step
        self.step = step  # parent bookkeeping (save() derives its frame from this)

        input_data = self._build_input_data()
        with self._isolated_scenarios():
            control, driving_data = self._get_control(input_data, plant=False)  # SHADOW
        if self._private_scenarios:
            self._last_scenario_type = self._private_scenarios[0][0]

        boxes = self.get_bounding_boxes(lidar=None)

        speed_wps, forecast_matrices = self._forward_roll(driving_data)
        driving_data["speed_wps"] = speed_wps
        driving_data["route_20"] = self._geometric_route(driving_data)

        self._changed_route_log.append(bool(driving_data["changed_route"]))
        commentary, commentary_fields = self._commentary_now(frame, driving_data, boxes,
                                                             forecast_matrices)

        with gzip.open(os.path.join(self._measurements_dir, f"{frame:06}.json.gz"),
                       "wt", encoding="utf-8") as handle:
            ujson.dump(driving_data, handle, indent=4)
        with gzip.open(os.path.join(self._boxes_dir, f"{frame:06}.json.gz"),
                       "wt", encoding="utf-8") as handle:
            json.dump(boxes, handle, indent=4)

        record = {
            "step": step,
            "frame": frame,
            "seq": step,
            "expert_speed_wps": driving_data["speed_wps"],
            "expert_route": driving_data["route_20"],
            "expert_target_speed_mps": float(driving_data["target_speed"]),
            "expert_speed_mps": float(driving_data["speed"]),
            "expert_steer": float(control.steer),
            "expert_throttle": float(control.throttle),
            "expert_brake": float(control.brake),
            "scenario_type": self._last_scenario_type,
            "expert_cot": commentary,
            "commentary": commentary_fields,
        }
        # One self-contained file per frame, complete as it is written — no route-end pass.
        # Written to a temp file and moved into place so a serialization failure can never
        # leave a half-written record where a reader expects valid JSON.
        record_path = os.path.join(self._expert_dir, f"{frame:06}.json")
        tmp_path = record_path + ".tmp"
        with open(tmp_path, "w") as handle:
            json.dump(record, handle, indent=4, default=_json_default)
        os.replace(tmp_path, record_path)

    def _build_input_data(self):
        """Synthesize the IMU dict tick_autopilot() reads; there is no IMU sensor here.

        tick_autopilot takes the raw IMU compass (last array element) and runs it through
        t_u.preprocess_compass, which subtracts 90 deg; feeding yaw + 90 deg therefore
        reproduces the vehicle's CARLA yaw exactly. Speed and position are read from the
        privileged vehicle handle inside tick_autopilot itself.
        """
        yaw = np.deg2rad(self._vehicle.get_transform().rotation.yaw)
        compass = yaw + np.pi / 2.0
        return {"imu": (self.step, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, compass]))}

    @contextmanager
    def _isolated_scenarios(self):
        """Run the unchanged maneuver logic against a private ``active_scenarios`` copy.

        _manage_route_obstacle_scenarios destructively mutates the global list (reorders,
        removes, writes commitment latches into the inner lists). We swap in a private
        shallow rebuild — fresh outer/inner list objects, SHARED live actor handles (all
        actor use inside is read-only; deepcopy would choke on the SWIG handles) — and
        persist it across ticks so the one-time route-shift latches hold. Newly triggered
        scenarios are synced in from the real global each tick — keyed by the ids of
        scenarios *ever* ingested, so an entry the private copy already processed and
        popped is not re-ingested (which would re-shift the route every tick).
        """
        real = getattr(CarlaDataProvider, "active_scenarios", [])
        for scenario_type, data in real:
            key = id(data[0]) if data else id(data)
            if key not in self._seen_scenario_ids:
                self._seen_scenario_ids.add(key)
                self._private_scenarios.append((scenario_type, list(data)))
        CarlaDataProvider.active_scenarios = self._private_scenarios
        try:
            yield
        finally:
            self._private_scenarios = CarlaDataProvider.active_scenarios
            CarlaDataProvider.active_scenarios = real

    # ---- SimLingo-shaped outputs -----------------------------------------------------

    def _forward_roll(self, driving_data):
        """Roll the expert policy 2.5 s with the kinematic bicycle model.

        Mirrors forecast_ego_agent's roll (re-query steering against the evolving route
        each substep) but uses the real longitudinal controller with this frame's hazard
        brake and target speed, so braking decisions show up as a decelerating profile
        instead of the constant-speed no-brake forecast. Intent-approximation of the
        realized rollout (CONCEPTS §5).

        Returns ``(speed_wps, ego_matrices)``: the [10,2] ego-frame trajectory, and the
        11 CARLA-style 4x4 poses (this frame + the same 10 forecast steps) the commentary
        generator's ``get_waypoints`` consumes.
        """
        self._turn_controller.save_state()
        self._waypoint_planner.save()

        transform = self._vehicle.get_transform()
        location = np.array([transform.location.x, transform.location.y,
                             transform.location.z])
        heading_angle = np.array([np.deg2rad(transform.rotation.yaw)])
        speed = np.array([driving_data["speed"]])
        target_speed = driving_data["target_speed"]
        hazard_brake = bool(driving_data["brake"])

        substeps_per_wp = int(round(SPEED_WPS_DT / self.config.time_step))  # 5 @ 20 Hz
        num_substeps = SPEED_WPS_NUM * substeps_per_wp                      # 50

        # Pose after each substep, with this frame's pose seeded at index 0.
        poses = [(location.copy(), float(np.asarray(heading_angle).reshape(-1)[0]))]
        positions = []
        for _ in range(num_substeps):
            extrapolated_route = self._waypoint_planner.run_step(location)[0]
            steering = self._turn_controller.step(extrapolated_route, speed, location,
                                                  heading_angle.item())
            current_speed = float(np.asarray(speed).reshape(-1)[0])
            throttle, control_brake = self._longitudinal_controller.get_throttle_and_brake(
                hazard_brake, target_speed, current_speed)
            action = np.array([steering, throttle, float(hazard_brake or control_brake)])
            location, heading_angle, speed = self.ego_model.forecast_ego_vehicle(
                location, heading_angle, speed, action)
            positions.append(location[:2].copy())
            poses.append((location.copy(), float(np.asarray(heading_angle).reshape(-1)[0])))

        self._turn_controller.load_state()
        self._waypoint_planner.load()

        ego_position = np.array(driving_data["pos_global"])
        ego_yaw = driving_data["theta"]
        sampled = np.array(positions)[substeps_per_wp - 1::substeps_per_wp][:SPEED_WPS_NUM]
        speed_wps = [t_u.inverse_conversion_2d(point, ego_position, ego_yaw).tolist()
                     for point in sampled]

        # poses[k] is the state after k substeps, so the waypoint sampled from
        # positions[i*substeps-1] is poses[i*substeps]. Index 0 stays this frame's pose.
        ego_matrices = [_ego_matrix(*poses[0])] + [
            _ego_matrix(*poses[index])
            for index in range(substeps_per_wp, num_substeps + 1, substeps_per_wp)
        ]
        return speed_wps, ego_matrices

    def _geometric_route(self, driving_data):
        """route [20,2]: SimLingo's equal_spacing_route over the saved ego-frame route.

        Identical to the dataloader's resampler (dataset_base.equal_spacing_route) applied
        to the measurement's ``route`` key — 20 points at 1 m arc-length, origin prepended
        — so the label matches what the model's route head was trained on.
        """
        points = np.array(driving_data["route"], dtype=np.float64).reshape(-1, 2)
        if len(points) == 0:  # route fully consumed (final frames)
            points = np.zeros((1, 2))
        route = np.concatenate((np.zeros_like(points[:1]), points))  # Add 0 to front
        shift = np.roll(route, 1, axis=0)
        shift[0] = shift[1]
        dists = np.cumsum(np.linalg.norm(route - shift, axis=1))
        dists += np.arange(0, len(dists)) * 1e-4  # keep strictly increasing
        want = np.arange(0, ROUTE_POINTS_NUM, 1)
        return np.array([np.interp(want, dists, route[:, 0]),
                         np.interp(want, dists, route[:, 1])]).T.tolist()

    # ---- online CoT ------------------------------------------------------------------

    def _commentary_now(self, frame, driving_data, boxes, forecast_matrices):
        """Run the rule-based commentary generator on this tick's state + expert forecast.

        The generator is unmodified; only the two windows it reads are sourced differently
        from the offline dataset pass:

        - **Future** (`get_waypoints` poses and `target_speed`s): the expert's own forward
          roll, not the frames SimLingo went on to drive to. In the original dataset the
          expert *was* the driver, so its future was self-consistent; in closed loop the
          on-disk future belongs to the model, which would leak the student's behaviour
          into its own label. Target speed is held at this frame's value — the roll drives
          toward one commanded speed, so that *is* the expert's intent over the horizon.
        - **History** (four `changed_route` flags): the log kept across ticks, sampled at
          ``_cot_stride`` so the flags are 0.25 s apart. Near the route start the log is
          short and the oldest entry is repeated.

        Returns ``(commentary, commentary_fields)``; ``("", None)`` if the CoT is off, the
        route is too short to describe, or the generator raised (the drive and the
        trajectories are never affected).
        """
        if self._generator is None:
            return "", None
        # The route-change rules index route[0:20] against route_original[0:20]. Both are
        # normally num_route_points_saved (40) long but shrink as the route is consumed,
        # so the last frames of a route get no commentary rather than an IndexError.
        if (len(driving_data["route"]) < ROUTE_POINTS_NUM
                or len(driving_data["route_original"]) < ROUTE_POINTS_NUM):
            return "", None

        stride = self._cot_stride
        log = self._changed_route_log
        history = []
        for i in range(self._generator.HISTORY_LEN - 1):
            offset = (self._generator.HISTORY_LEN - 1 - i) * stride
            history.append({"changed_route": log[max(0, len(log) - 1 - offset)]})
        last_oldest_first = history + [driving_data]

        # The generator indexes `ego_matrix` on all of these and `target_speed` on the
        # first FUTURE_LEN; nothing else in the future window is ever read.
        target_speed = float(driving_data["target_speed"])
        future = [{"ego_matrix": matrix, "target_speed": target_speed}
                  for matrix in forecast_matrices]

        # No LiDAR in shadow mode -> num_points is -1 in the saved boxes. The generator
        # gates visibility on num_points > 3, which would silence every walker/vehicle
        # reason; treat objects as visible for the CoT only (the camera-frustum
        # projection check still applies). Copies: the on-disk boxes keep -1, and
        # generate_commentary mutates what it is handed.
        patched = [dict(box) for box in boxes]
        for box in patched:
            if box.get("num_points") == -1:
                box["num_points"] = 999

        try:
            commentary, visible, cause_object, cause_object_str = \
                self._generator.generate_commentary(patched, last_oldest_first, future,
                                                    self._last_scenario_type)
        except Exception as exc:  # noqa: BLE001 - a bad frame must not stop the drive
            print(f"[expert] commentary failed for frame {frame}: {exc}", flush=True)
            return "", None

        return commentary, self._commentary_fields(
            frame, commentary, visible, cause_object, cause_object_str,
            self._last_scenario_type)

    def _commentary_args(self):
        """The COMsGenerator arg namespace, matching the SimLingo front camera rig."""
        return SimpleNamespace(
            target_image_size=[1024, 358],
            original_image_size=[1024, 512],
            original_fov=110,
            min_x=0, max_x=1024, min_y=0, max_y=358,
            random_subset_count=-1,
            sample_frame_mode="all",
            sample_uniform_interval=1,
            save_examples=False,
            visualize_projection=False,
            filter_routes_by_result=False,
            data_directory=self._route_dir,
            path_keyframes="",
            output_directory=self._expert_dir,
            output_examples_directory=self._expert_dir,
            skip_existing=False,
        )

    def _commentary_fields(self, frame, commentary, visible, cause_object,
                           cause_object_str, scenario_name):
        """The training-dataset commentary dict merged into the per-frame expert record.

        Template/placeholder extraction replicates create_commentary's post-processing.
        """
        if cause_object_str:
            template = commentary.replace(cause_object_str, "<OBJECT>")
            placeholder = {"<OBJECT>": cause_object_str}
        else:
            template = commentary
            placeholder = {}
        for pattern in (r"in \d+\.\d+ meters", r"in -\d+\.\d+ meters",
                        r"at \d+\.\d+ meters", r"at -\d+\.\d+ meters"):
            match = re.search(pattern, commentary)
            if match is not None:
                replacement = pattern.split(" ")[0] + " <DISTANCE>"
                template = re.sub(pattern, replacement, template)
                placeholder["<DISTANCE>"] = match.group(0)

        return {
            "image": f"rgb_front/{frame:06}.jpg",
            "commentary": commentary,
            "commentary_template": template,
            "cause_object_visible_in_image": visible,
            "cause_object": cause_object,
            "cause_object_string": cause_object_str,
            "scenario_name": scenario_name,
            "placeholder": placeholder,
        }
