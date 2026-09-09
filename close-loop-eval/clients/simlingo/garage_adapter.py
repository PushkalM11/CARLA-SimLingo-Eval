"""Pure conversion + control helpers: garage payload -> SimLingo navigation input, and
SimLingo waypoint output -> a single CARLA control.

Everything here is side-effect-free (no socket, no live CARLA actor) and depends only on
numpy / cv2 / scipy plus SimLingo's own numpy controllers (``PIDController`` /
``LateralPIDController``, imported lazily so this stays import-light). The engine
(``inference.py``) owns the model + per-episode state and calls these helpers each tick.

Two responsibilities live here:

1. **Navigation** (``RouteFollower``): the garage does not send a target-point coordinate
   over the wire — it writes the dense route to ``route_waypoints.json`` in the shared
   output dir and streams only the privileged ego pose per tick. ``RouteFollower`` ports
   the reference agent's ``RoutePlanner.run_step`` (min/max-distance pop logic) so each
   tick yields the next target waypoint ~7.5 m ahead + its RoadOption, reproducing what
   ``LingoAgent.tick`` derives from the live GPS route planner.

2. **Output -> control** (``waypoints_to_control``): ports ``LingoAgent.control_pid`` /
   ``interpolate_waypoints`` verbatim — a speed PID on the model's speed waypoints for
   throttle/brake and a lateral PID on the interpolated route waypoints for steer.

Coordinate convention: the privileged pose ``(x, y, z, roll, pitch, yaw)`` is raw CARLA
degrees. The ego heading used to project the world target point into the ego frame is the
CARLA yaw in radians (``deg2rad(yaw)``) — the same quantity ``preprocess_compass`` yields
for the reference agent, so ``inverse_conversion_2d`` behaves identically without GPS/IMU.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

import agent_config

# --- RoadOption -> SimLingo command phrasing -----------------------------------------
# carla agents.navigation.local_planner.RoadOption enum values.
ROAD_OPTION_VOID = -1
ROAD_OPTION_LEFT = 1
ROAD_OPTION_RIGHT = 2
ROAD_OPTION_STRAIGHT = 3
ROAD_OPTION_LANEFOLLOW = 4
ROAD_OPTION_CHANGELANELEFT = 5
ROAD_OPTION_CHANGELANERIGHT = 6

# Exact wording the reference agent uses in "command" eval mode (agent_simlingo.py).
MAP_COMMAND = {
    1: "go left at the next intersection",
    2: "go right at the next intersection",
    3: "go straight at the next intersection",
    4: "follow the road",
    5: "do a lane change to the left",
    6: "do a lane change to the right",
}


def decode_frame(jpeg: bytes) -> np.ndarray:
    """Decode one JPEG (garage sends BGR) to an ``(H, W, 3)`` uint8 **BGR** array.

    Kept BGR here: the engine converts BGR->RGB once during preprocessing, matching the
    reference agent's ``tick`` (which also re-encodes to JPEG first — a step the garage
    already performed, so the jpg-compression artifacts the model trained on are present).
    """
    buf = np.frombuffer(jpeg, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("failed to decode camera JPEG")
    return bgr


def pose_to_xy_yaw(pose) -> tuple[np.ndarray, float]:
    """Map a raw CARLA pose ``[x, y, z, roll, pitch, yaw]`` (deg) to ``(xy, yaw_rad)``."""
    xy = np.array([float(pose[0]), float(pose[1])], dtype=np.float64)
    yaw_rad = float(np.deg2rad(float(pose[5])))
    return xy, yaw_rad


def inverse_conversion_2d(point: np.ndarray, translation: np.ndarray, yaw: float) -> np.ndarray:
    """Project a world 2D point into the ego frame (ports transfuser_utils.inverse_conversion_2d)."""
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return rotation.T @ (np.asarray(point, dtype=np.float64) - np.asarray(translation, dtype=np.float64))


def _rotation_2d(yaw: float) -> np.ndarray:
    return np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])


def ego_to_world_2d(points, translation, yaw: float) -> np.ndarray:
    """Lift ego-frame ``[N, 2]`` points into world coordinates.

    The exact inverse of :func:`world_to_ego_2d`, which is the only property that matters:
    a plan is anchored with one and read back with the other, so the pair round-trips
    regardless of which yaw sign convention the pose arrived in.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return pts @ _rotation_2d(yaw).T + np.asarray(translation, dtype=np.float64)


def world_to_ego_2d(points, translation, yaw: float) -> np.ndarray:
    """Project world ``[N, 2]`` points into the ego frame (batched inverse_conversion_2d)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return (pts - np.asarray(translation, dtype=np.float64)) @ _rotation_2d(yaw)


# --- Navigation: client-side route follower ------------------------------------------

class RouteFollower:
    """Ports the reference ``RoutePlanner`` (nav_planner.py): pops passed waypoints and
    returns the next target waypoint + its RoadOption, from the dense route + ego xy.

    Fed the garage's ``route_waypoints.json`` (dense pre-downsample route). The
    ``min_distance`` pop logic keeps the returned target ~``min_distance`` m ahead
    regardless of route density, so the coarser leaderboard-plan spacing the reference
    agent used is not required for parity.
    """

    def __init__(self, waypoints_xy, road_options, min_distance: float = 7.5, max_distance: float = 50.0):
        self.min_distance = float(min_distance)
        self.max_distance = float(max_distance)
        self.route: deque = deque()
        for xy, opt in zip(waypoints_xy, road_options):
            self.route.append((np.asarray(xy, dtype=np.float64), int(opt)))

        self.route_distances: deque = deque()
        self.route_distances.append(0.0)
        for i in range(1, len(self.route)):
            diff = self.route[i][0] - self.route[i - 1][0]
            self.route_distances.append(float((diff[0] ** 2 + diff[1] ** 2) ** 0.5))

    def run_step(self, ego_xy: np.ndarray):
        """Advance past reached waypoints; return ``(target_xy, target_opt, next_xy, next_opt)``."""
        ego_xy = np.asarray(ego_xy, dtype=np.float64)[:2]

        if len(self.route) > 2:
            to_pop = 0
            farthest_in_range = -np.inf
            cumulative_distance = 0.0
            for i in range(1, len(self.route)):
                if cumulative_distance > self.max_distance:
                    break
                cumulative_distance += self.route_distances[i]
                diff = self.route[i][0] - ego_xy
                distance = float((diff[0] ** 2 + diff[1] ** 2) ** 0.5)
                if farthest_in_range < distance <= self.min_distance:
                    farthest_in_range = distance
                    to_pop = i
            for _ in range(to_pop):
                if len(self.route) > 2:
                    self.route.popleft()
                    self.route_distances.popleft()

        # Mirror LingoAgent.tick target selection: index 1 (2 if available) is the target,
        # the following index is the "next" target used for command look-ahead.
        if len(self.route) > 2:
            target_xy, target_opt = self.route[1]
            next_xy, next_opt = self.route[2]
        elif len(self.route) > 1:
            target_xy, target_opt = self.route[1]
            next_xy, next_opt = self.route[1]
        else:
            target_xy, target_opt = self.route[0]
            next_xy, next_opt = self.route[0]
        return target_xy, int(target_opt), next_xy, int(next_opt)


def build_command_prompt_tp(far_command: int, next_far_command: int, dist_to_command: int,
                            last_command: int) -> str:
    """Build the "command" mode prompt fragment (ports LingoAgent.tick, non-LMDrive path)."""
    command = MAP_COMMAND.get(int(far_command), MAP_COMMAND[4])
    next_command = MAP_COMMAND.get(int(next_far_command), MAP_COMMAND[4])

    # Carry a just-finished turn command through the following lane-follow stretch.
    if last_command in (1, 2, 3) and far_command == 4:
        next_command = command
        command = MAP_COMMAND.get(int(last_command), command)

    if command != next_command:
        next_command = f" then {next_command}"
    else:
        next_command = ""

    if far_command == 4:
        return f"Command: {command}{next_command}."
    return f"Command: {command} in {int(dist_to_command)} meter{next_command}."


# --- Output -> control (ports LingoAgent.control_pid / interpolate_waypoints) ---------

# Step ``interpolate_waypoints`` resamples at; also the resolution below which a route
# point is indistinguishable from the ego's own position.
_ARC_STEP_M = 0.1


def interpolate_waypoints(waypoints: np.ndarray) -> np.ndarray:
    """Resample a waypoint polyline to points ~0.1 m apart (verbatim port)."""
    waypoints = np.asarray(waypoints, dtype=np.float64).copy()
    waypoints = np.concatenate((np.zeros_like(waypoints[:1]), waypoints))
    shift = np.roll(waypoints, 1, axis=0)
    shift[0] = shift[1]

    dists = np.linalg.norm(waypoints - shift, axis=1)
    dists = np.cumsum(dists)
    dists += np.arange(0, len(dists)) * 1e-4  # keep strictly increasing

    interp = PchipInterpolator(dists, waypoints, axis=0)
    x = np.arange(0.1, dists[-1], 0.1)
    interp_points = interp(x)
    if interp_points.shape[0] == 0:
        interp_points = waypoints[None, -1]
    return interp_points


# --- Executing one plan across several ticks ------------------------------------------
#
# A plan is a queue on two different axes. The route head emits 20 points 1 m apart, so
# what the ego has "used up" is arc length; the speed head emits samples on a fixed time
# grid, so what it has used up is time. Both are dropped from the front as the plan ages,
# leaving only the part of it that is still in the ego's future.


def remaining_route(route_waypoints) -> np.ndarray:
    """Drop the path points the ego has already driven past.

    ``interpolate_waypoints`` parameterises by arc length from a prepended origin, and the
    lateral PID indexes that array as "n x 0.1 m ahead of me". The polyline handed to it
    therefore has to start at the ego: several ticks into a plan the leading points sit
    behind the car, and keeping them would pad the arc length with a backwards segment and
    quietly shorten the controller's lookahead.

    A point within one resampling step of the ego counts as *here* rather than behind.
    That tolerance is not cosmetic: the model's own first route point lands a couple of
    centimetres either side of the origin, so testing the sign alone would drop a metre of
    path from every freshly predicted plan and make an un-aged plan resample differently
    from the raw model output.
    """
    pts = np.asarray(route_waypoints, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return pts
    nearest = int(np.argmin(np.linalg.norm(pts, axis=1)))
    if pts[nearest, 0] < -_ARC_STEP_M and nearest + 1 < len(pts):
        nearest += 1
    return pts[nearest:]


def remaining_speed_wps(speed_waypoints, elapsed_s: float) -> np.ndarray:
    """Drop the speed waypoints whose timestamp has already passed."""
    wps = np.asarray(speed_waypoints, dtype=np.float64).reshape(-1, 2)
    consumed = int(np.floor(elapsed_s / agent_config.SPEED_WP_DT_S + 1e-9))
    return wps[min(consumed, len(wps)):]


def _sample_plan_xy(speed_waypoints: np.ndarray, t: float) -> np.ndarray:
    """Position on the speed plan at ``t`` seconds after it was predicted.

    Sample k sits at ``(k + 1) * SPEED_WP_DT_S``; the plan's own origin pins t=0, so the
    grid is complete from zero. Past the horizon the final planned velocity is carried
    forward — a replan interval near the horizon leaves the last ticks of a chunk with no
    samples left to difference, and holding the planned speed degrades better there than
    collapsing to zero (which the brake rule would read as "stop now").
    """
    dt = agent_config.SPEED_WP_DT_S
    points = np.vstack([np.zeros((1, 2)), speed_waypoints])
    times = np.arange(len(points)) * dt
    if t <= times[-1]:
        return np.array([np.interp(t, times, points[:, 0]), np.interp(t, times, points[:, 1])])
    return points[-1] + (points[-1] - points[-2]) / dt * (t - times[-1])


def desired_speed_from_plan(speed_waypoints, elapsed_s: float = 0.0) -> float:
    """Speed the plan asks for at ``elapsed_s`` into its execution.

    The head predicts positions on a time grid, so the speed it is asking for is the
    distance between two of those samples. The reference agent differences the 0.25 s and
    0.75 s samples; running one plan for several ticks slides that same 0.5 s window
    forward, which is the whole of what makes this time-based. Distances survive the
    ego->world->ego round trip unchanged, so this reads the plan in its own frame.
    """
    wps = np.asarray(speed_waypoints, dtype=np.float64).reshape(-1, 2)
    dt = agent_config.SPEED_WP_DT_S
    t1, t2 = elapsed_s + dt, elapsed_s + 3.0 * dt
    span = _sample_plan_xy(wps, t2) - _sample_plan_xy(wps, t1)
    return float(np.linalg.norm(span) / (t2 - t1))


def waypoints_to_control(route_waypoints: np.ndarray, speed_waypoints: np.ndarray,
                         speed: float, speed_controller, turn_controller,
                         elapsed_s: float = 0.0):
    """Convert model waypoints to ``(steer, throttle, brake)`` (ports LingoAgent.control_pid).

    ``route_waypoints`` / ``speed_waypoints`` are ``[N, 2]`` numpy arrays (the model's
    ``pred_route`` / ``pred_speed_wps``), the route re-expressed in the **current** ego
    frame. ``elapsed_s`` is how far into the plan this tick is; at 0 — every tick, for the
    per-tick agent — this reduces exactly to the reference controller. ``speed`` is the
    measured ego speed (m/s). ``speed_controller`` is a ``PIDController`` and
    ``turn_controller`` a ``LateralPIDController`` — both stateful across ticks, reset per
    episode by the engine, and both stepped every tick so that however old the plan is, the
    tracking of it stays closed-loop on the speed actually measured.
    """
    desired_speed = desired_speed_from_plan(speed_waypoints, elapsed_s)

    brake = (desired_speed < agent_config.BRAKE_SPEED) or (
        (speed / desired_speed) > agent_config.BRAKE_RATIO if desired_speed > 0 else True
    )

    delta = float(np.clip(desired_speed - speed, 0.0, agent_config.CLIP_DELTA))
    throttle = speed_controller.step(delta)
    throttle = float(np.clip(throttle, 0.0, agent_config.CLIP_THROTTLE))
    throttle = throttle if not brake else 0.0

    route_interp = interpolate_waypoints(remaining_route(route_waypoints))
    steer = turn_controller.step(route_interp, speed)
    steer = float(np.clip(steer, -1.0, 1.0))
    steer = round(steer, 3)

    return steer, throttle, float(brake), desired_speed
