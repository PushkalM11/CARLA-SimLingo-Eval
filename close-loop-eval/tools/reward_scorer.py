"""Realized reward terms for close-loop routes, aggregated per replan rollout.

Scores what the ego *actually did* — no branching, no re-simulation. Every term is a
per-tick quantity read off the artifacts a run already writes (``boxes/``,
``measurements/``, ``expert/``, ``inferences.jsonl``, ``simulation_results.json``), so
completed runs can be scored without CARLA and without re-driving them.

The terms, and what each is for:

``ttc_s``
    Time to collision: at this tick, if every agent held its current velocity, how long
    until the ego's footprint touches someone's. This is *deliberately* blind to the
    reactions the realized rollout does contain — that is the point of a surrogate safety
    measure. Scoring only realized outcomes rewards a policy that cuts off traffic and is
    saved by the Traffic Manager braking; TTC is the term that catches it. ``None`` means
    no conflict within the horizon.

``clearance_m`` / ``bbox_overlap``
    Bounding-box intersection with surrounding actors at tau=0. ``clearance_m`` (exact
    OBB-to-OBB gap) is the graded version and the one that carries gradient. Note that a
    crashed ego resting against another car reports overlap on *every* subsequent tick, so
    the rollup counts contiguous *onsets*, not ticks.

``collision_event``
    Ground truth, not geometry: the leaderboard's own collision detector, parsed out of
    ``simulation_results.json`` and localised to the tick whose ``pos_global`` is nearest
    the reported impact point. Use this to validate ``bbox_overlap`` — the two should agree
    on count, and disagreement means the geometric proxy needs tuning.

``drivable`` / ``lane_departure`` / ``route_offset_m``
    Drivable-area compliance. ``drivable`` is the lane type the ego stands on, which the
    commentator already records; ``lane_departure`` marks the tick it stops being
    ``Driving``. ``route_offset_m`` is the graded companion: lateral distance from the
    expert's densified route. That is deviation from the *intended path*, not from the lane
    centre — a true centreline offset needs a map query no artifact carries today, so the
    leaderboard's route-level ``outside_route_lanes`` metres/percent is reported alongside.

``route_ade_m`` / ``speed_wps_ade_m``
    Closeness to the expert, at the inference frame only (the replan tick), where both
    sides emit ego-BEV trajectories in the same frame and with the same point count.

Rollouts are grouped by ``plan_seq`` — the seq of the replan tick that produced the plan —
so one group is exactly one plan's execution window (20 ticks at the 1.0 s interval).

Run::

    python3 close-loop-eval/tools/reward_scorer.py --route-dir <route_dir>
    python3 close-loop-eval/tools/reward_scorer.py --route-dir <route_dir> --rollouts 20
    python3 close-loop-eval/tools/reward_scorer.py --sweep-dir close-loop-eval/outputs/<run_name>
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import re

import numpy as np

# Box classes that are physical obstacles. Traffic lights / landmarks / weather ride in
# the same file but have no footprint to hit.
OBSTACLE_CLASSES = ("car", "walker", "pedestrian", "static", "static_trafficwarning")

# Surrogate-safety horizon. A 0.9 s horizon is only an "about to hit" detector; 3 s at
# 0.1 s steps is the usual range in the TTC literature and leaves room for a hinge.
DEFAULT_TTC_HORIZON_S = 3.0
DEFAULT_TTC_STEP_S = 0.1

# Below this the tick counts as a TTC violation in the rollout aggregate.
TTC_THRESHOLD_S = 2.0

# How near a tick's ego position must be to a reported impact point to own that event.
INFRACTION_MATCH_RADIUS_M = 6.0


# --- geometry (2D oriented boxes, all in the ego frame) -------------------------------


def _corners(cx: float, cy: float, yaw: float, ex: float, ey: float) -> np.ndarray:
    """Four corners of an oriented box. ``ex``/``ey`` are half-extents (CARLA convention)."""
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    local = np.array([[ex, ey], [ex, -ey], [-ex, -ey], [-ex, ey]])
    rot = np.array([[cos_y, -sin_y], [sin_y, cos_y]])
    return local @ rot.T + np.array([cx, cy])


def _edge_normals(poly: np.ndarray) -> np.ndarray:
    edges = np.roll(poly, -1, axis=0) - poly
    normals = np.stack([-edges[:, 1], edges[:, 0]], axis=1)
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def boxes_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis test for two convex polygons (2D; the ground plane is enough)."""
    for axes in (_edge_normals(a), _edge_normals(b)):
        proj_a, proj_b = a @ axes.T, b @ axes.T
        if np.any((proj_a.max(0) < proj_b.min(0)) | (proj_b.max(0) < proj_a.min(0))):
            return False
    return True


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom == 0.0 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def boxes_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Exact gap between two convex polygons; 0 if they overlap.

    For disjoint convex polygons the closest pair is always vertex-to-edge (or
    vertex-to-vertex, which point-to-segment covers), so checking every vertex of each
    against every edge of the other is exact — no GJK needed at this size.
    """
    if boxes_overlap(a, b):
        return 0.0
    best = math.inf
    for source, target in ((a, b), (b, a)):
        for point in source:
            for i in range(len(target)):
                best = min(best, _point_segment_distance(point, target[i], target[(i + 1) % len(target)]))
    return best


# --- per-tick terms -------------------------------------------------------------------


def _ego_and_actors(boxes: list[dict]) -> tuple[dict | None, list[dict], dict | None]:
    ego = None
    ego_info = None
    actors = []
    for entry in boxes:
        cls = entry.get("class")
        if cls == "ego_car":
            ego = entry
        elif cls == "ego_info":
            ego_info = entry
        elif cls in OBSTACLE_CLASSES:
            actors.append(entry)
    return ego, actors, ego_info


def time_to_collision(ego: dict, actors: list[dict], horizon_s: float,
                      step_s: float) -> tuple[float, int | None]:
    """First time the constant-velocity forward projections overlap, else ``inf``.

    Everything is already in the ego frame, so the ego rolls along +x at its own speed
    with yaw fixed and each actor rolls along its own heading — the same constant-velocity
    assumption made by a short-horizon TTC detector, evaluated over a longer horizon and
    read out as a time rather than a boolean.
    """
    if not actors:
        return math.inf, None

    ego_ex, ego_ey = float(ego["extent"][0]), float(ego["extent"][1])
    ego_speed = float(ego.get("speed") or 0.0)
    ego_radius = math.hypot(ego_ex, ego_ey)

    prepared = []
    for actor in actors:
        ax, ay = float(actor["position"][0]), float(actor["position"][1])
        yaw = float(actor["yaw"])
        speed = float(actor.get("speed") or 0.0)
        ex, ey = float(actor["extent"][0]), float(actor["extent"][1])
        prepared.append(
            (ax, ay, math.cos(yaw) * speed, math.sin(yaw) * speed, yaw, ex, ey,
             math.hypot(ex, ey), int(actor.get("id", -1)))
        )

    num_steps = int(round(horizon_s / step_s))
    for k in range(num_steps + 1):
        tau = k * step_s
        ego_cx = ego_speed * tau
        ego_box = _corners(ego_cx, 0.0, 0.0, ego_ex, ego_ey)
        for ax, ay, vx, vy, yaw, ex, ey, radius, actor_id in prepared:
            cx, cy = ax + vx * tau, ay + vy * tau
            # Enclosing-circle prefilter: skips the SAT test for the many actors that
            # cannot possibly touch at this tau.
            if math.hypot(cx - ego_cx, cy) > ego_radius + radius:
                continue
            if boxes_overlap(ego_box, _corners(cx, cy, yaw, ex, ey)):
                return tau, actor_id
    return math.inf, None


def nearest_actor_gap(ego: dict, actors: list[dict]) -> tuple[float, int | None]:
    """Smallest current OBB-to-OBB gap and which actor owns it (0.0 == intersecting)."""
    if not actors:
        return math.inf, None

    ego_ex, ego_ey = float(ego["extent"][0]), float(ego["extent"][1])
    ego_box = _corners(0.0, 0.0, 0.0, ego_ex, ego_ey)
    ego_radius = math.hypot(ego_ex, ego_ey)

    best, best_id = math.inf, None
    for actor in actors:
        ax, ay = float(actor["position"][0]), float(actor["position"][1])
        ex, ey = float(actor["extent"][0]), float(actor["extent"][1])
        # Centre distance minus both circumradii lower-bounds the true gap, so an actor
        # that cannot beat the incumbent is skipped before the exact test.
        if math.hypot(ax, ay) - ego_radius - math.hypot(ex, ey) > best:
            continue
        gap = boxes_gap(ego_box, _corners(ax, ay, float(actor["yaw"]), ex, ey))
        if gap < best:
            best, best_id = gap, int(actor.get("id", -1))
    return best, best_id


def route_lateral_offset(route_xy) -> float:
    """Lateral distance from the ego to the expert's densified route polyline."""
    pts = np.asarray(route_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return float("nan")
    if len(pts) == 1:
        return float(np.linalg.norm(pts[0]))
    origin = np.zeros(2)
    return float(
        min(_point_segment_distance(origin, pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    )


def trajectory_errors(inference: dict, expert: dict) -> dict:
    """ADE + MSE between the model's plan and the expert's, at the inference frame.

    Both sides are ego-BEV at this tick: ``pred_route`` on a replan tick is the raw head
    output (its first point sits on the origin, so ``remaining_route`` drops nothing), and
    the commentator writes ``expert_route`` in the same frame and the same point count.
    """
    out: dict[str, float | None] = {}
    for pred_key, exp_key, name in (
        ("pred_route", "expert_route", "route"),
        ("pred_speed_wps", "expert_speed_wps", "speed_wps"),
    ):
        pred = np.asarray(inference.get(pred_key) or [], dtype=np.float64).reshape(-1, 2)
        gold = np.asarray(expert.get(exp_key) or [], dtype=np.float64).reshape(-1, 2)
        if len(pred) == 0 or len(gold) == 0 or len(pred) != len(gold):
            out[f"{name}_ade_m"] = None
            out[f"{name}_mse"] = None
            continue
        diff = pred - gold
        out[f"{name}_ade_m"] = float(np.linalg.norm(diff, axis=1).mean())
        out[f"{name}_mse"] = float((diff ** 2).sum(axis=1).mean())
    return out


# --- leaderboard infractions (the ground-truth detectors) -----------------------------

_LOCATION_RE = re.compile(r"x=(-?[\d.]+),\s*y=(-?[\d.]+)")
_ACTOR_ID_RE = re.compile(r"id=(\d+)")
_OUTSIDE_LANES_RE = re.compile(r"about ([\d.]+) meters \(([\d.]+)%")

# Infraction keys that describe a discrete event at a place on the map.
_COLLISION_KEYS = ("collisions_vehicle", "collisions_pedestrian", "collisions_layout")
_LOCATED_EVENT_KEYS = _COLLISION_KEYS + ("red_light", "stop_infraction", "route_dev",
                                         "vehicle_blocked")


def load_infractions(route_dir: str, results_path: str | None = None) -> dict:
    """Parse ``simulation_results.json`` into located events + route-level lane metrics.

    The leaderboard runs CARLA's real collision sensor and its own
    ``OutsideRouteLanesTest``; both are ground truth against which the geometric terms
    above are only proxies. Events carry a world impact point, which is what lets them be
    pinned to a tick.

    ``results_path`` overrides the in-route-dir lookup. The sweep scripts point
    ``--checkpoint`` at the route dir itself (one record, no ambiguity), but the benchmark
    drivers keep theirs in a shared ``res/<route_id>_res.json``, so those callers pass the
    path explicitly.
    """
    path = results_path or os.path.join(route_dir, "simulation_results.json")
    empty = {"events": [], "outside_route_lanes_m": None, "outside_route_lanes_pct": None,
             "score_composed": None, "score_route": None, "score_penalty": None,
             "status": None}
    if not os.path.exists(path):
        return empty
    try:
        with open(path) as handle:
            records = json.load(handle)["_checkpoint"]["records"]
    except (KeyError, IndexError, json.JSONDecodeError):
        return empty
    if not records:
        return empty
    if len(records) > 1:
        # Every close-loop driver writes one checkpoint per route, so this means the file
        # is shared across routes and the first record is not necessarily this one's.
        print(f"[reward] {path} holds {len(records)} records; scoring against the first")

    record = records[0]
    infractions = record.get("infractions", {}) or {}
    scores = record.get("scores", {}) or {}

    events = []
    for key in _LOCATED_EVENT_KEYS:
        for message in infractions.get(key, []) or []:
            location = _LOCATION_RE.search(message)
            actor_id = _ACTOR_ID_RE.search(message)
            events.append(
                {
                    "kind": key,
                    "is_collision": key in _COLLISION_KEYS,
                    "x": float(location.group(1)) if location else None,
                    "y": float(location.group(2)) if location else None,
                    "actor_id": int(actor_id.group(1)) if actor_id else None,
                    "message": message,
                }
            )

    outside_m = outside_pct = None
    for message in infractions.get("outside_route_lanes", []) or []:
        match = _OUTSIDE_LANES_RE.search(message)
        if match:
            outside_m, outside_pct = float(match.group(1)), float(match.group(2))

    return {
        "events": events,
        "outside_route_lanes_m": outside_m,
        "outside_route_lanes_pct": outside_pct,
        "score_composed": scores.get("score_composed"),
        "score_route": scores.get("score_route"),
        "score_penalty": scores.get("score_penalty"),
        "status": record.get("status"),
    }


def localize_events(events: list[dict], ticks: list[dict]) -> None:
    """Attach each located infraction to the tick whose ego position is nearest it.

    The leaderboard reports *where* an infraction happened, never *when*, so the tick is
    recovered from the ego's own trajectory. A match further than
    ``INFRACTION_MATCH_RADIUS_M`` is left unassigned rather than pinned to a wrong tick —
    it still counts in the route-level totals.
    """
    positions = np.array(
        [t["pos_global"][:2] if t.get("pos_global") else [np.nan, np.nan] for t in ticks],
        dtype=np.float64,
    )
    for event in events:
        event["step"] = None
        if event["x"] is None or not len(positions):
            continue
        distances = np.linalg.norm(positions - np.array([event["x"], event["y"]]), axis=1)
        if np.all(np.isnan(distances)):
            continue
        index = int(np.nanargmin(distances))
        if distances[index] <= INFRACTION_MATCH_RADIUS_M:
            event["step"] = ticks[index]["step"]
            event["match_distance_m"] = round(float(distances[index]), 2)


def _count_onsets(flags: list[bool]) -> int:
    """Number of contiguous ``True`` runs — one crash counted once, not once per tick."""
    return sum(1 for i, flag in enumerate(flags) if flag and (i == 0 or not flags[i - 1]))


# --- artifact loading -----------------------------------------------------------------


def load_pretty_jsonl(path: str) -> list[dict]:
    """Read a JSONL file whose records are pretty-printed across several lines."""
    records, buffer = [], ""
    with open(path) as handle:
        for line in handle:
            buffer += line
            try:
                records.append(json.loads(buffer))
            except json.JSONDecodeError:
                continue
            buffer = ""
    return records


def _load_maybe_gzip(path: str) -> dict | list | None:
    for candidate in (path, path + ".gz"):
        if not os.path.exists(candidate):
            continue
        opener = gzip.open if candidate.endswith(".gz") else open
        with opener(candidate, "rt") as handle:
            return json.load(handle)
    return None


def score_route_dir(route_dir: str, horizon_s: float = DEFAULT_TTC_HORIZON_S,
                    step_s: float = DEFAULT_TTC_STEP_S,
                    results_path: str | None = None) -> dict | None:
    """Score every tick of one route dir; write ``rewards.jsonl`` + ``rewards.json``."""
    inference_path = os.path.join(route_dir, "inferences.jsonl")
    if not os.path.exists(inference_path):
        print(f"[reward] skip {route_dir}: no inferences.jsonl")
        return None

    inferences = load_pretty_jsonl(inference_path)
    if not inferences:
        print(f"[reward] skip {route_dir}: inferences.jsonl is empty")
        return None

    ticks: list[dict] = []
    previous_lane: tuple | None = None
    for inference in inferences:
        step = int(inference["step"])
        boxes = _load_maybe_gzip(os.path.join(route_dir, "boxes", f"{step:06d}.json"))
        measurement = _load_maybe_gzip(os.path.join(route_dir, "measurements", f"{step:06d}.json"))
        expert = _load_maybe_gzip(os.path.join(route_dir, "expert", f"{step:06d}.json"))
        if boxes is None:
            continue

        ego, actors, ego_info = _ego_and_actors(boxes)
        if ego is None:
            continue
        ego_info = ego_info or {}

        ttc, ttc_actor = time_to_collision(ego, actors, horizon_s, step_s)
        clearance, clearance_actor = nearest_actor_gap(ego, actors)
        lane_type = ego_info.get("lane_type_str")
        lane_key = (ego_info.get("road_id"), ego_info.get("lane_id"))

        record = {
            "step": step,
            "seq": inference.get("seq"),
            "plan_seq": inference.get("plan_seq"),
            "replanned": bool(inference.get("replanned")),
            "speed_mps": inference.get("speed_mps"),
            # Safety margin under a no-reaction assumption.
            "ttc_s": None if math.isinf(ttc) else round(ttc, 3),
            "ttc_actor_id": ttc_actor,
            # Realized proximity, reactions included.
            "clearance_m": None if math.isinf(clearance) else round(clearance, 3),
            "clearance_actor_id": clearance_actor,
            "bbox_overlap": bool(clearance == 0.0),
            # Filled in from the leaderboard's own detector once ticks are localized.
            "collision_event": False,
            "collision_actor_id": None,
            # Drivable-area compliance / lane departure.
            "lane_type": lane_type,
            "drivable": None if lane_type is None else bool(lane_type == "Driving"),
            "lane_departure": None if lane_type is None else bool(lane_type != "Driving"),
            "in_junction": ego_info.get("is_in_junction"),
            "road_id": ego_info.get("road_id"),
            "lane_id": ego_info.get("lane_id"),
            "lane_changed": bool(previous_lane is not None and lane_key != previous_lane),
            "route_offset_m": (
                round(route_lateral_offset(measurement["route"]), 3)
                if measurement and measurement.get("route") else None
            ),
            "pos_global": (measurement or {}).get("pos_global"),
        }
        previous_lane = lane_key
        # Only the replan tick has a model plan and an expert plan in a shared frame.
        if record["replanned"] and expert:
            record.update(trajectory_errors(inference, expert))
        ticks.append(record)

    if not ticks:
        print(f"[reward] skip {route_dir}: no scorable ticks")
        return None

    infractions = load_infractions(route_dir, results_path)
    localize_events(infractions["events"], ticks)
    by_step = {t["step"]: t for t in ticks}
    for event in infractions["events"]:
        if event["step"] is not None and event["is_collision"]:
            by_step[event["step"]]["collision_event"] = True
            by_step[event["step"]]["collision_actor_id"] = event["actor_id"]

    rollouts = aggregate_rollouts(ticks)
    summary = summarize(route_dir, ticks, rollouts, infractions)

    with open(os.path.join(route_dir, "rewards.jsonl"), "w") as handle:
        for record in ticks:
            handle.write(json.dumps(record) + "\n")
    with open(os.path.join(route_dir, "rewards.json"), "w") as handle:
        json.dump(
            {"summary": summary, "infractions": infractions, "rollouts": rollouts},
            handle, indent=2,
        )
    return summary


def _finite(values) -> list[float]:
    return [v for v in values if v is not None]


def aggregate_rollouts(ticks: list[dict]) -> list[dict]:
    """Collapse ticks into one record per plan — the 1 s rollout the reward scores."""
    groups: dict[int, list[dict]] = {}
    for tick in ticks:
        groups.setdefault(tick["plan_seq"], []).append(tick)

    rollouts = []
    for plan_seq in sorted(groups):
        group = groups[plan_seq]
        ttcs = _finite([t["ttc_s"] for t in group])
        clearances = _finite([t["clearance_m"] for t in group])
        offsets = _finite([t["route_offset_m"] for t in group])
        drivable_known = [t["drivable"] for t in group if t["drivable"] is not None]
        positions = [t["pos_global"] for t in group if t["pos_global"]]
        inference_tick = next((t for t in group if t["replanned"]), None)

        distance_m = 0.0
        if len(positions) > 1:
            deltas = np.diff(np.asarray(positions, dtype=np.float64), axis=0)
            distance_m = float(np.linalg.norm(deltas, axis=1).sum())

        rollouts.append(
            {
                "plan_seq": plan_seq,
                "step_start": group[0]["step"],
                "step_end": group[-1]["step"],
                "num_ticks": len(group),
                "min_ttc_s": min(ttcs) if ttcs else None,
                "num_ticks_ttc_violation": sum(1 for v in ttcs if v < TTC_THRESHOLD_S),
                "min_clearance_m": min(clearances) if clearances else None,
                "num_bbox_overlap_ticks": sum(1 for t in group if t["bbox_overlap"]),
                "num_collision_events": sum(1 for t in group if t["collision_event"]),
                "frac_ticks_off_drivable": (
                    1.0 - sum(drivable_known) / len(drivable_known) if drivable_known else None
                ),
                "num_lane_departure_ticks": sum(1 for t in group if t["lane_departure"]),
                "num_lane_changes": sum(1 for t in group if t["lane_changed"]),
                "max_route_offset_m": max(offsets) if offsets else None,
                # One value per rollout: the plan is scored against the expert where it
                # was made, not at every tick that re-uses it.
                "route_ade_m": (inference_tick or {}).get("route_ade_m"),
                "speed_wps_ade_m": (inference_tick or {}).get("speed_wps_ade_m"),
                "route_mse": (inference_tick or {}).get("route_mse"),
                "speed_wps_mse": (inference_tick or {}).get("speed_wps_mse"),
                # Progress context: "no collision" reads very differently for a rollout
                # that covered 12 m than for one that never moved.
                "distance_m": round(distance_m, 3),
                "mean_speed_mps": float(np.mean([t["speed_mps"] or 0.0 for t in group])),
            }
        )
    return rollouts


def summarize(route_dir: str, ticks: list[dict], rollouts: list[dict],
              infractions: dict) -> dict:
    ttcs = _finite([t["ttc_s"] for t in ticks])
    clearances = _finite([t["clearance_m"] for t in ticks])
    offsets = _finite([t["route_offset_m"] for t in ticks])
    drivable_known = [t["drivable"] for t in ticks if t["drivable"] is not None]
    route_ades = _finite([r["route_ade_m"] for r in rollouts])
    speed_ades = _finite([r["speed_wps_ade_m"] for r in rollouts])

    return {
        "route_dir": route_dir,
        "scenario": os.path.basename(route_dir),
        "case": os.path.basename(os.path.dirname(route_dir)),
        "num_ticks": len(ticks),
        "num_rollouts": len(rollouts),
        "min_ttc_s": min(ttcs) if ttcs else None,
        "mean_ttc_s": float(np.mean(ttcs)) if ttcs else None,
        "frac_ticks_ttc_violation": (
            sum(1 for v in ttcs if v < TTC_THRESHOLD_S) / len(ticks) if ticks else 0.0
        ),
        "min_clearance_m": min(clearances) if clearances else None,
        # Onsets, not ticks: a crashed ego resting against a car overlaps forever.
        "num_bbox_overlap_onsets": _count_onsets([t["bbox_overlap"] for t in ticks]),
        "num_bbox_overlap_ticks": sum(1 for t in ticks if t["bbox_overlap"]),
        "num_collision_events": sum(1 for e in infractions["events"] if e["is_collision"]),
        "frac_ticks_off_drivable": (
            1.0 - sum(drivable_known) / len(drivable_known) if drivable_known else 0.0
        ),
        "num_lane_departure_onsets": _count_onsets([bool(t["lane_departure"]) for t in ticks]),
        "num_lane_changes": sum(1 for t in ticks if t["lane_changed"]),
        "outside_route_lanes_m": infractions["outside_route_lanes_m"],
        "outside_route_lanes_pct": infractions["outside_route_lanes_pct"],
        "max_route_offset_m": max(offsets) if offsets else None,
        "mean_route_ade_m": float(np.mean(route_ades)) if route_ades else None,
        "mean_speed_wps_ade_m": float(np.mean(speed_ades)) if speed_ades else None,
        "total_distance_m": round(sum(r["distance_m"] for r in rollouts), 1),
        # Leaderboard's own verdict, for validating the terms above against the score.
        "score_composed": infractions["score_composed"],
        "score_penalty": infractions["score_penalty"],
        "status": infractions["status"],
    }


# --- tables ---------------------------------------------------------------------------


def _cell(value, spec: str = "6.2f") -> str:
    if value is None:
        return "    --"
    if isinstance(value, float):
        return f"{value:{spec}}"
    return str(value)


def print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    """Print a fixed-width table sized to its widest cell per column."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    rule = "-+-".join("-" * w for w in widths)

    print(f"\n{title}")
    print(rule)
    print(" | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    print(rule)
    for row in rows:
        print(" | ".join(cell.rjust(widths[i]) for i, cell in enumerate(row)))
    print(rule)


ROUTE_HEADERS = [
    "case", "scenario", "ticks", "rolls", "minTTC", "meanTTC", "TTC<2s",
    "minClr", "bboxHit", "collEv", "offDrv", "laneDep", "laneChg", "outLn_m",
    "rtADE", "spADE", "dist_m", "DS",
]


def route_row(summary: dict) -> list[str]:
    return [
        summary["case"],
        summary["scenario"],
        str(summary["num_ticks"]),
        str(summary["num_rollouts"]),
        _cell(summary["min_ttc_s"]),
        _cell(summary["mean_ttc_s"]),
        _cell(summary["frac_ticks_ttc_violation"], "6.3f"),
        _cell(summary["min_clearance_m"]),
        str(summary["num_bbox_overlap_onsets"]),
        str(summary["num_collision_events"]),
        _cell(summary["frac_ticks_off_drivable"], "6.3f"),
        str(summary["num_lane_departure_onsets"]),
        str(summary["num_lane_changes"]),
        _cell(summary["outside_route_lanes_m"]),
        _cell(summary["mean_route_ade_m"]),
        _cell(summary["mean_speed_wps_ade_m"]),
        _cell(summary["total_distance_m"], "7.1f"),
        _cell(summary["score_composed"]),
    ]


ROLLOUT_HEADERS = [
    "plan", "steps", "n", "minTTC", "TTC<2s", "minClr", "bbox", "coll",
    "offDrv", "laneDep", "maxOff", "rtADE", "spADE", "rtMSE", "dist_m", "spd",
]


def rollout_row(rollout: dict) -> list[str]:
    return [
        str(rollout["plan_seq"]),
        f"{rollout['step_start']}-{rollout['step_end']}",
        str(rollout["num_ticks"]),
        _cell(rollout["min_ttc_s"]),
        str(rollout["num_ticks_ttc_violation"]),
        _cell(rollout["min_clearance_m"]),
        str(rollout["num_bbox_overlap_ticks"]),
        str(rollout["num_collision_events"]),
        _cell(rollout["frac_ticks_off_drivable"], "6.3f"),
        str(rollout["num_lane_departure_ticks"]),
        _cell(rollout["max_route_offset_m"]),
        _cell(rollout["route_ade_m"]),
        _cell(rollout["speed_wps_ade_m"]),
        _cell(rollout["route_mse"]),
        _cell(rollout["distance_m"]),
        _cell(rollout["mean_speed_mps"]),
    ]


def print_rollout_table(route_dir: str, limit: int, worst: bool) -> None:
    """Print the per-rollout reward table for one already-scored route."""
    with open(os.path.join(route_dir, "rewards.json")) as handle:
        rollouts = json.load(handle)["rollouts"]

    ordering = "worst-first by min TTC" if worst else "chronological"
    selected = rollouts
    if worst:
        selected = sorted(
            rollouts,
            key=lambda r: (
                -r["num_collision_events"],
                r["min_ttc_s"] if r["min_ttc_s"] is not None else math.inf,
                r["min_clearance_m"] if r["min_clearance_m"] is not None else math.inf,
            ),
        )
    if limit > 0:
        selected = selected[:limit]

    print_table(
        f"Per-rollout rewards — {os.path.basename(route_dir)} "
        f"({len(selected)} of {len(rollouts)} rollouts, {ordering})",
        ROLLOUT_HEADERS,
        [rollout_row(r) for r in selected],
    )


LEGEND = """
Legend
  minTTC/meanTTC  time to collision (s), constant-velocity projection; blank = no conflict in horizon
  TTC<2s          fraction of ticks whose TTC is under the 2 s threshold
  minClr          smallest exact OBB-to-OBB gap to any actor (m); 0 == footprints intersecting
  bboxHit/bbox    geometric overlap — onsets per route, ticks per rollout
  collEv/coll     leaderboard collision-sensor events (ground truth; cross-check for bboxHit)
  offDrv          fraction of ticks whose lane type is not Driving
  laneDep         lane-departure onsets (Driving -> non-Driving)
  laneChg         road_id/lane_id transitions
  outLn_m         leaderboard OutsideRouteLanes metres
  maxOff          largest lateral offset from the expert's route (m)
  rtADE/spADE     mean ADE to the expert route / speed waypoints at the inference frame (m)
  DS              leaderboard score_composed
"""


# --- CLI ------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--route-dir", action="append", default=[],
                        help="a single route output dir (repeatable)")
    parser.add_argument("--sweep-dir",
                        help="a run dir laid out as <sweep>/<case>/<scenario>/")
    parser.add_argument("--results-json",
                        help="leaderboard checkpoint, when it is not in the route dir "
                             "(single --route-dir only)")
    parser.add_argument("--rollouts", type=int, default=0,
                        help="also print the per-rollout table, N rows (-1 for all)")
    parser.add_argument("--worst", action="store_true",
                        help="order the per-rollout table worst-first instead of by time")
    parser.add_argument("--ttc-horizon-s", type=float, default=DEFAULT_TTC_HORIZON_S)
    parser.add_argument("--ttc-step-s", type=float, default=DEFAULT_TTC_STEP_S)
    args = parser.parse_args()

    route_dirs = list(args.route_dir)
    if args.sweep_dir:
        route_dirs += sorted(
            os.path.dirname(path)
            for path in glob.glob(os.path.join(args.sweep_dir, "*", "*", "inferences.jsonl"))
        )
    if not route_dirs:
        parser.error("pass --route-dir and/or --sweep-dir")
    if args.results_json and len(route_dirs) > 1:
        parser.error("--results-json names one route's checkpoint; pass a single --route-dir")

    summaries = []
    for route_dir in route_dirs:
        print(f"[reward] scoring {route_dir} ...", flush=True)
        summary = score_route_dir(route_dir, args.ttc_horizon_s, args.ttc_step_s,
                                  args.results_json)
        if summary:
            summaries.append(summary)

    if not summaries:
        return

    print_table("Per-route rewards", ROUTE_HEADERS, [route_row(s) for s in summaries])
    print(LEGEND)

    if args.rollouts:
        for route_dir in (s["route_dir"] for s in summaries):
            print_rollout_table(route_dir, args.rollouts, args.worst)

    if args.sweep_dir:
        out_path = os.path.join(args.sweep_dir, "rewards_summary.json")
        with open(out_path, "w") as handle:
            json.dump(summaries, handle, indent=2)
        print(f"[reward] wrote sweep summary -> {out_path}")


if __name__ == "__main__":
    main()
