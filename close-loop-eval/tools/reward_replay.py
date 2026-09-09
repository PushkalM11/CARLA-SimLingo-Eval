"""Render a reward-analysis video for one scored close-loop route.

Reads what :mod:`reward_scorer` wrote (``rewards.jsonl`` / ``rewards.json``) alongside the
run's own artifacts and renders an mp4 built to answer one question: *why does this tick
score the way it does?* Three panels, all on the same tick:

* **front camera** — the frame the model actually saw, with the tick's headline numbers.
* **BEV** — the ego footprint, every surrounding actor's footprint, the model's planned
  route and the expert's, and — when a conflict exists — the constant-velocity projection
  of the ego and the conflicting actor at the TTC, drawn where they meet. This is the panel
  that shows *what* the TTC number is measuring.
* **traces** — TTC and clearance across the whole route, with collision / overlap /
  lane-departure markers, the current rollout shaded, and a playhead.

Run ``reward_scorer.py`` on the route first — this reads its output rather than
recomputing, so the video and the tables can never disagree.

Run::

    python3 close-loop-eval/tools/reward_replay.py --route-dir <route_dir>
    python3 close-loop-eval/tools/reward_replay.py --route-dir <route_dir> --start 180 --end 340
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os

import cv2
import numpy as np

import reward_scorer as scorer

WIDTH, HEIGHT = 1280, 720
CAMERA_W, CAMERA_H = 840, 420
BEV_W, BEV_H = WIDTH - CAMERA_W, 420
TRACE_TOP = 420
TRACE_H = HEIGHT - TRACE_TOP

# BEV framing: metres of road ahead of the ego that fill the panel height.
BEV_FORWARD_M = 45.0
BEV_EGO_FROM_BOTTOM = 0.16

# Trace ceilings — values above these are clipped so the interesting range stays readable.
TTC_CLIP_S = 5.0
CLEARANCE_CLIP_M = 20.0

BG = (24, 24, 28)
FG = (235, 235, 235)
DIM = (120, 120, 130)
EGO_COLOR = (255, 255, 255)
ACTOR_COLOR = (90, 170, 255)
CONFLICT_COLOR = (60, 60, 255)
PLAN_COLOR = (255, 210, 80)
EXPERT_COLOR = (110, 230, 140)
PROJECTION_COLOR = (90, 90, 255)


def _text(img, message, org, scale=0.46, color=FG, thickness=1) -> None:
    cv2.putText(img, message, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _fmt(value, suffix="", spec=".2f") -> str:
    return "--" if value is None else f"{value:{spec}}{suffix}"


# --- panels ---------------------------------------------------------------------------


class BevView:
    """Maps ego-frame metres to BEV pixels (+x forward is up, +y right is right)."""

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.scale = height * (1.0 - BEV_EGO_FROM_BOTTOM) / BEV_FORWARD_M
        self.cx = width // 2
        self.cy = int(height * (1.0 - BEV_EGO_FROM_BOTTOM))

    def to_px(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        xs = self.cx + pts[:, 1] * self.scale
        ys = self.cy - pts[:, 0] * self.scale
        return np.stack([xs, ys], axis=1).astype(np.int32)

    def box(self, img, cx, cy, yaw, ex, ey, color, thickness=1) -> None:
        corners = scorer._corners(cx, cy, yaw, ex, ey)
        cv2.polylines(img, [self.to_px(corners)], True, color, thickness, cv2.LINE_AA)

    def polyline(self, img, points, color, thickness=2) -> None:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(pts) < 2:
            return
        cv2.polylines(img, [self.to_px(pts)], False, color, thickness, cv2.LINE_AA)


def draw_bev(tick: dict, boxes: list[dict], inference: dict | None,
             expert: dict | None) -> np.ndarray:
    """Ego + actors + both plans + the TTC projection, in the ego frame."""
    img = np.full((BEV_H, BEV_W, 3), BG, dtype=np.uint8)
    view = BevView(BEV_W, BEV_H)

    for radius_m in (10, 20, 30, 40):
        cv2.circle(img, (view.cx, view.cy), int(radius_m * view.scale), (44, 44, 50), 1, cv2.LINE_AA)
        _text(img, f"{radius_m}m", (view.cx + 4, view.cy - int(radius_m * view.scale) + 12),
              0.34, (80, 80, 90))
    cv2.line(img, (view.cx, 0), (view.cx, BEV_H), (44, 44, 50), 1)

    ego, actors, _ = scorer._ego_and_actors(boxes)
    if ego is None:
        return img

    # Both plans, in this tick's ego frame. pred_route is what the controllers tracked.
    if expert and expert.get("expert_route"):
        view.polyline(img, expert["expert_route"], EXPERT_COLOR, 2)
    if inference and inference.get("pred_route"):
        view.polyline(img, inference["pred_route"], PLAN_COLOR, 2)

    ttc_id = tick.get("ttc_actor_id")
    clearance_id = tick.get("clearance_actor_id")
    for actor in actors:
        actor_id = int(actor.get("id", -1))
        conflicting = actor_id == ttc_id and tick.get("ttc_s") is not None
        color = CONFLICT_COLOR if conflicting else ACTOR_COLOR
        view.box(img, actor["position"][0], actor["position"][1], actor["yaw"],
                 actor["extent"][0], actor["extent"][1], color, 2 if conflicting else 1)
        if actor_id == clearance_id and tick.get("clearance_m") is not None:
            px = view.to_px([[actor["position"][0], actor["position"][1]]])[0]
            _text(img, f"{tick['clearance_m']:.1f}m", (px[0] + 6, px[1]), 0.38, (200, 200, 210))

    # Where the conflict actually happens: both footprints rolled forward to the TTC.
    ttc = tick.get("ttc_s")
    if ttc is not None and ttc_id is not None:
        ego_speed = float(ego.get("speed") or 0.0)
        view.box(img, ego_speed * ttc, 0.0, 0.0,
                 ego["extent"][0], ego["extent"][1], PROJECTION_COLOR, 1)
        for actor in actors:
            if int(actor.get("id", -1)) != ttc_id:
                continue
            yaw, speed = float(actor["yaw"]), float(actor.get("speed") or 0.0)
            view.box(img, actor["position"][0] + math.cos(yaw) * speed * ttc,
                     actor["position"][1] + math.sin(yaw) * speed * ttc, yaw,
                     actor["extent"][0], actor["extent"][1], PROJECTION_COLOR, 1)

    view.box(img, 0.0, 0.0, 0.0, ego["extent"][0], ego["extent"][1], EGO_COLOR, 2)

    _text(img, "BEV (ego frame)", (8, 18), 0.45, FG)
    legend = [("ego", EGO_COLOR), ("actor", ACTOR_COLOR), ("conflict", CONFLICT_COLOR),
              ("plan", PLAN_COLOR), ("expert", EXPERT_COLOR), ("TTC proj", PROJECTION_COLOR)]
    for i, (label, color) in enumerate(legend):
        y = BEV_H - 10 - i * 14
        cv2.line(img, (10, y - 4), (26, y - 4), color, 2)
        _text(img, label, (32, y), 0.36, DIM)
    return img


def draw_traces(ticks: list[dict], index: int, rollout: dict | None) -> np.ndarray:
    """Whole-route TTC + clearance traces with event markers and a playhead."""
    img = np.full((TRACE_H, WIDTH, 3), BG, dtype=np.uint8)
    n = len(ticks)
    if n == 0:
        return img

    left, right = 54, WIDTH - 10
    span = right - left

    def to_x(i: int) -> int:
        return left + int(span * i / max(1, n - 1))

    rows = [
        ("TTC (s)", "ttc_s", TTC_CLIP_S, (255, 190, 90), 26, 84),
        ("clear (m)", "clearance_m", CLEARANCE_CLIP_M, (120, 220, 255), 118, 62),
    ]

    if rollout is not None:
        x0, x1 = to_x(rollout["step_start"]), to_x(rollout["step_end"])
        cv2.rectangle(img, (x0, 20), (max(x1, x0 + 1), 190), (44, 44, 52), -1)

    for label, key, clip, color, top, height in rows:
        base = top + height
        cv2.line(img, (left, base), (right, base), (60, 60, 68), 1)
        _text(img, label, (6, base - height // 2), 0.38, DIM)
        _text(img, f"{clip:g}", (6, top + 10), 0.32, (80, 80, 90))

        if key == "ttc_s":
            y = base - int(height * scorer.TTC_THRESHOLD_S / clip)
            cv2.line(img, (left, y), (right, y), (70, 70, 110), 1)
            _text(img, f"{scorer.TTC_THRESHOLD_S:g}s", (right - 26, y - 3), 0.32, (110, 110, 160))

        # A missing value means "no conflict in the horizon", which reads as the ceiling.
        points = []
        for i, tick in enumerate(ticks):
            value = tick.get(key)
            value = clip if value is None else min(float(value), clip)
            points.append([to_x(i), base - int(height * value / clip)])
        cv2.polylines(img, [np.array(points, dtype=np.int32)], False, color, 1, cv2.LINE_AA)

    # Event markers, drawn over the traces so a crash is visible at a glance.
    marker_y0, marker_y1 = 190, 206
    for i, tick in enumerate(ticks):
        if tick.get("collision_event"):
            cv2.line(img, (to_x(i), 20), (to_x(i), marker_y1), (60, 60, 255), 2)
        elif tick.get("bbox_overlap"):
            cv2.line(img, (to_x(i), marker_y0), (to_x(i), marker_y1), (60, 140, 255), 1)
        if tick.get("lane_departure"):
            cv2.line(img, (to_x(i), marker_y1), (to_x(i), marker_y1 + 8), (220, 120, 255), 1)

    playhead = to_x(index)
    cv2.line(img, (playhead, 16), (playhead, marker_y1 + 10), (255, 255, 255), 1)

    _text(img, "collision", (left, marker_y1 + 24), 0.36, (60, 60, 255))
    _text(img, "bbox overlap", (left + 78, marker_y1 + 24), 0.36, (60, 140, 255))
    _text(img, "lane departure", (left + 196, marker_y1 + 24), 0.36, (220, 120, 255))
    _text(img, f"tick {ticks[index]['step']} / {ticks[-1]['step']}",
          (right - 150, marker_y1 + 24), 0.36, DIM)
    return img


def draw_readout(img, tick: dict, rollout: dict | None) -> None:
    """Current-tick numbers on the camera panel, plus the rollout they aggregate into."""
    cv2.rectangle(img, (0, 0), (CAMERA_W, 74), (18, 18, 22), -1)
    cv2.rectangle(img, (0, CAMERA_H - 56), (CAMERA_W, CAMERA_H), (18, 18, 22), -1)

    ttc = tick.get("ttc_s")
    ttc_color = FG if ttc is None else (
        (60, 60, 255) if ttc < 1.0 else (60, 190, 255) if ttc < scorer.TTC_THRESHOLD_S else FG
    )
    _text(img, f"step {tick['step']}", (10, 22), 0.5, FG)
    _text(img, f"speed {_fmt(tick.get('speed_mps'), ' m/s')}", (110, 22), 0.5, FG)
    _text(img, f"TTC {_fmt(ttc, ' s') if ttc is not None else 'clear'}", (250, 22), 0.5, ttc_color)
    _text(img, f"clearance {_fmt(tick.get('clearance_m'), ' m')}", (380, 22), 0.5,
          (60, 60, 255) if tick.get("bbox_overlap") else FG)
    _text(img, f"lane {tick.get('lane_type') or '--'}", (560, 22), 0.5,
          (220, 120, 255) if tick.get("lane_departure") else FG)
    _text(img, f"route offset {_fmt(tick.get('route_offset_m'), ' m')}", (10, 48), 0.46, DIM)
    _text(img, f"junction {tick.get('in_junction')}", (200, 48), 0.46, DIM)
    if tick.get("collision_event"):
        _text(img, f"COLLISION (actor {tick.get('collision_actor_id')})", (380, 48), 0.5,
              (60, 60, 255), 2)

    if rollout is None:
        return
    y = CAMERA_H - 34
    _text(img, f"rollout {rollout['plan_seq']} [{rollout['step_start']}-{rollout['step_end']}]",
          (10, y), 0.46, FG)
    _text(img, f"minTTC {_fmt(rollout['min_ttc_s'], ' s')}", (210, y), 0.46, DIM)
    _text(img, f"minClr {_fmt(rollout['min_clearance_m'], ' m')}", (330, y), 0.46, DIM)
    _text(img, f"coll {rollout['num_collision_events']}", (450, y), 0.46, DIM)
    _text(img, f"dist {_fmt(rollout['distance_m'], ' m')}", (540, y), 0.46, DIM)
    _text(img, f"routeADE {_fmt(rollout['route_ade_m'], ' m')}", (10, y + 22), 0.46, PLAN_COLOR)
    _text(img, f"speedADE {_fmt(rollout['speed_wps_ade_m'], ' m')}", (170, y + 22), 0.46, PLAN_COLOR)
    _text(img, f"offDrivable {_fmt(rollout['frac_ticks_off_drivable'], '', '.3f')}",
          (340, y + 22), 0.46, DIM)


# --- render ---------------------------------------------------------------------------


def render(route_dir: str, out_path: str, fps: float, start: int, end: int,
           stride: int) -> str:
    rewards_path = os.path.join(route_dir, "rewards.jsonl")
    if not os.path.exists(rewards_path):
        raise SystemExit(
            f"{rewards_path} not found — run reward_scorer.py on this route dir first"
        )
    with open(rewards_path) as handle:
        ticks = [json.loads(line) for line in handle if line.strip()]
    with open(os.path.join(route_dir, "rewards.json")) as handle:
        rollouts = {r["plan_seq"]: r for r in json.load(handle)["rollouts"]}

    inferences = {
        record["step"]: record
        for record in scorer.load_pretty_jsonl(os.path.join(route_dir, "inferences.jsonl"))
    }

    selected = [
        (i, tick) for i, tick in enumerate(ticks)
        if tick["step"] >= start and (end < 0 or tick["step"] <= end)
    ][::max(1, stride)]
    if not selected:
        raise SystemExit(f"no ticks in range [{start}, {end}]")

    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT)
    )
    if not writer.isOpened():
        raise SystemExit(f"could not open a video writer for {out_path}")

    try:
        for count, (index, tick) in enumerate(selected):
            step = tick["step"]
            canvas = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)

            frame_path = os.path.join(route_dir, "rgb_front", f"{step:06d}.jpg")
            frame = cv2.imread(frame_path)
            camera = (
                cv2.resize(frame, (CAMERA_W, CAMERA_H)) if frame is not None
                else np.full((CAMERA_H, CAMERA_W, 3), (32, 32, 38), dtype=np.uint8)
            )
            rollout = rollouts.get(tick["plan_seq"])
            draw_readout(camera, tick, rollout)
            canvas[0:CAMERA_H, 0:CAMERA_W] = camera

            boxes = scorer._load_maybe_gzip(os.path.join(route_dir, "boxes", f"{step:06d}.json"))
            expert = scorer._load_maybe_gzip(os.path.join(route_dir, "expert", f"{step:06d}.json"))
            canvas[0:BEV_H, CAMERA_W:WIDTH] = draw_bev(
                tick, boxes or [], inferences.get(step), expert
            )
            canvas[TRACE_TOP:HEIGHT, 0:WIDTH] = draw_traces(ticks, index, rollout)

            writer.write(canvas)
            if count % 200 == 0:
                print(f"[reward-replay] {count}/{len(selected)} frames", flush=True)
    finally:
        writer.release()

    print(f"[reward-replay] wrote {len(selected)} frames -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--route-dir", required=True)
    parser.add_argument("--out", help="output mp4 (default <route_dir>/reward_replay.mp4)")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--start", type=int, default=0, help="first tick to render")
    parser.add_argument("--end", type=int, default=-1, help="last tick to render (-1 = all)")
    parser.add_argument("--stride", type=int, default=1, help="render every Nth tick")
    args = parser.parse_args()

    out_path = args.out or os.path.join(args.route_dir, "reward_replay.mp4")
    render(args.route_dir, out_path, args.fps, args.start, args.end, args.stride)


if __name__ == "__main__":
    main()
