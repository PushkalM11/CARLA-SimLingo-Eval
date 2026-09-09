"""Build an overlay replay MP4 from a simlingo run's saved frames + logs (client-side).

The engine calls :func:`render_route_dir` at route end (on CLOSE); it can also be run
manually:

    python clients/simlingo/make_replay.py --run-dir <outputs>/<run_name> [--fps 20]

For each ``<route_id>/`` under ``--run-dir`` with ``rgb_front/`` frames, renders
``replay.mp4`` overlaying, per front-camera frame: step + ego speed, the active navigation
instruction (target-waypoint or command prompt), the speed trajectory (``pred_speed_wps``)
projected onto the road as a solid green line over the path (``pred_route``) as translucent
red dots, the target waypoint fed to the model (``target_point``) projected in blue/cyan,
and a BEV minimap showing path and speed trajectory as separate lines + target point. The
road projection leads with the speed trajectory because its samples are evenly spaced in
time: that line carries both where the agent will go and how fast, reaching further the
faster it drives, while the dots behind it keep the remaining ~20 m of intent visible even
when the agent is stopped. One palette across both panels — magenta/red is the path
(expert/model), yellow/green the speed trajectory. SimLingo is single-frame, so there is no
ego history to plot.

One model call now drives several ticks, so the trajectories in these records are a queue
being drained rather than a fresh prediction per frame: the engine logs the part of the
plan that is still ahead of the ego, in that tick's own frame, and drops what has been
driven past (route points by arc length, speed samples by time). A chunk therefore reads
as trajectories that hold still against the road while the car advances into them and the
lines shorten, then snap back to full length on the next replan — which the HUD marks, so
the boundaries between model decisions are visible. Records predating the chunked engine
carry no plan fields and render exactly as they did before.

Layout of the control read-outs, expert first in both stacks (top to bottom):

    EXPERT steer / SIMLINGO steer      centred bars at the top
    EXPERT thr+brk / SIMLINGO thr+brk  stacked pedal groups on the right edge
    EXPERT CoT | SIMLINGO CoT          split caption banner across the bottom

Every expert row is drawn only when the frame has a shadow-expert record, so runs with
``CLOSE_LOOP_EXPERT`` off render the same single-row layout as before.

Both views use the same left/right convention (+lateral = right, matching the camera):
the minimap projects +lateral to the right of the ego marker just like the FPV, so a point
to the car's right shows on the right in both.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import textwrap

import cv2
import numpy as np

import agent_config

# Caption banner: at most 4 wrapped lines at 18 px plus a 24 px header row. The banner is
# drawn at its natural height each frame, but the pedal stack reserves the MAXIMUM so the
# bars never shift as the CoT wraps to a different number of lines.
COT_MAX_LINES = 4
CAPTION_RESERVE_PX = 18 * COT_MAX_LINES + 24

PEDAL_W = 24              # width of one throttle/brake bar
PEDAL_GAP = 16            # gap between the throttle and brake bars
PEDAL_GROUP_GAP = 8       # gap between the EXPERT and SIMLINGO pedal groups

EXPERT_COLOR = (180, 180, 255)        # lavender, matches the caption's EXPERT header
MODEL_COLOR = (180, 255, 180)         # green, matches the caption's MODEL header
EXPERT_STEER_COLOR = (255, 255, 255)  # white; the bars are labelled, so they need no hue
MODEL_STEER_COLOR = (255, 255, 255)   # white, and hues stay reserved for the trajectories


def _load_jsonl(path: str) -> list[dict]:
    """Load concatenated JSON records (each is indent=4 pretty-printed, so multi-line)."""
    if not os.path.exists(path):
        return []
    with open(path) as handle:
        text = handle.read()
    records: list[dict] = []
    decoder = json.JSONDecoder()
    idx, n = 0, len(text)
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        obj, idx = decoder.raw_decode(text, idx)
        records.append(obj)
    return records


def _latest_at_or_before(sorted_records: list[dict], step: int) -> dict | None:
    chosen = None
    for record in sorted_records:
        if record.get("step", -1) <= step:
            chosen = record
        else:
            break
    return chosen


def _load_expert_dir(route_dir: str) -> dict[int, dict]:
    """Load the shadow expert's per-frame records (``expert/{frame:06}.json``), by step.

    The expert runs every simulation tick, so each camera frame has its own record —
    lookups are exact per-step, no hold-over from a previous step.
    """
    records: dict[int, dict] = {}
    for path in glob.glob(os.path.join(route_dir, "expert", "*.json")):
        try:
            with open(path) as handle:
                record = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        step = record.get("step")
        if step is None:
            stem = os.path.splitext(os.path.basename(path))[0]
            if not stem.isdigit():
                continue
            step = int(stem)
        records[step] = record
    return records


def _minimap_range(inferences: list[dict], floor_m: float = 10.0,
                   keys: tuple = ("pred_route", "pred_speed_wps")) -> float:
    """Pick one BEV half-extent (meters) that fits both predicted trajectories every tick."""
    max_r = floor_m
    for record in inferences:
        for key in keys:
            pts = record.get(key)
            if not pts:
                continue
            arr = np.asarray(pts, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                max_r = max(max_r, float(np.max(np.abs(arr[:, :2]))))
    return max_r * 1.1


def _put_text(img, text, org, scale=0.6, color=(255, 255, 255), thickness=1) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_steer_block(img, value: float, title: str, cx: int, title_y: int,
                      bar_w: int, bar_h: int, fill_color) -> int:
    """Centered title above a centre-filled steering bar; returns the bar's bottom y."""
    (text_w, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    _put_text(img, title, (cx - text_w // 2, title_y), 0.5)

    bar_y = title_y + 6
    x_left, x_right = cx - bar_w // 2, cx + bar_w // 2
    cv2.rectangle(img, (x_left, bar_y), (x_right, bar_y + bar_h), (60, 60, 60), -1)
    fill = int(np.clip(value, -1.0, 1.0) * (bar_w // 2))
    x0, x1 = (cx, cx + fill) if fill >= 0 else (cx + fill, cx)
    cv2.rectangle(img, (x0, bar_y), (x1, bar_y + bar_h), fill_color, -1)
    cv2.line(img, (cx, bar_y - 3), (cx, bar_y + bar_h + 3), (255, 255, 255), 1)
    _put_text(img, f"{value:+.2f}", (x_right + 6, bar_y + bar_h), 0.45)
    return bar_y + bar_h


def _draw_pedal_group(img, throttle: float, brake: float, x_right: int, base_y: int,
                      span: int, title: str, title_color) -> None:
    """Throttle (green) + brake (red) vertical bars, right-aligned, title above them."""
    x0 = x_right - (2 * PEDAL_W + PEDAL_GAP)
    (text_w, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    _put_text(img, title, (x_right - text_w, base_y - span - 8), 0.45, title_color)
    for i, (label, value, col) in enumerate(
        [("thr", throttle, (0, 200, 0)), ("brk", brake, (0, 0, 220))]
    ):
        bx = x0 + i * (PEDAL_W + PEDAL_GAP)
        cv2.rectangle(img, (bx, base_y - span), (bx + PEDAL_W, base_y), (60, 60, 60), -1)
        fh = int(np.clip(value, 0.0, 1.0) * span)
        cv2.rectangle(img, (bx, base_y - fh), (bx + PEDAL_W, base_y), col, -1)
        _put_text(img, label, (bx, base_y + 14), 0.45)


def _draw_control_panels(img, ctrl: dict, exp: dict) -> int:
    """Steering bars (top, centred) and pedal groups (right edge), expert above SimLingo.

    Both stacks put the expert row first. The expert rows are drawn only when this frame
    has an expert record, so a run with the shadow expert off keeps exactly the one-row
    layout it had before — the SimLingo rows sit in the same place either way, because
    everything is anchored upward from the caption banner rather than downward from the
    top of the frame.

    Returns the y of the steer stack's bottom, so the caller can place the left-hand HUD
    lines clear of it (the nav text is long enough to reach the centred bars).
    """
    h, w = img.shape[:2]
    cx, bar_w, bar_h = w // 2, int(w * 0.5), 14

    # --- steering: expert on top, SimLingo below ---------------------------------
    title_y = 16
    if exp:
        title_y = _draw_steer_block(img, float(exp.get("expert_steer", 0.0)),
                                    "EXPERT steer", cx, title_y, bar_w, bar_h,
                                    EXPERT_STEER_COLOR) + 20
    steer_bottom = _draw_steer_block(img, float(ctrl.get("steer", 0.0)), "SIMLINGO steer",
                                     cx, title_y, bar_w, bar_h, MODEL_STEER_COLOR)

    # --- pedals: stacked upward from the caption, expert on top ------------------
    # Anchored to CAPTION_RESERVE_PX (the banner's *maximum* height) rather than to the
    # banner's height this frame, so the bars hold still instead of jumping every time
    # the CoT wraps to a different number of lines.
    region_bottom = h - CAPTION_RESERVE_PX - 8
    region_top = steer_bottom + 24
    groups = 2 if exp else 1
    group_h = (region_bottom - region_top - PEDAL_GROUP_GAP * (groups - 1)) // groups
    span = int(np.clip(group_h - 30, 70, 120))

    x_right = w - 26
    base_y = region_bottom - 14                    # room for the thr/brk labels below
    _draw_pedal_group(img, ctrl.get("throttle", 0.0), ctrl.get("brake", 0.0),
                      x_right, base_y, span, "SIMLINGO", MODEL_COLOR)
    if exp:
        # Clear this group's title text (~12 px) plus the gap and the labels below.
        expert_base_y = base_y - span - 34 - PEDAL_GROUP_GAP
        _draw_pedal_group(img, float(exp.get("expert_throttle", 0.0)),
                          float(exp.get("expert_brake", 0.0)),
                          x_right, expert_base_y, span, "EXPERT", EXPERT_COLOR)
    return steer_bottom


def _draw_nav(img, nav_text: str, y: int) -> None:
    """Left-aligned nav line, placed below the steer stack.

    ``y`` is passed in rather than fixed because the nav text is long enough to reach the
    centred steer bars; sitting it under the stack keeps the two from colliding whether
    one steer bar is drawn or two.
    """
    if not nav_text:
        return
    _put_text(img, f"NAV: {nav_text}", (8, y), 0.6, (120, 220, 255))


def _draw_plan_state(img, inf: dict, y: int) -> None:
    """One line naming the plan this frame is executing and how old it is.

    Without it a chunked run is indistinguishable from a per-tick one at a glance: most
    frames are a controller advancing an earlier decision, not a new one. Frames from a
    run that predates the chunked engine have no plan fields and get no line.
    """
    elapsed = inf.get("plan_elapsed_s")
    if elapsed is None:
        return
    text = f"plan +{float(elapsed):.2f}s"
    interval = inf.get("replan_interval_s")
    if interval:
        text += f" / {float(interval):.2f}s"
    remaining = inf.get("path_remaining_m")
    if remaining is not None:
        text += f"  path {float(remaining):.1f}m"
    if inf.get("replanned"):
        _put_text(img, text + "  REPLAN", (8, y), 0.55, (120, 255, 120))
    else:
        _put_text(img, text, (8, y), 0.55, (120, 220, 255))


def _wrap_cot(text: str, width: int) -> list[str]:
    lines = textwrap.wrap(text or "", width=width)
    if len(lines) > 4:
        lines = lines[:4]
        lines[-1] = lines[-1] + " ..."
    return lines


def _draw_caption(img, model_cot: str, expert_cot: str = "") -> None:
    """Bottom translucent banner: expert CoT (left half) | model CoT (right half).

    With no expert record (flag off) the model text still uses only the right half so
    frames stay visually consistent within a run; the banner is skipped when both are
    empty.
    """
    if not model_cot and not expert_cot:
        return
    h, w = img.shape[:2]
    seam = w // 2
    elines = _wrap_cot(expert_cot, 45)
    mlines = _wrap_cot(model_cot, 45)
    band_h = 18 * max(len(elines), len(mlines), 1) + 24  # +header row
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - band_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    cv2.line(img, (seam, h - band_h), (seam, h), (90, 90, 90), 1)
    _put_text(img, "Expert", (8, h - band_h + 14), 0.45, (180, 180, 255))
    _put_text(img, "SimLingo", (seam + 8, h - band_h + 14), 0.45, (180, 255, 180))
    for i, line in enumerate(elines):
        _put_text(img, line, (8, h - band_h + 32 + i * 18), 0.5, (235, 235, 235))
    for i, line in enumerate(mlines):
        _put_text(img, line, (seam + 8, h - band_h + 32 + i * 18), 0.5, (235, 235, 235))


def _draw_minimap(img, pred_route, target_point, half_range_m: float,
                  size_px: int = 200, margin_px: int = 12, bottom_offset_px: int = 96,
                  pred_speed_wps=None, expert_route=None, expert_speed_wps=None) -> None:
    """Bottom-left BEV minimap of both predicted trajectories (forward=+x) + target point.

    Draws the path (``pred_route``, red) and the speed trajectory (``pred_speed_wps``,
    green), plus — when the shadow expert ran — the expert path (magenta) and expert
    speed trajectory (yellow). Both speed trajectories are drawn last so the longer paths
    cannot bury them. The lateral axis matches the FPV (+lateral = right of the ego
    marker).
    """
    h, w = img.shape[:2]
    x0, y1 = margin_px, h - bottom_offset_px
    x1, y0 = x0 + size_px, y1 - size_px
    cx, cy = x0 + size_px // 2, y0 + size_px // 2
    radius = size_px // 2 - 10
    rng = max(half_range_m, 1e-3)

    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)
    cv2.rectangle(img, (x0, y0), (x1, y1), (180, 180, 180), 1)
    for frac in (0.5, 1.0):
        cv2.circle(img, (cx, cy), max(1, int(radius * frac)), (70, 70, 70), 1, cv2.LINE_AA)
    cv2.line(img, (x0 + 4, cy), (x1 - 4, cy), (70, 70, 70), 1)
    cv2.line(img, (cx, y0 + 4), (cx, y1 - 4), (70, 70, 70), 1)

    def to_px(pt):
        u = cx + (float(pt[1]) / rng) * radius  # +lateral (right) -> move right
        v = cy - (float(pt[0]) / rng) * radius  # +forward -> move up
        return int(np.clip(u, x0, x1)), int(np.clip(v, y0, y1))

    def draw_poly(pred, color, width=2):
        arr = np.asarray(pred, dtype=np.float32) if pred is not None else None
        if arr is None or arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
            return
        prev = to_px(arr[0])
        for point in arr[1:]:
            cur = to_px(point)
            cv2.line(img, prev, cur, color, width, cv2.LINE_AA)
            prev = cur
        cv2.circle(img, to_px(arr[-1]), 3, color, -1, cv2.LINE_AA)

    # Paths first (expert under the model) as wide bands, then the speed trajectories as
    # thin lines on top. Drawing order alone is not enough: an agent at its target speed
    # puts the speed trajectory almost exactly on its path, so equal-width lines hide
    # whichever is drawn first. The width gap keeps the path visible underneath.
    draw_poly(expert_route, (255, 0, 255), width=5)   # expert path (magenta)
    draw_poly(pred_route, (0, 0, 255), width=5)       # path (red)
    draw_poly(expert_speed_wps, (0, 255, 255))        # expert speed trajectory (yellow)
    draw_poly(pred_speed_wps, (0, 200, 0))            # speed trajectory (green)

    if target_point is not None and len(target_point) >= 2:
        cv2.circle(img, to_px(target_point), 4, (255, 200, 0), -1, cv2.LINE_AA)

    tri = np.array([[cx, cy - 7], [cx - 5, cy + 5], [cx + 5, cy + 5]], np.int32)
    cv2.fillPoly(img, [tri], (0, 255, 0))
    _put_text(img, "route", (x0 + 4, y0 + 14), 0.4, (0, 0, 255))
    _put_text(img, "spd", (x0 + 52, y0 + 14), 0.4, (0, 200, 0))
    _put_text(img, "tgt", (x0 + 90, y0 + 14), 0.4, (255, 200, 0))
    if expert_route is not None or expert_speed_wps is not None:
        _put_text(img, "e-route", (x0 + 4, y0 + 28), 0.4, (255, 0, 255))
        _put_text(img, "e-spd", (x0 + 64, y0 + 28), 0.4, (0, 255, 255))
    _put_text(img, f"{half_range_m:.0f}m", (x1 - 42, y1 - 6), 0.4)


def _project_xy(img, points_xy, cam_height: float, fov_deg: float, cam_x_offset: float):
    """Project ego-local ``[forward, lateral]`` points to FPV pixels (flat-ground pinhole).

    Matches the reference agent's ``project_points``: depth = forward - cam_x_offset,
    +lateral = right. Points at or behind the camera plane are dropped, so the result can
    be shorter than the input.
    """
    pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2)
    h, w = img.shape[:2]
    focal_px = w / (2.0 * np.tan(np.radians(fov_deg / 2.0)))

    depth = pts[:, 0] - cam_x_offset          # cam mounted behind origin -> +offset
    lateral = pts[:, 1]
    valid = depth > 0.5
    with np.errstate(divide="ignore", invalid="ignore"):
        u = w / 2.0 + (lateral / depth) * focal_px
        v = h / 2.0 + (cam_height / depth) * focal_px
    u = np.clip(u, 0, w - 1).astype(np.int32)
    v = np.clip(v, 0, h - 1).astype(np.int32)
    return np.column_stack([u[valid], v[valid]])


def _project_dots(img, points_xy, cam_height: float, fov_deg: float, cam_x_offset: float,
                  color, radius: int = 4, alpha: float = 0.45) -> None:
    """Project a trajectory as translucent dots only — no line joining them.

    Used for the geometric route, which says where the agent means to go but matters less
    than the speed trajectory drawn solid on top of it — hence the route's own minimap
    colour, held back by alpha rather than swapped for a dimmer hue. Drawing onto a copy
    and blending the result is how OpenCV does per-shape alpha (same trick as the minimap
    panel): the copy is identical to the frame outside the dots, so only the dots blend.
    """
    points_2d = _project_xy(img, points_xy, cam_height, fov_deg, cam_x_offset)
    if len(points_2d) == 0:
        return
    overlay = img.copy()
    for point in points_2d:
        cv2.circle(overlay, tuple(point), radius, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)


def _project_route(img, route_xy, cam_height: float, fov_deg: float, cam_x_offset: float,
                   line_color=(0, 0, 255), point_color=(120, 120, 255), thickness=6) -> None:
    """Project an ego-local trajectory onto the FPV frame (flat-ground pinhole).

    The FPV feeds this the speed trajectory, whose samples are evenly spaced in time, so
    the drawn vertices land on the 0.25 s marks and the line's reach is the speed.
    """
    pts = np.asarray(route_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return
    points_2d = _project_xy(img, pts, cam_height, fov_deg, cam_x_offset)
    if len(points_2d) <= 1:
        return
    for i in range(len(points_2d) - 1):
        cv2.line(img, tuple(points_2d[i]), tuple(points_2d[i + 1]), line_color, thickness, cv2.LINE_AA)
    for point in points_2d:
        cv2.circle(img, tuple(point), max(4, thickness), point_color, -1, cv2.LINE_AA)


def _project_point(img, point_xy, cam_height: float, fov_deg: float, cam_x_offset: float,
                   color=(255, 200, 0), radius: int = 6) -> None:
    """Project a single ego-local point onto the FPV frame (same pinhole as _project_route).

    ``point_xy`` is ``[forward, lateral]`` in the SimLingo ego frame; used for the target
    waypoint fed to the model (the blue/cyan point in the minimap).
    """
    pt = np.asarray(point_xy, dtype=np.float32).reshape(-1)
    if pt.shape[0] < 2:
        return
    h, w = img.shape[:2]
    focal_px = w / (2.0 * np.tan(np.radians(fov_deg / 2.0)))
    depth = float(pt[0]) - cam_x_offset          # cam mounted behind origin -> +offset
    if depth <= 0.5:                             # behind the camera / degenerate
        return
    u = int(np.clip(w / 2.0 + (float(pt[1]) / depth) * focal_px, 0, w - 1))
    v = int(np.clip(h / 2.0 + (cam_height / depth) * focal_px, 0, h - 1))
    cv2.circle(img, (u, v), radius, color, -1, cv2.LINE_AA)


def _front_camera_geometry() -> tuple[float, float, float]:
    """Read ``(height_m, fov_deg, x_offset_m)`` for the front camera from agent_config."""
    cam = next(
        (c for c in agent_config.CAMERAS if c["id"] == agent_config.FRONT_CAMERA_ID),
        agent_config.CAMERAS[0],
    )
    return float(cam["z"]), float(cam["fov"]), float(cam["x"])


def render_route(route_dir: str, fps: float, out_name: str, cam_height: float,
                 cam_fov: float, cam_x_offset: float, minimap_size: int) -> bool:
    """Render one route folder to ``out_name``; returns whether a video was written."""
    frames_dir = os.path.join(route_dir, "rgb_front")
    frame_paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not frame_paths:
        return False

    control = {rec["step"]: rec for rec in _load_jsonl(os.path.join(route_dir, "control.jsonl"))}
    inferences = sorted(
        _load_jsonl(os.path.join(route_dir, "inferences.jsonl")), key=lambda r: r.get("step", -1)
    )
    # Shadow-expert records (server-side, optional): absent -> model-only video, unchanged.
    expert = _load_expert_dir(route_dir)
    minimap_range = max(
        _minimap_range(inferences),
        _minimap_range(list(expert.values()), keys=("expert_route", "expert_speed_wps")),
    )

    # Size the video from the first *readable* frame, not blindly from frame 0: a single
    # unreadable opening frame used to abort the whole route and report it as "no frames
    # found", which is indistinguishable from an empty folder.
    first = next((img for img in (cv2.imread(p) for p in frame_paths) if img is not None), None)
    if first is None:
        print(f"[make_replay] {route_dir}: {len(frame_paths)} frames present but none "
              f"readable, skipping", flush=True)
        return False
    height, width = first.shape[:2]
    out_path = os.path.join(route_dir, out_name)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    written, dropped = 0, 0
    for path in frame_paths:
        step = int(os.path.splitext(os.path.basename(path))[0])
        img = cv2.imread(path)
        if img is None:
            # The frame vanished or is unreadable mid-render — most often because the
            # route folder was renamed underneath us, which invalidates every path this
            # loop captured up front. Counted and reported, never silently skipped.
            dropped += 1
            continue
        ctrl = control.get(step, {})
        inf = _latest_at_or_before(inferences, step) or {}
        exp = expert.get(step, {})  # per-tick expert record: exact match, no hold-over

        # FPV projection, two layers per agent: the geometric route as translucent dots
        # underneath — where it means to go, the part of it still ahead — and the speed
        # trajectory solid on top, which is the one that matters. The speed samples are
        # evenly spaced in time, so that line carries both the geometry and the speed: it
        # reaches ~37 m at highway speed and shrinks to nothing when stopped. Colours are
        # the minimap's, so a hue means the same thing in both panels: magenta/red route
        # (expert/model), yellow/green speed. Expert under the model, then the target
        # waypoint the model is fed.
        expert_route = exp.get("expert_route")
        if expert_route:
            _project_dots(img, expert_route, cam_height, cam_fov, cam_x_offset,
                          (255, 0, 255))
        pred_route = inf.get("pred_route")
        if pred_route:
            _project_dots(img, pred_route, cam_height, cam_fov, cam_x_offset, (0, 0, 255))
        expert_speed_wps = exp.get("expert_speed_wps")
        if expert_speed_wps:
            _project_route(img, expert_speed_wps, cam_height, cam_fov, cam_x_offset,
                           line_color=(0, 255, 255), point_color=(150, 255, 255),
                           thickness=4)
        pred_speed_wps = inf.get("pred_speed_wps")
        if pred_speed_wps:
            _project_route(img, pred_speed_wps, cam_height, cam_fov, cam_x_offset,
                           line_color=(0, 200, 0), point_color=(120, 235, 120))
        target_point = inf.get("target_point")
        if target_point is not None:
            _project_point(img, target_point, cam_height, cam_fov, cam_x_offset)

        steer_bottom = _draw_control_panels(img, ctrl, exp)
        _put_text(img, f"step {step}  v {ctrl.get('speed_mps', 0.0):.1f} m/s", (8, 24), 0.6)
        _draw_plan_state(img, inf, 44)
        _draw_nav(img, inf.get("nav_text", ""), steer_bottom + 24)
        if exp:
            # Steer now has its own bar, so this line carries the target speed only.
            _put_text(img, f"exp v* {exp.get('expert_target_speed_mps', 0.0):.1f} m/s",
                      (8, steer_bottom + 48), 0.55, EXPERT_COLOR)
        _draw_caption(img, inf.get("cot_text", ""), exp.get("expert_cot", ""))
        if minimap_size > 0:
            _draw_minimap(img, inf.get("pred_route"), inf.get("target_point"),
                          minimap_range, size_px=minimap_size,
                          pred_speed_wps=inf.get("pred_speed_wps"),
                          expert_route=exp.get("expert_route"),
                          expert_speed_wps=exp.get("expert_speed_wps"))
        writer.write(img)
        written += 1

    writer.release()
    # Report what was actually written, not what was intended: a mismatch is the symptom
    # of frames disappearing mid-render and is otherwise invisible in a finished video.
    note = f"  [WARNING] {dropped} of {len(frame_paths)} frames unreadable" if dropped else ""
    print(f"[make_replay] wrote {out_path} ({written} frames @ {fps} fps){note}", flush=True)
    return written > 0


def render_route_dir(route_dir: str, fps: float = 20.0, minimap_size: int = 200) -> bool:
    """Render a single route folder (called by the engine on CLOSE).

    Renders into the route folder, then **moves** the file to a sibling ``videos/``
    folder named after the route, so every replay collects in one place and no second
    copy is left behind (a full sweep's worth of duplicates is several GB). The video
    keeps the route folder's name, so ``videos/<name>.mp4`` always names the folder that
    produced it.
    """
    cam_height, cam_fov, cam_x_offset = _front_camera_geometry()
    ok = render_route(route_dir, fps, "replay.mp4", cam_height, cam_fov, cam_x_offset,
                      minimap_size)
    if ok:
        route_dir = os.path.normpath(route_dir)
        route_name = os.path.basename(route_dir)
        videos_dir = os.path.join(os.path.dirname(route_dir), "videos")
        os.makedirs(videos_dir, exist_ok=True)
        shutil.move(os.path.join(route_dir, "replay.mp4"),
                    os.path.join(videos_dir, f"{route_name}.mp4"))
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Render simlingo close-loop replay videos.")
    parser.add_argument("--run-dir", required=True, help="outputs/<run_name> directory")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--out-name", default="replay.mp4")
    parser.add_argument("--minimap-size", type=int, default=200,
                        help="BEV minimap panel size in px (bottom-left); 0 disables it.")
    args = parser.parse_args()

    subdirs = [
        os.path.join(args.run_dir, name)
        for name in sorted(os.listdir(args.run_dir))
        if os.path.isdir(os.path.join(args.run_dir, name))
    ]
    candidates = [d for d in (subdirs or [args.run_dir])
                  if os.path.basename(os.path.normpath(d)) != "videos"]

    # render_route_dir (not render_route) so a manual pass collects into videos/ exactly
    # like the engine does on CLOSE — this doubles as the recovery path for a run whose
    # replays were damaged, since it rebuilds from the frames already on disk.
    rendered = 0
    for route_dir in candidates:
        if render_route_dir(route_dir, args.fps, args.minimap_size):
            rendered += 1
    print(f"[make_replay] rendered {rendered} of {len(candidates)} route dir(s)", flush=True)
    if rendered == 0:
        print(f"[make_replay] no rgb_front frames found under {args.run_dir}", flush=True)


if __name__ == "__main__":
    main()
