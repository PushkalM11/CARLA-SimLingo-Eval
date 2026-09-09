"""Render grid-tiled SimLingo input-waypoint-noise comparisons.

Individual videos stay owned by the standard SimLingo lifecycle.  This additional
renderer synchronizes the full-route runs by simulation step and zero-order holds
each completed run's final frame.
"""

from __future__ import annotations

import argparse
import bisect
import glob
import math
import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SIMLINGO_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
if _SIMLINGO_DIR not in sys.path:
    sys.path.insert(0, _SIMLINGO_DIR)

import make_replay as simlingo_replay  # noqa: E402

# BGR. The clean target point keeps the base renderer's colour; the perturbed one the
# model actually saw is drawn in orange so the two read apart at a glance.
_NOISY_TP_COLOR = (0, 165, 255)


@dataclass
class Panel:
    label: str
    route_dir: str
    frames: dict[int, str]
    frame_steps: list[int]
    controls: list[dict]
    inferences: list[dict]
    experts: list[dict]
    waypoint_noise: dict


def _discover_cases(sweep_dir: str) -> list[str]:
    """Return the case labels the sweep actually produced, in sweep order.

    The number of noise levels changes between sweeps, so the cases are read off disk
    instead of hard-coded. Labels are zero-padded (n000, n020, ... n500), so a plain sort
    is the ascending-noise order.
    """
    labels = sorted(
        os.path.basename(path)
        for path in glob.glob(os.path.join(sweep_dir, "*"))
        if os.path.isdir(path) and os.path.basename(path) != "videos"
    )
    if not labels:
        raise FileNotFoundError(f"no case directories under {sweep_dir}")
    return labels


def _grid_shape(count: int) -> tuple[int, int]:
    """Return (rows, cols) for the squarest grid that holds `count` tiles."""
    cols = math.ceil(math.sqrt(count))
    return math.ceil(count / cols), cols


def _route_dirs(sweep_dir: str, cases: list[str]) -> dict[str, dict[str, str]]:
    """Return common route-name -> {case: route_dir} mappings."""
    by_case: dict[str, dict[str, str]] = {}
    for label in cases:
        case_dir = os.path.join(sweep_dir, label)
        if not os.path.isdir(case_dir):
            raise FileNotFoundError(f"missing experiment output directory: {case_dir}")
        # New single-route launchers write artifacts directly in the case directory;
        # retain support for pre-existing <case>/<episode>/ output trees.
        if os.path.isdir(os.path.join(case_dir, "rgb_front")):
            routes = {"route": case_dir}
        else:
            routes = {
                os.path.basename(path): path
                for path in glob.glob(os.path.join(case_dir, "*"))
                if os.path.isdir(path) and os.path.basename(path) != "videos"
            }
        if not routes:
            raise FileNotFoundError(f"no route directories under {case_dir}")
        by_case[label] = routes

    common = set.intersection(*(set(routes) for routes in by_case.values()))
    if not common:
        details = "; ".join(f"{label}={sorted(routes)}" for label, routes in by_case.items())
        raise RuntimeError(f"the {len(cases)} experiments have no common route folder ({details})")
    return {route: {label: by_case[label][route] for label in cases} for route in sorted(common)}


def _load_panel(label: str, route_dir: str) -> Panel:
    frame_paths = sorted(glob.glob(os.path.join(route_dir, "rgb_front", "*.jpg")))
    frames = {
        int(os.path.splitext(os.path.basename(path))[0]): path
        for path in frame_paths
        if os.path.splitext(os.path.basename(path))[0].isdigit()
    }
    if not frames:
        raise FileNotFoundError(f"{label}: no saved front-camera frames in {route_dir}")

    controls = sorted(
        simlingo_replay._load_jsonl(os.path.join(route_dir, "control.jsonl")),
        key=lambda record: record.get("step", -1),
    )
    inferences = sorted(
        simlingo_replay._load_jsonl(os.path.join(route_dir, "inferences.jsonl")),
        key=lambda record: record.get("step", -1),
    )
    experts = sorted(
        simlingo_replay._load_expert_dir(route_dir).values(),
        key=lambda record: record.get("step", -1),
    )
    waypoint_noise = next(
        (record.get("waypoint_noise", {}) for record in inferences if record.get("waypoint_noise")),
        {},
    )
    return Panel(label, route_dir, frames, sorted(frames), controls, inferences, experts,
                 waypoint_noise)


def _at_or_before(records: list[dict], step: int) -> dict:
    return simlingo_replay._latest_at_or_before(records, step) or {}


def _frame_at_or_before(panel: Panel, step: int) -> str:
    index = bisect.bisect_right(panel.frame_steps, step) - 1
    if index < 0:
        index = 0
    return panel.frames[panel.frame_steps[index]]


def _settings_text(panel: Panel) -> str:
    noise = panel.waypoint_noise
    return f"{panel.label}  wp noise f={noise.get('fraction', '?')}  seed={noise.get('base_seed', '?')}"


def _draw_noise_line(image, inference: dict, y: int) -> None:
    """Report this plan's actual perturbation: sigma and the displacement it produced."""
    noise = inference.get("waypoint_noise") or {}
    sigma = noise.get("sigma_m") or []
    offset = noise.get("offset_m") or []
    if not sigma or not offset:
        return
    simlingo_replay._put_text(
        image,
        f"sigma {sigma[0]:.2f}m  tp shift {offset[0]:.2f}m / next {offset[-1]:.2f}m",
        (8, y), 0.48, _NOISY_TP_COLOR,
    )


def _render_tile(panel: Panel, step: int, tile_width: int,
                 camera_geometry: tuple[float, float, float]):
    """Render one case at a step, holding its final source frame after completion."""
    image = cv2.imread(_frame_at_or_before(panel, step))
    if image is None:
        raise RuntimeError(f"could not read a saved frame for {panel.label}")

    height, width = image.shape[:2]
    tile_height = max(2, int(round(height * tile_width / width)))
    tile_height -= tile_height % 2
    image = cv2.resize(image, (tile_width, tile_height), interpolation=cv2.INTER_AREA)

    cam_height, cam_fov, cam_x_offset = camera_geometry
    control = _at_or_before(panel.controls, step)
    inference = _at_or_before(panel.inferences, step)
    expert = _at_or_before(panel.experts, step)

    # Preserve the temperature renderer's FPV ordering and model-only controls.
    if expert.get("expert_route"):
        simlingo_replay._project_dots(
            image, expert["expert_route"], cam_height, cam_fov, cam_x_offset, (255, 0, 255)
        )
    if inference.get("pred_route"):
        simlingo_replay._project_dots(
            image, inference["pred_route"], cam_height, cam_fov, cam_x_offset, (0, 0, 255)
        )
    if expert.get("expert_speed_wps"):
        simlingo_replay._project_route(
            image, expert["expert_speed_wps"], cam_height, cam_fov, cam_x_offset,
            line_color=(0, 255, 255), point_color=(150, 255, 255), thickness=4,
        )
    if inference.get("pred_speed_wps"):
        simlingo_replay._project_route(
            image, inference["pred_speed_wps"], cam_height, cam_fov, cam_x_offset,
            line_color=(0, 200, 0), point_color=(120, 235, 120),
        )
    if inference.get("target_point") is not None:
        simlingo_replay._project_point(
            image, inference["target_point"], cam_height, cam_fov, cam_x_offset
        )
    # The perturbed point is recorded in the ego frame of the tick the plan was made in,
    # so it is only drawn on that tick -- on the ticks that reuse the plan the ego has
    # moved and projecting it would place it metres off. The numeric line below carries
    # the perturbation through the rest of the chunk instead.
    noise = inference.get("waypoint_noise") or {}
    if inference.get("replanned") and noise.get("noisy_target_points"):
        simlingo_replay._project_point(
            image, noise["noisy_target_points"][0], cam_height, cam_fov, cam_x_offset,
            color=_NOISY_TP_COLOR,
        )

    steer_bottom = simlingo_replay._draw_control_panels(image, control, {})
    simlingo_replay._put_text(
        image, f"step {step}  v {control.get('speed_mps', 0.0):.1f} m/s",
        (8, steer_bottom + 24), 0.55,
    )
    simlingo_replay._put_text(image, _settings_text(panel), (8, steer_bottom + 48), 0.48, (120, 220, 255))
    _draw_noise_line(image, inference, steer_bottom + 72)
    # One model call drives several ticks, so mark which frames are decisions: the cases
    # can only diverge where a plan was made, and the waypoint noise drawn there is held
    # for the whole chunk rather than being resampled every tick.
    simlingo_replay._draw_plan_state(image, inference, steer_bottom + 96)
    simlingo_replay._draw_caption(image, inference.get("cot_text", ""), expert.get("expert_cot", ""))
    return image


def render_route(sweep_dir: str, route_name: str, route_dirs: dict[str, str],
                 fps: float, tile_width: int, output_path: str) -> None:
    panels = [_load_panel(label, path) for label, path in route_dirs.items()]
    camera_geometry = simlingo_replay._front_camera_geometry()
    max_step = max(panel.frame_steps[-1] for panel in panels)
    rows, cols = _grid_shape(len(panels))

    first = _render_tile(panels[0], 0, tile_width, camera_geometry)
    tile_height, tile_width = first.shape[:2]
    frame_size = (tile_width * cols, tile_height * rows)
    # A partly filled last row (e.g. 5 cases in a 2x3 grid) is padded with black tiles so
    # every written frame keeps the size the writer was opened with.
    blank = np.zeros_like(first)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer: {output_path}")

    try:
        for step in range(max_step + 1):
            tiles = [_render_tile(panel, step, tile_width, camera_geometry) for panel in panels]
            tiles += [blank] * (rows * cols - len(tiles))
            writer.write(cv2.vconcat([
                cv2.hconcat(tiles[row * cols:(row + 1) * cols]) for row in range(rows)
            ]))
    finally:
        writer.release()

    print(
        f"[noisy-waypoint-replay] wrote {output_path} "
        f"({len(panels)} cases in a {rows}x{cols} grid; "
        f"{max_step + 1} frames @ {fps} fps; zero-order hold after route end)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render grid-tiled SimLingo input-waypoint-noise sweep videos."
    )
    parser.add_argument("--sweep-dir", required=True, help="outputs/<noisy_waypoint_sweep>")
    parser.add_argument("--route-name", help="render only this common route directory")
    parser.add_argument("--cases", nargs="+",
                        help="case labels to tile (default: every case directory in the sweep)")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--tile-width", type=int, default=960)
    parser.add_argument("--out", help="explicit output MP4 path; valid only for one route")
    args = parser.parse_args()

    if args.tile_width < 64 or args.tile_width % 2:
        parser.error("--tile-width must be an even integer >= 64")
    cases = args.cases or _discover_cases(args.sweep_dir)
    rows, cols = _grid_shape(len(cases))
    print(f"[noisy-waypoint-replay] {len(cases)} cases -> {rows}x{cols} grid: {', '.join(cases)}",
          flush=True)
    routes = _route_dirs(args.sweep_dir, cases)
    if args.route_name:
        if args.route_name not in routes:
            parser.error(f"route {args.route_name!r} is not common to all {len(cases)} experiments")
        routes = {args.route_name: routes[args.route_name]}
    if args.out and len(routes) != 1:
        parser.error("--out requires --route-name when the sweep contains multiple routes")

    for route_name, dirs in routes.items():
        output_path = args.out or os.path.join(
            args.sweep_dir, "videos", f"{route_name}_noisy_waypoints_{rows}x{cols}.mp4"
        )
        render_route(args.sweep_dir, route_name, dirs, args.fps, args.tile_width, output_path)


if __name__ == "__main__":
    main()
