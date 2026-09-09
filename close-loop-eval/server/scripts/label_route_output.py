"""Rename one finished route's frames folder and replay video to carry its score.

Usage (from a run script, right after the evaluator returns for a route):
    python3 label_route_output.py --run-dir <OUT_ROOT>/frames \
                                  --tag "<CLOSE_LOOP_EPISODE_TAG>" \
                                  --result <RES_DIR>/<route>.json

Turns the plain ``<Scenario>__r<id>`` name the agent wrote during the drive into

    <Scenario>__r<id>__DS042.7__RC100.0__IS0.43__collVehx1

renaming both ``<run-dir>/<tag>/`` and ``<run-dir>/videos/<tag>.mp4``. The score is only
known once the evaluator has written its checkpoint, which is why this runs afterwards
rather than inside the agent.

The trailing token is the infraction that cost the most driving score, so the filename
answers "how bad, and why" at a glance. Routes that ended cleanly get ``clean``; routes
with no usable result get ``DSna`` plus the entry status.

Never fails the caller: any problem is reported on stdout and the exit code stays 0.
"""

import argparse
import json
import os
import re
import sys
import time

# leaderboard/utils/statistics_manager_local.py: PENALTY_VALUE_DICT. Each occurrence
# multiplies the infraction score by this coefficient, so damage grows with the count.
PENALTY_COEFF = {
    "collisions_pedestrian": 0.5,
    "collisions_vehicle": 0.6,
    "collisions_layout": 0.65,
    "red_light": 0.7,
    "stop_infraction": 0.8,
    "scenario_timeouts": 0.7,
    "yield_emergency_vehicle_infractions": 0.7,
}
# Events that terminate the route instead of scaling the score: whenever one fires it is
# the reason the run ended, so it outranks any multiplicative penalty.
ROUTE_ENDING = ("route_dev", "vehicle_blocked", "route_timeout")
# Percentage-based penalties (PENALTY_PERC_DICT); the summary JSON has no percentage, so
# they rank last and only surface when nothing else went wrong.
PERCENTAGE_BASED = ("outside_route_lanes", "min_speed_infractions")

SHORT_NAME = {
    "collisions_vehicle": "collVeh",
    "collisions_pedestrian": "collPed",
    "collisions_layout": "collLayout",
    "outside_route_lanes": "offroad",
    "route_dev": "routeDev",
    "red_light": "redLight",
    "stop_infraction": "stopSign",
    "min_speed_infractions": "minSpeed",
    "yield_emergency_vehicle_infractions": "yieldEV",
    "scenario_timeouts": "scenTimeout",
    "vehicle_blocked": "blocked",
    "route_timeout": "routeTimeout",
}


def _counts(record):
    """{infraction name: count}, dropping the ones that never fired."""
    counts = {}
    for name, value in (record.get("infractions") or {}).items():
        count = len(value) if isinstance(value, list) else int(value or 0)
        if count:
            counts[name] = count
    return counts


def _top_issue(counts, score_penalty):
    """The infraction that cost the most score, as ``<shortname>x<count>``.

    Damage is the fraction of the infraction score a type destroyed:

    - route-ending events (they truncate the route outright) score 1.0 and always win;
    - multiplicative penalties cost ``1 - coeff**count``, straight from the leaderboard's
      PENALTY_VALUE_DICT;
    - percentage-based penalties (min speed, off-road) have no coefficient in the summary
      JSON, so they get the *residual*: dividing the final infraction score by the
      multiplicative part leaves exactly what they cost. With both present the residual
      goes to the higher-count one, which is the only place this is approximate.

    Ties break on count then name so the label is deterministic.
    """
    if not counts:
        return "clean"

    damages = {}
    multiplicative = 1.0
    for name, count in counts.items():
        if name in ROUTE_ENDING:
            damages[name] = 1.0
        elif name in PENALTY_COEFF:
            damages[name] = 1.0 - PENALTY_COEFF[name] ** count
            multiplicative *= PENALTY_COEFF[name] ** count
        elif name not in PERCENTAGE_BASED:
            damages[name] = 0.005  # unknown type: rank last but still name it

    percentage = [name for name in counts if name in PERCENTAGE_BASED]
    if percentage:
        residual = 1.0
        if score_penalty is not None and multiplicative > 0:
            residual = min(1.0, max(0.0, float(score_penalty) / multiplicative))
        blamed = max(percentage, key=lambda name: (counts[name], name))
        damages[blamed] = 1.0 - residual

    name = max(damages, key=lambda key: (damages[key], counts[key], key))
    return f"{SHORT_NAME.get(name, name)}x{counts[name]}"


def _label(tag, result_path):
    """``<tag>__DS...__RC...__IS...__<top issue>``, or a DSna variant if unscored."""
    try:
        with open(result_path) as handle:
            data = json.load(handle)
        records = data["_checkpoint"]["records"]
    except (OSError, KeyError, ValueError, TypeError):
        records = []
    if not records:
        return f"{tag}__DSna__noresult"

    record = records[-1]
    scores = record.get("scores") or {}
    if "score_composed" not in scores:
        status = re.sub(r"[^A-Za-z0-9]+", "-", str(record.get("status", "unknown"))).strip("-")
        return f"{tag}__DSna__{status or 'unknown'}"

    return (f"{tag}"
            f"__DS{float(scores['score_composed']):05.1f}"
            f"__RC{float(scores.get('score_route', 0.0)):05.1f}"
            f"__IS{float(scores.get('score_penalty', 0.0)):04.2f}"
            f"__{_top_issue(_counts(record), scores.get('score_penalty'))}")


def _wait_for_render(run_dir, tag, timeout_s, grace_s=30.0):
    """Block until the client's replay has landed in ``videos/``, or clearly is not coming.

    The inference client renders each replay *asynchronously* after the route closes, and
    only moves the mp4 into ``videos/`` once it finishes. Renaming the route folder before
    that pulls the frame paths out from under the renderer: every remaining ``imread``
    fails, the video is silently truncated, and the final move raises. So the rename has
    to wait for the finished file.

    Returns early when nothing is in flight — if no ``replay.mp4`` is growing for
    ``grace_s``, a route that never renders costs seconds rather than the full timeout.
    """
    finished = os.path.join(run_dir, "videos", f"{tag}.mp4")
    partial = os.path.join(run_dir, tag, "replay.mp4")
    deadline = time.time() + timeout_s
    last_size, last_change = -1, time.time()
    while time.time() < deadline:
        if os.path.exists(finished):
            return True
        size = os.path.getsize(partial) if os.path.exists(partial) else -1
        if size != last_size:
            last_size, last_change = size, time.time()      # render is making progress
        elif time.time() - last_change > grace_s:
            return False                                    # nothing in flight
        time.sleep(2)
    return False


def _unique_label(run_dir, label):
    """A label free for *both* the folder and the video, suffixing ``__2``, ``__3``…

    Uniquified once and applied to both so the pair can never drift apart: the video
    ``videos/<label>.mp4`` always sits next to the folder ``<label>/`` that produced it.
    """
    base, attempt = label, 1
    while (os.path.exists(os.path.join(run_dir, label))
           or os.path.exists(os.path.join(run_dir, "videos", f"{label}.mp4"))):
        attempt += 1
        label = f"{base}__{attempt}"
    return label


def _rename(src, dst):
    """Rename ``src`` to ``dst`` if it exists; reports whether there was anything to move."""
    if not os.path.exists(src):
        return False
    if os.path.abspath(src) != os.path.abspath(dst):
        os.rename(src, dst)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True,
                        help="the frames dir holding <tag>/ and videos/")
    parser.add_argument("--tag", required=True, help="CLOSE_LOOP_EPISODE_TAG for the route")
    parser.add_argument("--result", required=True, help="evaluator checkpoint JSON")
    parser.add_argument("--wait-video-s", type=float, default=900.0,
                        help="how long to wait for the client's replay before renaming "
                             "anyway (0 disables the wait)")
    args = parser.parse_args()

    route_dir = os.path.join(args.run_dir, args.tag)
    if not os.path.isdir(route_dir):
        print(f"[label] no route dir for {args.tag} (route produced no frames), skipping")
        return

    if args.wait_video_s > 0 and not _wait_for_render(args.run_dir, args.tag,
                                                      args.wait_video_s):
        print(f"[label] {args.tag}: no replay appeared, labelling the folder anyway")

    label = _unique_label(args.run_dir, _label(args.tag, args.result))
    _rename(route_dir, os.path.join(args.run_dir, label))
    has_video = _rename(os.path.join(args.run_dir, "videos", f"{args.tag}.mp4"),
                        os.path.join(args.run_dir, "videos", f"{label}.mp4"))
    print(f"[label] {args.tag} -> {label}"
          f"{'' if has_video else ' (no video rendered)'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - labelling must never fail a run
        print(f"[label] skipped: {exc}")
        sys.exit(0)
