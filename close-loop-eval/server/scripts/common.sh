#!/usr/bin/env bash
# Shared close-loop garage helpers, sourced by every per-model run script:
#
#   source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
#   setup_env
#   start_carla
#
# Provides setup_env() (paths, ports, PYTHONPATH, track) and start_carla() (boot the
# CARLA server + poll until up). Per-model scripts add only their own run_route calls.
# msgpack is baked into the images — nothing is pip-installed here.

# Resolve the close-loop root from this file's location (works when sourced).
COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLOSE_LOOP_ROOT="$(cd "${COMMON_DIR}/../.." && pwd)"
ROUTES_DIR="${CLOSE_LOOP_ROOT}/server/routes"

CARLA_WORLD_PORT=${CARLA_WORLD_PORT:-15180}
CARLA_RPC_PORT=${CARLA_RPC_PORT:-15180}

setup_env() {
  # CARLA + carla-garage leaderboard locations (match the garage image layout).
  export CARLA_ROOT=${CARLA_ROOT:-/carla}
  export WORK_DIR=${WORK_DIR:-/workspace/carla-garage}
  export LEADERBOARD_ROOT=${LEADERBOARD_ROOT:-${WORK_DIR}/leaderboard_autopilot}
  export SCENARIO_RUNNER_ROOT=${SCENARIO_RUNNER_ROOT:-${WORK_DIR}/scenario_runner_autopilot}

  # close-loop-eval/clients is on the path only for the shared wire_protocol; the garage never
  # imports model code. close-loop-eval/server holds the generic agent.
  export PYTHONPATH=/carla/PythonAPI/carla:${SCENARIO_RUNNER_ROOT}:${LEADERBOARD_ROOT}:${WORK_DIR}:${WORK_DIR}/team_code:${CLOSE_LOOP_ROOT}/clients:${CLOSE_LOOP_ROOT}/server

  # Track.MAP gives the agent privileged map/actor access (used for the ego pose history).
  export CHALLENGE_TRACK_CODENAME=${CHALLENGE_TRACK_CODENAME:-MAP}

  # Inference container endpoint (loopback over host networking).
  export INFERENCE_HOST=${INFERENCE_HOST:-127.0.0.1}
  export INFERENCE_PORT=${INFERENCE_PORT:-9911}

  export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}
}

is_carla_running() {
  python3 -c "import socket; s=socket.socket(); ok=(s.connect_ex(('127.0.0.1',${CARLA_RPC_PORT}))==0); s.close(); exit(0 if ok else 1)" 2>/dev/null
}

start_carla() {
  if is_carla_running; then
    echo "[common] CARLA already running on port ${CARLA_RPC_PORT}."
    return 0
  fi
  echo "[common] Starting CARLA server..."
  nohup "${CARLA_ROOT}/CarlaUE4.sh" \
    --carla-world-port="${CARLA_WORLD_PORT}" \
    -opengl \
    -nosound \
    -RenderOffscreen \
    -quality-level=Epic \
    > /tmp/carla_server.log 2>&1 &

  local retries=0
  while ! is_carla_running && [ $retries -lt 60 ]; do
    sleep 2
    retries=$((retries + 1))
    echo "[common] Waiting for CARLA... ($retries/60)"
  done
  if ! is_carla_running; then
    echo "[common] ERROR: CARLA failed to start. See /tmp/carla_server.log"
    exit 1
  fi
  echo "[common] CARLA is up on port ${CARLA_RPC_PORT}."
}

# Total resident memory (MB) of the CARLA server process(es). Summed from /proc
# VmRSS so it tracks the actual UE4 footprint, not the whole container.
carla_rss_mb() {
  local total=0 pid rss
  for pid in $(pgrep -f CarlaUE4 2>/dev/null); do
    rss=$(awk '/^VmRSS:/{print $2}' "/proc/${pid}/status" 2>/dev/null)
    [ -n "${rss}" ] && total=$((total + rss))
  done
  echo $((total / 1024))
}

kill_carla() {
  pkill -9 -f CarlaUE4 2>/dev/null || true
  sleep 5
}

# Kill and relaunch the CARLA server (frees leaked RAM before the next route).
restart_carla() {
  echo "[common] Restarting CARLA server..."
  kill_carla
  start_carla
}

# Score a finished route, and optionally render its reward-analysis video.
#
#   reward_pass <route_dir> [results_json]
#
# Runs garage-side, after the evaluator returns — which is the earliest point the route's
# leaderboard checkpoint is on disk. (The agent's destroy() fires before the statistics
# manager writes it, so scoring from there would silently lose every ground-truth term:
# collisions, driving score, outside-route-lanes.) Everything it reads is on the shared
# outputs mount, and unlike make_replay it draws nothing model-specific, so it lives here
# rather than in a per-model client.
#
# Scoring is cheap and always runs. The video roughly doubles the per-route render cost —
# the same order as the standard replay the client already renders — and is on by default;
# set CLOSE_LOOP_REWARD_REPLAY=0 to skip it. Both are best-effort: a failure here must never
# take down a sweep that has already produced its artifacts.
reward_pass() {
  local route_dir=${1%/} results_json=${2:-}
  local tools="${CLOSE_LOOP_ROOT}/tools"

  [[ -f "${route_dir}/inferences.jsonl" ]] || return 0

  local args=(--route-dir "${route_dir}")
  [[ -n "${results_json}" ]] && args+=(--results-json "${results_json}")
  python3 "${tools}/reward_scorer.py" "${args[@]}" \
    || { echo "[reward] scoring failed for ${route_dir}"; return 0; }

  [[ "${CLOSE_LOOP_REWARD_REPLAY:-1}" == "1" ]] || return 0

  # Collected next to the standard replays' videos/, never mixed in with them.
  local videos_dir="$(dirname "${route_dir}")/reward_videos"
  mkdir -p "${videos_dir}"
  # reward_replay imports reward_scorer as a plain module, so tools/ must be importable.
  PYTHONPATH="${tools}:${PYTHONPATH}" python3 "${tools}/reward_replay.py" \
    --route-dir "${route_dir}" \
    --out "${videos_dir}/$(basename "${route_dir}").mp4" \
    || echo "[reward] replay render failed for ${route_dir}"
}
