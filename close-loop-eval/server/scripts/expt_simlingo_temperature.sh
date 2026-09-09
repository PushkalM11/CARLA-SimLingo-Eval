#!/usr/bin/env bash
# Run the four SimLingo CoT-temperature experiments sequentially on one route.

set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/common.sh"

setup_env
start_carla

TRAJECTORY_ROUTES_DIR="${CLOSE_LOOP_ROOT}/server/routes/trajectory-gen"
OUTPUT_ROOT="${CLOSE_LOOP_ROOT}/outputs"
CASE_INDEX=""
if [[ "${1:-}" =~ ^[0-3]$ ]]; then
  CASE_INDEX="$1"
  shift
fi
ROUTE_FILE="${1:-}"
[[ $# -le 1 ]] || { echo "Usage: $0 [0|1|2|3] [route.xml]"; exit 2; }

if [[ -n "${ROUTE_FILE}" ]]; then
  [[ -f "${ROUTE_FILE}" ]] || { echo "[simlingo-temp] route not found: ${ROUTE_FILE}"; exit 1; }
  ROUTE_FILES=("${ROUTE_FILE}")
else
  shopt -s nullglob
  ROUTE_FILES=("${TRAJECTORY_ROUTES_DIR}"/*.xml)
  shopt -u nullglob
  if (( ${#ROUTE_FILES[@]} == 0 )); then
    echo "[simlingo-temp] no route XML found in ${TRAJECTORY_ROUTES_DIR}"
    exit 1
  fi
fi

RUN_NAME="${RUN_NAME:-simlingo_temp}"
SEED="${SIMLINGO_STOCHASTIC_SEED:-20260731}"
TIMEOUT="${SIMLINGO_TEMPERATURE_TIMEOUT:-300.0}"
# Match B2D: skip only an evaluator result that contains a completed score.
RESUME="${RESUME:-1}"
# CARLA leaks RAM across routes and the OOM-killer reaps it (see carla-memory-oom.md).
# Restart the server whenever its RSS exceeds this many MB after a case (default 20 GB).
CARLA_MEM_LIMIT_MB="${CARLA_MEM_LIMIT_MB:-20480}"
EVALUATOR="${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator_local.py"
AGENT_FILE="${CLOSE_LOOP_ROOT}/server/close_loop_runner.py"

# The expert is rendered as route/speed waypoints and CoT in both individual and tiled
# replays. Its controls remain shadow-only and are never applied.
export CLOSE_LOOP_EXPERT="${CLOSE_LOOP_EXPERT:-1}"
export CLOSE_LOOP_OUTPUT_ROOT="${OUTPUT_ROOT}"
export CLOSE_LOOP_REPLAN_INTERVAL_S="${CLOSE_LOOP_REPLAN_INTERVAL_S:-1.0}"

run_route() {
  local label=$1 route_file=$2
  local scenario case_dir
  scenario="$(basename "${route_file}" .xml)"
  case_dir="${OUTPUT_ROOT}/${RUN_NAME}/${label}/${scenario}"

  if [[ "${RESUME}" == "1" && -s "${case_dir}/simulation_results.json" ]] \
    && grep -q '"score_composed"' "${case_dir}/simulation_results.json"; then
    echo "[simlingo-temp] SKIP ${label}/${scenario} (already scored)"
    return 0
  fi

  export CLOSE_LOOP_EPISODE_TAG="${scenario}"
  mkdir -p "${case_dir}"
  echo "[simlingo-temp] --- ${label} / ${scenario} ---"
  echo "[simlingo-temp] output=${case_dir}"

  python3 "${EVALUATOR}" \
    --host=localhost \
    --port="${CARLA_RPC_PORT}" \
    --routes="${route_file}" \
    --agent="${AGENT_FILE}" \
    --agent-config="" \
    --track=MAP \
    --debug=0 \
    --timeout="${TIMEOUT}" \
    --resume=1 \
    --checkpoint="${case_dir}/simulation_results.json" \
    --debug-checkpoint="${case_dir}/live_results.txt" \
    || echo "[simlingo-temp] evaluator exited non-zero for ${label}/${scenario}"

  # The checkpoint is written by now, so the reward terms get their ground truth.
  reward_pass "${case_dir}"

  # A dead server (OOM-killed mid-route) leaves the port closed -> bring it back.
  if ! is_carla_running; then
    echo "[simlingo-temp] CARLA not responding after ${label}/${scenario} -> restarting"
    restart_carla
  else
    local mem_mb
    mem_mb="$(carla_rss_mb)"
    echo "[simlingo-temp] CARLA RSS after ${label}/${scenario}: ${mem_mb} MB (limit ${CARLA_MEM_LIMIT_MB} MB)"
    if [[ "${mem_mb}" -ge "${CARLA_MEM_LIMIT_MB}" ]]; then
      echo "[simlingo-temp] RSS over threshold -> restarting CARLA before next route"
      restart_carla
    fi
  fi
}

run_case() {
  local label=$1 temperature=$2 top_k=$3 top_p=$4
  export CLOSE_LOOP_RUN_NAME="${RUN_NAME}/${label}"
  export CLOSE_LOOP_INFERENCE_OPTIONS_JSON="{\"simlingo_cot_temperature\":${temperature},\"simlingo_cot_top_k\":${top_k},\"simlingo_cot_top_p\":${top_p},\"simlingo_stochastic_seed\":${SEED}}"
  echo "[simlingo-temp] === ${label} ==="
  echo "[simlingo-temp] temperature=${temperature} top_k=${top_k} top_p=${top_p} base_seed=${SEED}"
  echo "[simlingo-temp] ${#ROUTE_FILES[@]} route(s)"

  local route_file
  for route_file in "${ROUTE_FILES[@]}"; do
    run_route "${label}" "${route_file}"
  done
}

# The deterministic reference uses true argmax (temperature 0, no truncation). The three
# sampled cases hold top-k/top-p fixed so temperature is the only experimental variable.
case "${CASE_INDEX}" in
  "")
    run_case greedy 0.0 null null
    run_case t035 0.35 50 0.90
    run_case t065 0.65 50 0.90
    run_case t090 0.90 50 0.90
    python3 "${CLOSE_LOOP_ROOT}/clients/simlingo/trajectory-gen/cot/make_replay.py" \
      --sweep-dir "${OUTPUT_ROOT}/${RUN_NAME}" \
      || echo "[simlingo-temp] combined replay generation failed; raw runs remain available"
    ;;
  0) run_case greedy 0.0 null null ;;
  1) run_case t035 0.35 50 0.90 ;;
  2) run_case t065 0.65 50 0.90 ;;
  3) run_case t090 0.90 50 0.90 ;;
esac

echo "[simlingo-temp] Done. Outputs: ${OUTPUT_ROOT}/${RUN_NAME}"
