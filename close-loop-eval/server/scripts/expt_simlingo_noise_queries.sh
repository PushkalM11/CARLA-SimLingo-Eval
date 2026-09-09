#!/usr/bin/env bash
# Run nine learned SimLingo decoder-query-noise cases on one route.

set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/common.sh"

setup_env
start_carla

TRAJECTORY_ROUTES_DIR="${CLOSE_LOOP_ROOT}/server/routes/trajectory-gen"
OUTPUT_ROOT="${CLOSE_LOOP_ROOT}/outputs"
CASE_INDEX=""
if [[ "${1:-}" =~ ^[0-4]$ ]]; then
  CASE_INDEX="$1"
  shift
fi
ROUTE_FILE="${1:-}"
[[ $# -le 1 ]] || { echo "Usage: $0 [0|1|2|3|4] [route.xml]"; exit 2; }

if [[ -n "${ROUTE_FILE}" ]]; then
  [[ -f "${ROUTE_FILE}" ]] || { echo "[simlingo-noisy-queries] route not found: ${ROUTE_FILE}"; exit 1; }
  ROUTE_FILES=("${ROUTE_FILE}")
else
  shopt -s nullglob
  ROUTE_FILES=("${TRAJECTORY_ROUTES_DIR}"/*.xml)
  shopt -u nullglob
  if (( ${#ROUTE_FILES[@]} == 0 )); then
    echo "[simlingo-noisy-queries] no route XML found in ${TRAJECTORY_ROUTES_DIR}"
    exit 1
  fi
fi

RUN_NAME="${RUN_NAME:-simlingo_noisy_queries}"
SEED="${SIMLINGO_STOCHASTIC_SEED:-20260731}"
TIMEOUT="${SIMLINGO_NOISY_QUERIES_TIMEOUT:-300.0}"
# Match B2D: skip only an evaluator result that contains a completed score.
RESUME="${RESUME:-1}"
# CARLA leaks RAM across routes and the OOM-killer reaps it (see carla-memory-oom.md).
# Restart the server whenever its RSS exceeds this many MB after a case (default 20 GB).
CARLA_MEM_LIMIT_MB="${CARLA_MEM_LIMIT_MB:-20480}"
EVALUATOR="${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator_local.py"
AGENT_FILE="${CLOSE_LOOP_ROOT}/server/close_loop_runner.py"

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
    echo "[simlingo-noisy-queries] SKIP ${label}/${scenario} (already scored)"
    return 0
  fi

  export CLOSE_LOOP_EPISODE_TAG="${scenario}"
  mkdir -p "${case_dir}"
  echo "[simlingo-noisy-queries] --- ${label} / ${scenario} ---"

  python3 "${EVALUATOR}" \
    --host=localhost --port="${CARLA_RPC_PORT}" --routes="${route_file}" \
    --agent="${AGENT_FILE}" --agent-config="" --track=MAP --debug=0 \
    --timeout="${TIMEOUT}" --resume=1 \
    --checkpoint="${case_dir}/simulation_results.json" \
    --debug-checkpoint="${case_dir}/live_results.txt" \
    || echo "[simlingo-noisy-queries] evaluator exited non-zero for ${label}/${scenario}"

  # The checkpoint is written by now, so the reward terms get their ground truth.
  reward_pass "${case_dir}"

  # A dead server (OOM-killed mid-route) leaves the port closed -> bring it back.
  if ! is_carla_running; then
    echo "[simlingo-noisy-queries] CARLA not responding after ${label}/${scenario} -> restarting"
    restart_carla
  else
    local mem_mb
    mem_mb="$(carla_rss_mb)"
    echo "[simlingo-noisy-queries] CARLA RSS after ${label}/${scenario}: ${mem_mb} MB (limit ${CARLA_MEM_LIMIT_MB} MB)"
    if [[ "${mem_mb}" -ge "${CARLA_MEM_LIMIT_MB}" ]]; then
      echo "[simlingo-noisy-queries] RSS over threshold -> restarting CARLA before next route"
      restart_carla
    fi
  fi
}

run_case() {
  local label=$1 fraction=$2
  export CLOSE_LOOP_RUN_NAME="${RUN_NAME}/${label}"
  export CLOSE_LOOP_INFERENCE_OPTIONS_JSON="{\"simlingo_route_query_noise_fraction\":${fraction},\"simlingo_speed_query_noise_fraction\":${fraction},\"simlingo_stochastic_seed\":${SEED}}"
  echo "[simlingo-noisy-queries] === ${label}: route=speed=${fraction}, base_seed=${SEED}, ${#ROUTE_FILES[@]} route(s) ==="

  local route_file
  for route_file in "${ROUTE_FILES[@]}"; do
    run_route "${label}" "${route_file}"
  done
}

# The same base seed makes query-noise magnitude the only configured difference.
# Labels are zero-padded to four digits so a plain sort stays ascending past n1000.
case "${CASE_INDEX}" in
  "")
    run_case n0000 0.00
    run_case n0020 0.02
    run_case n0040 0.04
    run_case n0100 0.10
    run_case n0200 0.20
    run_case n0400 0.40
    run_case n0800 0.80
    run_case n1000 1.00
    run_case n2000 2.00
    python3 "${CLOSE_LOOP_ROOT}/clients/simlingo/trajectory-gen/noisy_queries/make_replay.py" \
      --sweep-dir "${OUTPUT_ROOT}/${RUN_NAME}" \
      || echo "[simlingo-noisy-queries] combined replay generation failed; raw runs remain available"
    ;;
  0)
    run_case n0000 0.00
    run_case n0400 0.40
    ;;
  1)
    run_case n0020 0.02
    run_case n0800 0.80
    ;;
  2)
    run_case n0040 0.04
    run_case n1000 1.00
    ;;
  3)
    run_case n0100 0.10
    run_case n2000 2.00
    ;;
  4)
    run_case n0200 0.20
    ;;
esac

echo "[simlingo-noisy-queries] Done. Outputs: ${OUTPUT_ROOT}/${RUN_NAME}"
