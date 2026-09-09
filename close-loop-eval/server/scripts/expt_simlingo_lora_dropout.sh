#!/usr/bin/env bash
# Run nine SimLingo backbone LoRA-dropout cases on one route.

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
  [[ -f "${ROUTE_FILE}" ]] || { echo "[simlingo-lora-dropout] route not found: ${ROUTE_FILE}"; exit 1; }
  ROUTE_FILES=("${ROUTE_FILE}")
else
  shopt -s nullglob
  ROUTE_FILES=("${TRAJECTORY_ROUTES_DIR}"/*.xml)
  shopt -u nullglob
  if (( ${#ROUTE_FILES[@]} == 0 )); then
    echo "[simlingo-lora-dropout] no route XML found in ${TRAJECTORY_ROUTES_DIR}"
    exit 1
  fi
fi

RUN_NAME="${RUN_NAME:-simlingo_lora_dropout}"
SEED="${SIMLINGO_STOCHASTIC_SEED:-20260731}"
TIMEOUT="${SIMLINGO_LORA_DROPOUT_TIMEOUT:-300.0}"
# The magnitude sweep below varies p only. The other three axes are held here so a second
# sweep is an env override plus a fresh RUN_NAME rather than an edit:
#   strategy sampling  RUN_NAME=..._s1 SIMLINGO_STOCHASTIC_SEED=<new> (p fixed at the knee)
#   phase              SIMLINGO_LORA_DROPOUT_PHASE=both|cot
#   latch lifetime     SIMLINGO_LORA_DROPOUT_SCOPE=plan|call   (call == stock nn.Dropout)
#   depth              SIMLINGO_LORA_DROPOUT_LAYERS=8-16
SCOPE="${SIMLINGO_LORA_DROPOUT_SCOPE:-rollout}"
PHASE="${SIMLINGO_LORA_DROPOUT_PHASE:-driving}"
LAYERS="${SIMLINGO_LORA_DROPOUT_LAYERS:-all}"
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
    echo "[simlingo-lora-dropout] SKIP ${label}/${scenario} (already scored)"
    return 0
  fi

  export CLOSE_LOOP_EPISODE_TAG="${scenario}"
  mkdir -p "${case_dir}"
  echo "[simlingo-lora-dropout] --- ${label} / ${scenario} ---"

  python3 "${EVALUATOR}" \
    --host=localhost --port="${CARLA_RPC_PORT}" --routes="${route_file}" \
    --agent="${AGENT_FILE}" --agent-config="" --track=MAP --debug=0 \
    --timeout="${TIMEOUT}" --resume=1 \
    --checkpoint="${case_dir}/simulation_results.json" \
    --debug-checkpoint="${case_dir}/live_results.txt" \
    || echo "[simlingo-lora-dropout] evaluator exited non-zero for ${label}/${scenario}"

  # The checkpoint is written by now, so the reward terms get their ground truth.
  reward_pass "${case_dir}"

  # A dead server (OOM-killed mid-route) leaves the port closed -> bring it back.
  if ! is_carla_running; then
    echo "[simlingo-lora-dropout] CARLA not responding after ${label}/${scenario} -> restarting"
    restart_carla
  else
    local mem_mb
    mem_mb="$(carla_rss_mb)"
    echo "[simlingo-lora-dropout] CARLA RSS after ${label}/${scenario}: ${mem_mb} MB (limit ${CARLA_MEM_LIMIT_MB} MB)"
    if [[ "${mem_mb}" -ge "${CARLA_MEM_LIMIT_MB}" ]]; then
      echo "[simlingo-lora-dropout] RSS over threshold -> restarting CARLA before next route"
      restart_carla
    fi
  fi
}

run_case() {
  local label=$1 dropout_p=$2
  export CLOSE_LOOP_RUN_NAME="${RUN_NAME}/${label}"
  export CLOSE_LOOP_INFERENCE_OPTIONS_JSON="{\"simlingo_lora_dropout_p\":${dropout_p},\"simlingo_stochastic_seed\":${SEED},\"simlingo_lora_dropout_scope\":\"${SCOPE}\",\"simlingo_lora_dropout_phase\":\"${PHASE}\",\"simlingo_lora_dropout_layers\":\"${LAYERS}\"}"
  echo "[simlingo-lora-dropout] === ${label}: p=${dropout_p}, base_seed=${SEED}, scope=${SCOPE}, phase=${PHASE}, layers=${LAYERS}, ${#ROUTE_FILES[@]} route(s) ==="

  local route_file
  for route_file in "${ROUTE_FILES[@]}"; do
    run_route "${label}" "${route_file}"
  done
}

# Every case shares one base seed, so under scope=rollout each case masks the *same*
# channels and p alone sets how hard they are masked -- the sweep is a magnitude ladder
# along one perturbation direction, not nine unrelated subnetworks.
case "${CASE_INDEX}" in
  "")
    run_case p000 0.00
    run_case p050 0.05
    run_case p100 0.10
    run_case p150 0.15
    run_case p200 0.20
    run_case p300 0.30
    run_case p400 0.40
    run_case p500 0.50
    run_case p600 0.60
    python3 "${CLOSE_LOOP_ROOT}/clients/simlingo/trajectory-gen/lora_dropout/make_replay.py" \
      --sweep-dir "${OUTPUT_ROOT}/${RUN_NAME}" \
      || echo "[simlingo-lora-dropout] combined replay generation failed; raw runs remain available"
    ;;
  0)
    run_case p000 0.00
    run_case p200 0.20
    ;;
  1)
    run_case p050 0.05
    run_case p300 0.30
    ;;
  2)
    run_case p100 0.10
    run_case p400 0.40
    ;;
  3)
    run_case p150 0.15
    run_case p500 0.50
    ;;
  4)
    run_case p600 0.60
    ;;
esac

echo "[simlingo-lora-dropout] Done. Outputs: ${OUTPUT_ROOT}/${RUN_NAME}"
