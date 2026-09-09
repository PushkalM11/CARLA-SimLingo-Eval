#!/usr/bin/env bash
# Env:
#   RUN_NAME     base run name (default: simlingo_f2d_<date>)
#   ROUTES_GLOB  route-file selector when no route arg is given (default: *.xml = all)
#   RESUME       1 = skip already-scored routes (default: 1)
#   TIMEOUT      per-route evaluator timeout, seconds (default: 600.0)
#   F2D_ROOT     fail2drive mount inside the container (default: /workspace/fail2drive)
set -euo pipefail

export CARLA_WORLD_PORT="${CARLA_WORLD_PORT:-16180}"
export CARLA_RPC_PORT="${CARLA_RPC_PORT:-16180}"

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/common.sh"

F2D_ROOT="${F2D_ROOT:-/workspace/fail2drive}"
export CARLA_ROOT="${F2D_CARLA_ROOT:-${F2D_ROOT}/f2d_carla}"        # sim w/ novel assets
export WORK_DIR="${F2D_ROOT}"
export LEADERBOARD_ROOT="${F2D_ROOT}/leaderboard"
export SCENARIO_RUNNER_ROOT="${F2D_ROOT}/scenario_runner"

setup_env

export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla:${SCENARIO_RUNNER_ROOT}:${LEADERBOARD_ROOT}:${WORK_DIR}:${WORK_DIR}/team_code:${CLOSE_LOOP_ROOT}/clients:${CLOSE_LOOP_ROOT}/server"

RUN_NAME="simlingo_f2d"
ROUTES_DIR="${WORK_DIR}/fail2drive_split"

ROUTES_GLOB="${ROUTES_GLOB:-*.xml}"
TRACK="${TRACK:-MAP}"

TM_PORT="${TM_PORT:-8000}"
TIMEOUT="${TIMEOUT:-600.0}"
RESUME="${RESUME:-1}"
# CARLA leaks RAM across routes and the OOM-killer reaps it (see carla-memory-oom.md).
# Restart the server whenever its RSS exceeds this many MB after a route (default 20 GB).
CARLA_MEM_LIMIT_MB="${CARLA_MEM_LIMIT_MB:-20480}"

AGENT_FILE="${CLOSE_LOOP_ROOT}/server/close_loop_runner.py"        # generic proxy -> simlingo

OUT_ROOT="${CLOSE_LOOP_ROOT}/outputs/${RUN_NAME}"
RES_DIR="${OUT_ROOT}/res"                                          # <id>_res.json -> f2d_result_parser
LOG_DIR="${OUT_ROOT}/logs"
EVALUATOR="${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator_local.py"

export CLOSE_LOOP_OUTPUT_ROOT="${OUT_ROOT}"
export CLOSE_LOOP_RUN_NAME="frames"

# --- Preflight ---------------------------------------------------------------
[[ -x "${CARLA_ROOT}/CarlaUE4.sh" ]] || { echo "[run_simlingo_f2d] ERROR: f2d_carla not found at ${CARLA_ROOT} (is fail2drive mounted into the garage container? download fail2drive_simulator.tar.gz)"; exit 1; }
[[ -d "${ROUTES_DIR}" ]]            || { echo "[run_simlingo_f2d] ERROR: routes dir not found: ${ROUTES_DIR} (is fail2drive mounted into the garage container?)"; exit 1; }
[[ -f "${EVALUATOR}" ]]            || { echo "[run_simlingo_f2d] ERROR: evaluator not found: ${EVALUATOR}"; exit 1; }
mkdir -p "${RES_DIR}" "${LOG_DIR}"

shopt -s nullglob
if [[ $# -ge 1 ]]; then
  arg="$1"
  if [[ -f "${arg}" ]]; then
    route_path="${arg}"                                     # a path that exists as given
  else
    route_path="${ROUTES_DIR}/${arg%.xml}.xml"              # bare name -> under the split
  fi
  [[ -f "${route_path}" ]] || { echo "[run_simlingo_f2d] ERROR: route not found: ${arg} (looked in ${ROUTES_DIR})"; exit 1; }
  routes=( "${route_path}" )
else
  routes=( "${ROUTES_DIR}"/${ROUTES_GLOB} )
  if [[ ${#routes[@]} -eq 0 ]]; then
    echo "[run_simlingo_f2d] ERROR: no routes matched ${ROUTES_DIR}/${ROUTES_GLOB}"; exit 1
  fi
  IFS=$'\n' routes=($(sort <<<"${routes[*]}")); unset IFS
fi

start_carla

echo "[run_simlingo_f2d] === ${RUN_NAME} ==="
echo "[run_simlingo_f2d] simulator : ${CARLA_ROOT} (port ${CARLA_RPC_PORT})"
echo "[run_simlingo_f2d] inference : ${INFERENCE_HOST}:${INFERENCE_PORT}"
echo "[run_simlingo_f2d] agent     : ${AGENT_FILE} (track=${TRACK})"
echo "[run_simlingo_f2d] routes    : ${#routes[@]} file(s) from ${ROUTES_DIR}/${ROUTES_GLOB}"
echo "[run_simlingo_f2d] results   : ${RES_DIR}"

# --- Evaluate one route file per evaluator process ---------------------------
i=0
for route in "${routes[@]}"; do
  i=$((i + 1))
  stem="$(basename "${route}" .xml)"
  route_id="${stem##*_}"                                           # e.g. 1075 / 0035
  result_file="${RES_DIR}/${route_id}_res.json"
  debug_file="${LOG_DIR}/${route_id}_live.txt"
  console_log="${LOG_DIR}/${stem}.txt"                             # full terminal output for this route

  # Resume: skip a route that already produced a score. Crashed routes (no score_composed) are re-run.
  if [[ "${RESUME}" == "1" && -s "${result_file}" ]] && grep -q '"score_composed"' "${result_file}" 2>/dev/null; then
    echo "[run_simlingo_f2d] (${i}/${#routes[@]}) SKIP ${stem} (already scored)"
    continue
  fi

  echo "[run_simlingo_f2d] (${i}/${#routes[@]}) === ${stem} (id=${route_id}) ==="
  echo "[run_simlingo_f2d] log       : ${console_log}"
  python3 "${EVALUATOR}" \
    --host=localhost \
    --port="${CARLA_RPC_PORT}" \
    --traffic-manager-port="${TM_PORT}" \
    --routes="${route}" \
    --agent="${AGENT_FILE}" \
    --agent-config="" \
    --track="${TRACK}" \
    --debug=0 \
    --timeout="${TIMEOUT}" \
    --resume=1 \
    --checkpoint="${result_file}" \
    --debug-checkpoint="${debug_file}" \
    2>&1 | tee "${console_log}" \
    || echo "[run_simlingo_f2d] evaluator exited non-zero for ${stem}"

  # Checkpoint lives in res/, so the scorer is pointed at it explicitly. This driver also
  # leaves CLOSE_LOOP_EPISODE_TAG unset, so close_loop_runner names the route dir after the
  # leaderboard's route index — not knowable here, hence the most-recently-written dir.
  reward_pass "$(ls -1dt "${OUT_ROOT}"/frames/*/ 2>/dev/null | head -1)" "${result_file}"

  # A dead server (OOM-killed mid-route) leaves the port closed -> bring it back.
  if ! is_carla_running; then
    echo "[run_simlingo_f2d] CARLA not responding after ${stem} -> restarting"
    restart_carla
  else
    mem_mb="$(carla_rss_mb)"
    echo "[run_simlingo_f2d] CARLA RSS after ${stem}: ${mem_mb} MB (limit ${CARLA_MEM_LIMIT_MB} MB)"
    if [[ "${mem_mb}" -ge "${CARLA_MEM_LIMIT_MB}" ]]; then
      echo "[run_simlingo_f2d] RSS over threshold -> restarting CARLA before next route"
      restart_carla
    fi
  fi
done

echo "[run_simlingo_f2d] Done. Per-route results in ${RES_DIR}"
echo "[run_simlingo_f2d] Score it:"
echo "    python3 ${WORK_DIR}/tools/f2d_result_parser.py ${RES_DIR} --method SimLingo"
# Run the scoring with following command:
# python3 f2d_result_parser.py \
#   /home/pushkalm11/VLA-Carla/close-loop-eval/outputs/simlingo_f2d_p1 \
#   --route-dir /home/pushkalm11/VLA-Carla/fail2drive/fail2drive_split \
#   --method SimLingo