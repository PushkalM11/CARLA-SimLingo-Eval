#!/usr/bin/env bash
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/common.sh"

# Garage defaults: /carla sim + carla-garage leaderboard_autopilot (bench2drive routes
# are leaderboard-2.0 XML and parse under this evaluator). No f2d overrides here.
setup_env

# --- Select which of the 10 test-set portions to run -------------------------
PORTION="${1:-}"
[[ -n "${PORTION}" ]] || { echo "usage: $(basename "$0") <portion 1..10>"; exit 1; }
PORTION="$((10#${PORTION}))"                                     # tolerate 1 or 01
(( PORTION >= 1 && PORTION <= 10 )) || { echo "[run_simlingo_b2d] ERROR: portion must be 1..10 (got '$1')"; exit 1; }
SPLIT="$(printf '%02d' "${PORTION}")"

ROUTES_DIR="${CLOSE_LOOP_ROOT}/server/routes/b2d-test-set"
ROUTE_FILE="${ROUTES_DIR}/split_${SPLIT}.xml"

RUN_NAME="${RUN_NAME:-simlingo_b2d}"
TRACK="${TRACK:-MAP}"
TM_PORT="${TM_PORT:-8000}"
TIMEOUT="${TIMEOUT:-600.0}"
RESUME="${RESUME:-1}"
# CARLA leaks RAM across routes and the OOM-killer reaps it (see carla-memory-oom.md).
# Restart the server whenever its RSS exceeds this many MB after a route (default 20 GB).
CARLA_MEM_LIMIT_MB="${CARLA_MEM_LIMIT_MB:-20480}"

AGENT_FILE="${CLOSE_LOOP_ROOT}/server/close_loop_runner.py"      # generic proxy -> simlingo
EVALUATOR="${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator_local.py"

# Save folder is structured per portion: outputs/<run>/split_<NN>/
OUT_ROOT="${CLOSE_LOOP_ROOT}/outputs/${RUN_NAME}/split_${SPLIT}"
RES_DIR="${OUT_ROOT}/res"                                        # <id>_res.json -> result parser
LOG_DIR="${OUT_ROOT}/logs"

# Both containers write per-route artifacts under <OUTPUT_ROOT>/<RUN_NAME>/<route_id>/;
# keep them inside this portion's folder too.
export CLOSE_LOOP_OUTPUT_ROOT="${OUT_ROOT}"
export CLOSE_LOOP_RUN_NAME="frames"

# --- Preflight ---------------------------------------------------------------
[[ -x "${CARLA_ROOT}/CarlaUE4.sh" ]] || { echo "[run_simlingo_b2d] ERROR: CARLA not found at ${CARLA_ROOT}"; exit 1; }
[[ -f "${ROUTE_FILE}" ]]            || { echo "[run_simlingo_b2d] ERROR: split not found: ${ROUTE_FILE}"; exit 1; }
[[ -f "${EVALUATOR}" ]]            || { echo "[run_simlingo_b2d] ERROR: evaluator not found: ${EVALUATOR}"; exit 1; }
mkdir -p "${RES_DIR}" "${LOG_DIR}"

# Route ids in this split, in document order. --routes-subset selects by id.
mapfile -t route_ids < <(grep -o 'route id="[0-9]*"' "${ROUTE_FILE}" | grep -o '[0-9]*')
n=${#route_ids[@]}
(( n > 0 )) || { echo "[run_simlingo_b2d] ERROR: no routes found in ${ROUTE_FILE}"; exit 1; }

start_carla

echo "[run_simlingo_b2d] === ${RUN_NAME} : split ${SPLIT} ==="
echo "[run_simlingo_b2d] simulator : ${CARLA_ROOT} (port ${CARLA_RPC_PORT})"
echo "[run_simlingo_b2d] inference : ${INFERENCE_HOST}:${INFERENCE_PORT}"
echo "[run_simlingo_b2d] agent     : ${AGENT_FILE} (track=${TRACK})"
echo "[run_simlingo_b2d] routes    : ${n} route(s) from ${ROUTE_FILE}"
echo "[run_simlingo_b2d] output    : ${OUT_ROOT}"

# --- Evaluate one route per evaluator process --------------------------------
i=0
for route_id in "${route_ids[@]}"; do
  i=$((i + 1))
  result_file="${RES_DIR}/${route_id}_res.json"
  debug_file="${LOG_DIR}/${route_id}_live.txt"
  console_log="${LOG_DIR}/${route_id}.txt"

  # Resume: skip a route that already produced a score. Crashed routes (no score_composed) re-run.
  if [[ "${RESUME}" == "1" && -s "${result_file}" ]] && grep -q '"score_composed"' "${result_file}" 2>/dev/null; then
    echo "[run_simlingo_b2d] (${i}/${n}) SKIP route ${route_id} (already scored)"
    continue
  fi

  echo "[run_simlingo_b2d] (${i}/${n}) === route ${route_id} ==="
  echo "[run_simlingo_b2d] log       : ${console_log}"

  # Name the route folder (and hence its replay video) after the scenario instead of the
  # leaderboard's split_NN_route0_TIMESTAMP. close_loop_runner honours CLOSE_LOOP_EPISODE_TAG.
  scenario="$(ROUTE_FILE="${ROUTE_FILE}" RID="${route_id}" python3 -c '
import os, re
xml = open(os.environ["ROUTE_FILE"]).read()
m = re.search(r"<route\s+id=\"%s\"[^>]*>(.*?)</route>" % re.escape(os.environ["RID"]), xml, re.S)
s = m and re.search(r"<scenario\s+name=\"[^\"]*\"\s+type=\"([^\"]+)\"", m.group(1))
print(s.group(1) if s else "Route")')"
  export CLOSE_LOOP_EPISODE_TAG="${scenario}__r${route_id}"

  python3 "${EVALUATOR}" \
    --host=localhost \
    --port="${CARLA_RPC_PORT}" \
    --traffic-manager-port="${TM_PORT}" \
    --routes="${ROUTE_FILE}" \
    --routes-subset="${route_id}" \
    --agent="${AGENT_FILE}" \
    --agent-config="" \
    --track="${TRACK}" \
    --debug=0 \
    --timeout="${TIMEOUT}" \
    --resume=1 \
    --checkpoint="${result_file}" \
    --debug-checkpoint="${debug_file}" \
    2>&1 | tee "${console_log}" \
    || echo "[run_simlingo_b2d] evaluator exited non-zero for route ${route_id}"

  # This driver keeps its checkpoint in res/, so the scorer is pointed at it explicitly.
  reward_pass "${OUT_ROOT}/frames/${CLOSE_LOOP_EPISODE_TAG}" "${result_file}"

  # A dead server (OOM-killed mid-route) leaves the port closed -> bring it back.
  if ! is_carla_running; then
    echo "[run_simlingo_b2d] CARLA not responding after route ${route_id} -> restarting"
    restart_carla
  else
    mem_mb="$(carla_rss_mb)"
    echo "[run_simlingo_b2d] CARLA RSS after route ${route_id}: ${mem_mb} MB (limit ${CARLA_MEM_LIMIT_MB} MB)"
    if [[ "${mem_mb}" -ge "${CARLA_MEM_LIMIT_MB}" ]]; then
      echo "[run_simlingo_b2d] RSS over threshold -> restarting CARLA before next route"
      restart_carla
    fi
  fi
done

echo "[run_simlingo_b2d] Done. Per-route results for split ${SPLIT} in ${RES_DIR}"
