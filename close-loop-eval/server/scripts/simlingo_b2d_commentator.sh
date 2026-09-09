#!/usr/bin/env bash
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/common.sh"

setup_env

export CLOSE_LOOP_EXPERT=1                                       # turn the commentator on

# --- Select which of the 10 test-set portions to run -------------------------
PORTION="${1:-}"
[[ -n "${PORTION}" ]] || { echo "usage: $(basename "$0") <portion 1..10>"; exit 1; }
PORTION="$((10#${PORTION}))"                                     # tolerate 1 or 01
(( PORTION >= 1 && PORTION <= 10 )) || { echo "[b2d_commentator] ERROR: portion must be 1..10 (got '$1')"; exit 1; }
SPLIT="$(printf '%02d' "${PORTION}")"

ROUTES_DIR="${CLOSE_LOOP_ROOT}/server/routes/b2d-test-set"
ROUTE_FILE="${ROUTES_DIR}/split_${SPLIT}.xml"

RUN_NAME="${RUN_NAME:-simlingo_b2d_commentator}"
TRACK="${TRACK:-MAP}"
TM_PORT="${TM_PORT:-8000}"
TIMEOUT="${TIMEOUT:-600.0}"
RESUME="${RESUME:-1}"
# CARLA leaks RAM across routes and the OOM-killer reaps it (see carla-memory-oom.md).
# Restart the server whenever its RSS exceeds this many MB after a route (default 20 GB).
CARLA_MEM_LIMIT_MB="${CARLA_MEM_LIMIT_MB:-20480}"

AGENT_FILE="${CLOSE_LOOP_ROOT}/server/close_loop_runner.py"      # generic proxy -> simlingo
EVALUATOR="${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator_local.py"

# All 10 splits share ONE output tree: route ids are unique across the whole test set
# (1711..28330, no duplicates), so per-route files never collide and nothing needs a
# split_NN folder. Splits can therefore run in parallel straight into this tree.
OUT_ROOT="${CLOSE_LOOP_ROOT}/outputs/${RUN_NAME}"
RES_DIR="${OUT_ROOT}/res"                                        # <id>_res.json -> result parser
LOG_DIR="${OUT_ROOT}/logs"

# Both containers write per-route artifacts under <OUTPUT_ROOT>/<RUN_NAME>/<route_id>/.
export CLOSE_LOOP_OUTPUT_ROOT="${OUT_ROOT}"
export CLOSE_LOOP_RUN_NAME="frames"

# --- Preflight ---------------------------------------------------------------
[[ -x "${CARLA_ROOT}/CarlaUE4.sh" ]] || { echo "[b2d_commentator] ERROR: CARLA not found at ${CARLA_ROOT}"; exit 1; }
[[ -f "${ROUTE_FILE}" ]]            || { echo "[b2d_commentator] ERROR: split not found: ${ROUTE_FILE}"; exit 1; }
[[ -f "${EVALUATOR}" ]]            || { echo "[b2d_commentator] ERROR: evaluator not found: ${EVALUATOR}"; exit 1; }
mkdir -p "${RES_DIR}" "${LOG_DIR}"

# Route ids in this split, in document order. --routes-subset selects by id.
mapfile -t route_ids < <(grep -o 'route id="[0-9]*"' "${ROUTE_FILE}" | grep -o '[0-9]*')
n=${#route_ids[@]}
(( n > 0 )) || { echo "[b2d_commentator] ERROR: no routes found in ${ROUTE_FILE}"; exit 1; }

# Scenario-based folder name for a route id, e.g. ParkedObstacle__r4721. Used by the drive
# loop (via CLOSE_LOOP_EPISODE_TAG) and again by the labelling pass, so both agree even for
# routes the resume check skipped.
route_tag() {
  local rid="$1" scenario
  scenario="$(ROUTE_FILE="${ROUTE_FILE}" RID="${rid}" python3 -c '
import os, re
xml = open(os.environ["ROUTE_FILE"]).read()
m = re.search(r"<route\s+id=\"%s\"[^>]*>(.*?)</route>" % re.escape(os.environ["RID"]), xml, re.S)
s = m and re.search(r"<scenario\s+name=\"[^\"]*\"\s+type=\"([^\"]+)\"", m.group(1))
print(s.group(1) if s else "Route")')"
  printf '%s__r%s' "${scenario}" "${rid}"
}

start_carla

echo "[b2d_commentator] === ${RUN_NAME} : split ${SPLIT} ==="
echo "[b2d_commentator] simulator : ${CARLA_ROOT} (port ${CARLA_RPC_PORT})"
echo "[b2d_commentator] inference : ${INFERENCE_HOST}:${INFERENCE_PORT}"
echo "[b2d_commentator] agent     : ${AGENT_FILE} (track=${TRACK}, expert=on)"
echo "[b2d_commentator] routes    : ${n} route(s) from ${ROUTE_FILE}"
echo "[b2d_commentator] output    : ${OUT_ROOT}"

# --- Evaluate one route per evaluator process --------------------------------
i=0
for route_id in "${route_ids[@]}"; do
  i=$((i + 1))
  result_file="${RES_DIR}/${route_id}_res.json"
  debug_file="${LOG_DIR}/${route_id}_live.txt"
  console_log="${LOG_DIR}/${route_id}.txt"

  # Resume: skip a route that already produced a score. Crashed routes (no score_composed) re-run.
  if [[ "${RESUME}" == "1" && -s "${result_file}" ]] && grep -q '"score_composed"' "${result_file}" 2>/dev/null; then
    echo "[b2d_commentator] (${i}/${n}) SKIP route ${route_id} (already scored)"
    continue
  fi

  echo "[b2d_commentator] (${i}/${n}) === route ${route_id} ==="
  echo "[b2d_commentator] log       : ${console_log}"

  # Name the route folder (and hence its replay video) after the scenario instead of the
  # leaderboard's split_NN_route0_TIMESTAMP. close_loop_runner honours CLOSE_LOOP_EPISODE_TAG.
  export CLOSE_LOOP_EPISODE_TAG="$(route_tag "${route_id}")"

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
    || echo "[b2d_commentator] evaluator exited non-zero for route ${route_id}"

  # This driver keeps its checkpoint in res/, so the scorer is pointed at it explicitly.
  reward_pass "${OUT_ROOT}/frames/${CLOSE_LOOP_EPISODE_TAG}" "${result_file}"

  # A dead server (OOM-killed mid-route) leaves the port closed -> bring it back.
  if ! is_carla_running; then
    echo "[b2d_commentator] CARLA not responding after route ${route_id} -> restarting"
    restart_carla
  else
    mem_mb="$(carla_rss_mb)"
    echo "[b2d_commentator] CARLA RSS after route ${route_id}: ${mem_mb} MB (limit ${CARLA_MEM_LIMIT_MB} MB)"
    if [[ "${mem_mb}" -ge "${CARLA_MEM_LIMIT_MB}" ]]; then
      echo "[b2d_commentator] RSS over threshold -> restarting CARLA before next route"
      restart_carla
    fi
  fi
done

# --- Label the finished routes -----------------------------------------------
# Deliberately AFTER every route, not inside the loop. The inference client renders each
# replay asynchronously once the route closes; renaming a route folder while that is in
# flight invalidates every frame path the renderer captured, silently truncating the video
# and stranding it inside the folder. Nothing is renamed here until the replay has landed.
echo "[b2d_commentator] === labelling ${n} route(s) with DS/RC/IS + top infraction ==="
for route_id in "${route_ids[@]}"; do
  python3 "${THIS_DIR}/label_route_output.py" \
    --run-dir "${OUT_ROOT}/frames" \
    --tag "$(route_tag "${route_id}")" \
    --result "${RES_DIR}/${route_id}_res.json" || true
done

echo "[b2d_commentator] Done. Per-route results for split ${SPLIT} in ${RES_DIR}"
