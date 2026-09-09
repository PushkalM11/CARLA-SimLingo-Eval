#!/usr/bin/env bash
# SimLingo close-loop runner (garage side). Run INSIDE the garage container, after the
# simlingo inference container is up and listening ("model loaded, listening on ...").
#
#   server/scripts/run_simlingo.sh                        # default single test route
#   server/scripts/run_simlingo.sh <route.xml> [run_name] # a specific route file
#
# Env:
#   RUN_NAME            base run name (default: test_simlingo_<date>)
#   LEADERBOARD_RESUME  set to 1 to resume from an existing checkpoint
#
# The replay MP4 is rendered on the CLIENT side (engine end_episode). A manual fallback
# lives after the leaderboard call below (useful for crash recovery).

set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/common.sh"

setup_env
start_carla

LEADERBOARD_RESUME=${LEADERBOARD_RESUME:-0}
OUTPUT_ROOT="${CLOSE_LOOP_ROOT}/outputs"

run_route() {
  local route_file=$1
  local run_name=$2
  local save_path="${OUTPUT_ROOT}/${run_name}"
  local resume_flag=()
  if [[ "${LEADERBOARD_RESUME}" == "1" ]]; then
    resume_flag=(--resume 1)
  fi

  mkdir -p "${save_path}"
  echo "[run_simlingo] === ${run_name} ==="
  echo "[run_simlingo] Route:     ${route_file}"
  echo "[run_simlingo] Inference: ${INFERENCE_HOST}:${INFERENCE_PORT}"
  echo "[run_simlingo] Output:    ${save_path}"

  # Both containers write under <OUTPUT_ROOT>/<run_name>/<route_id>/; the agent sends this
  # path to the client over the wire so the client saves alongside route artifacts.
  export CLOSE_LOOP_OUTPUT_ROOT="${OUTPUT_ROOT}"
  export CLOSE_LOOP_RUN_NAME="${run_name}"

  python3 "${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator_local.py" \
    --host=localhost \
    --port="${CARLA_RPC_PORT}" \
    --routes="${route_file}" \
    --agent="${CLOSE_LOOP_ROOT}/server/close_loop_runner.py" \
    --agent-config="" \
    --track=MAP \
    --debug=0 \
    --timeout=300.0 \
    "${resume_flag[@]}" \
    --checkpoint="${save_path}/simulation_results.json" \
    --debug-checkpoint="${save_path}/live_results.txt" \
    || echo "[run_simlingo] evaluator exited non-zero for ${run_name}"

  # Unlike the sweep drivers, this one's checkpoint sits above the route dirs rather than
  # inside them, so each route is scored against the shared file.
  for route_dir in "${save_path}"/*/; do
    reward_pass "${route_dir}" "${save_path}/simulation_results.json"
  done

  # The replay is normally rendered CLIENT-side by the engine on CLOSE (route end).
  # Uncomment to render it manually from the garage instead — e.g. if a run crashed before
  # end_episode ran. make_replay needs only cv2 + numpy (present here) and reads the shared
  # outputs mount; --run-dir scans each <route_id> subfolder for saved frames.
  # python3 "${CLOSE_LOOP_ROOT}/clients/simlingo/make_replay.py" --run-dir "${save_path}" || echo "[run_simlingo] replay generation failed for ${run_name}"
}

BASE_RUN="${RUN_NAME:-test_simlingo_$(date +%Y%m%d)}"
ROUTE_FILE="${ROUTES_DIR}/single_route.xml"

run_route "${ROUTE_FILE}" "${BASE_RUN}"
echo "[run_simlingo] Done. Output under ${OUTPUT_ROOT}/${BASE_RUN}/"
