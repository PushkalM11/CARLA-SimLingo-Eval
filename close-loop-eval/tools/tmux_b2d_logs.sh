#!/usr/bin/env bash
# Each node is a separate Docker daemon, so discovery only ever sees local containers.
#
#   tmux_b2d_logs.sh                 # auto-discover, session "b2d"
#   tmux_b2d_logs.sh b2d             # same, custom session name
#   tmux_b2d_logs.sh b2d 0 1 2 3 4   # explicit indices (usable BEFORE `up`, waits)
#   tmux_b2d_logs.sh b2d 6 7 8 9 70
#   tmux attach -t b2d               # re-attach later
#   tmux kill-session -t b2d         # close dashboard (containers keep running)
set -euo pipefail

SESSION="${1:-b2d}"
shift || true
INDICES=("$@")   # optional explicit pair indices; empty => auto-discover

# No indices given -> discover garage-<idx> containers on this host (include
# created-but-not-yet-started via -a). Sorted numerically: 0..4 or 6,7,8,9,70.
if [ "${#INDICES[@]}" -eq 0 ]; then
  mapfile -t INDICES < <(docker ps -a --format '{{.Names}}' \
    | sed -n 's/^garage-\(.*\)$/\1/p' | sort -n)
fi
if [ "${#INDICES[@]}" -eq 0 ]; then
  echo "No garage-* containers found on this host, and no indices were given."
  echo "Start a wave first, or pass indices explicitly, e.g.:"
  echo "    $(basename "$0") ${SESSION} 0 1 2 3 4"
  exit 1
fi

# Command a pane runs: wait for the container, follow its logs, stay open on exit.
follow() {
  local c="$1"
  echo "clear; C='${c}'; echo \"[tmux] target: \$C\"; \
while ! docker inspect \"\$C\" >/dev/null 2>&1; do echo \"[waiting for \$C to start ...]\"; sleep 2; done; \
docker logs -f --tail 200 \"\$C\"; \
echo; echo \"[\$C stopped — press enter to close this pane]\"; read"
}

tmux has-session -t "$SESSION" 2>/dev/null && tmux kill-session -t "$SESSION"

first=1
for idx in "${INDICES[@]}"; do
  win="p${idx}"                              # tab name, e.g. p0 / p6 / p70
  if [ "$first" -eq 1 ]; then
    tmux new-session -d -s "$SESSION" -n "$win"; first=0
  else
    tmux new-window -t "$SESSION" -n "$win"
  fi
  # Left pane = garage-idx ; split into a right pane = simlingo-idx.
  tmux send-keys    -t "${SESSION}:${win}.0" "$(follow "garage-${idx}")"   C-m
  tmux split-window -h -t "${SESSION}:${win}"
  tmux send-keys    -t "${SESSION}:${win}.1" "$(follow "simlingo-${idx}")" C-m
  tmux select-pane  -t "${SESSION}:${win}.0"
done

# Extra tab: GPU monitor.
tmux new-window -t "$SESSION" -n "nvtop"
tmux send-keys -t "${SESSION}:nvtop" 'exec nvtop' C-m

tmux select-window -t "${SESSION}:p${INDICES[0]}"

echo "tmux session '${SESSION}' ready: ${#INDICES[@]} tabs -> pairs ${INDICES[*]} (each = garage | simlingo)."
if [ -t 1 ]; then
  tmux attach -t "$SESSION"
else
  echo "attach with:  tmux attach -t ${SESSION}"
fi
