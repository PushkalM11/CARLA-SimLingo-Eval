#!/usr/bin/env bash
# Read-only preflight for a local SimLingo closed-loop evaluation installation.
set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

failures=0
warnings=0

ok() { printf 'OK      %s\n' "$1"; }
warn() { printf 'WARNING %s\n' "$1"; warnings=$((warnings + 1)); }
fail() { printf 'MISSING %s\n' "$1"; failures=$((failures + 1)); }

for module in simlingo fail2drive bench2drive carla-garage; do
  if [[ -d "${module}/.git" || -f "${module}/.git" ]]; then
    ok "submodule: ${module}"
  else
    fail "submodule ${module}; run: git submodule update --init --recursive"
  fi
done

if [[ -x carla-sim/CarlaUE4.sh ]]; then
  ok "standard CARLA simulator: carla-sim/CarlaUE4.sh"
else
  fail "standard CARLA 0.9.15 at carla-sim/CarlaUE4.sh"
fi

if [[ -x fail2drive/f2d_carla/CarlaUE4.sh ]]; then
  ok "Fail2Drive simulator assets"
else
  fail "Fail2Drive simulator at fail2drive/f2d_carla/CarlaUE4.sh"
fi

checkpoint="simlingo/simlingo_checkpoint/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"
if [[ -f "${checkpoint}" ]]; then
  ok "SimLingo checkpoint: ${checkpoint}"
else
  fail "SimLingo checkpoint; see README.md 'Model checkpoint'"
fi

if [[ -f keys.env ]]; then
  ok "optional keys.env"
else
  warn "keys.env absent (fine for public dependencies; copy keys.env.example if needed)"
fi

if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
  ok "Docker Compose"
else
  fail "Docker with the Compose plugin"
fi

if (( failures > 0 )); then
  printf '\nPreflight failed: %d required item(s) missing, %d warning(s).\n' "${failures}" "${warnings}"
  exit 1
fi

printf '\nPreflight passed with %d warning(s).\n' "${warnings}"
