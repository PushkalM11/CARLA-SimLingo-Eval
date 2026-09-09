# PDM-Lite shadow commentator

This directory implements an optional privileged PDM-Lite expert that runs alongside SimLingo. It observes the same world state on every tick and writes expert labels, but **never applies a control**; SimLingo remains the driving agent.

## Enable it

Set CLOSE_LOOP_EXPERT=1 before the evaluator starts. The ready-made launchers are:

- server/scripts/simlingo_b2d_commentator.sh <portion>
- server/scripts/simlingo_f2d_commentator.sh <portion>
- the b2d-parallel-*.yml and f2d-parallel-*.yml pair compose files

The normal SimLingo runners leave the expert disabled, with no commentator overhead.

## Output

When enabled, a route directory additionally contains:

- measurements/<frame>.json.gz — data-agent measurements plus expert trajectories.
- boxes/<frame>.json.gz — privileged actor boxes.
- expert/<frame>.json — expert control, trajectories, commentary, and frame-aligned metadata.

The replay renderer overlays these labels when the expert directory exists.

## Scope

The implementation is primarily validated with the standard CARLA / Bench2Drive evaluator. It is retained for SimLingo label and input experiments on both stacks, but Fail2Drive commentator results should be inspected before they are used as a benchmark baseline.

The code is self-contained under expert/ because the generic garage agent must not import model code. Its speed-limit arrays and commentary template are required runtime assets, not generated outputs.
