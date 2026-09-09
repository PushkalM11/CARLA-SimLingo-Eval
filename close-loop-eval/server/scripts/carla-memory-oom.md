# CARLA OOM during long benchmark runs

## Symptom
A route hangs, then the evaluator dies with:
`RuntimeError: time-out of 600000ms while waiting for the simulator ... localhost:16180`
`/tmp/carla_server.log` ends in a bare `Killed`. Every route after that also times out.

## Cause
The Linux OOM-killer (SIGKILL) reaped the `CarlaUE4-Linux-` process. Confirm with:
`sudo dmesg -T | grep -iE 'killed process|oom'`
→ `Out of memory: Killed process ... (CarlaUE4-Linux-) anon-rss:~77GB`, `constraint=CONSTRAINT_NONE` (host-wide OOM).

CARLA leaks/accumulates RAM across routes on the single long-lived server that
`start_carla` boots once. Heavy scenarios (Fail2Drive `CustomObstacles`, which
spawns many `static.prop.mesh` parked-vehicle meshes) push it over. The container
(`docker-compose/garage.yml`) has no `mem_limit` and the host has **0 swap**, so a
transient spike has no cushion. Once the server dies, the shared port is closed and
all remaining routes eat the full 600 s timeout — one bad route stalls the whole run.

## Mitigation (implemented)
`common.sh` provides `carla_rss_mb`, `kill_carla`, `restart_carla`.
`run_simlingo_fail2drive.sh` polls CARLA RSS after **every** route and restarts the
server when it exceeds `CARLA_MEM_LIMIT_MB` (default 20480 MB ≈ 20 GB, the normal
ceiling), and also restarts if the server is unresponsive. `RESUME=1` re-runs any
route that crashed without a score.

Normal footprint stays under ~20 GB; a reading well above that means a leak/spike.
Post-route polling stops the *cascade*; it does not save a single route that itself
spikes past RAM mid-route — for that, add swap or reduce that route's mesh load.
