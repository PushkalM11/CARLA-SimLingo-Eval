# SimLingo closed-loop evaluation internals

## Data path

1. The garage starts CARLA and the leaderboard evaluator.
2. server/close_loop_runner.py connects to the inference socket, receives the sensor rig, and sends the current camera frames, ego state, privileged navigation, vehicle parameters, and model-owned options.
3. clients/harness.py dispatches the request to SimlingoEngine.
4. clients/simlingo/inference.py constructs the SimLingo DrivingInput, runs the resident model, turns the predicted trajectories into one control, and saves inference artifacts.
5. The garage applies that control, writes leaderboard artifacts, then runs reward scoring after the route ends.

The protocol in clients/wire_protocol.py, harness, and close_loop_runner.py is shared infrastructure.

## Runtime layout

- clients/simlingo/agent_config.py: checkpoint discovery, camera rig, navigation mode, CoT toggle, and save settings.
- clients/simlingo/inference.py: model loading, prompt assembly, DrivingInput construction, inference lifecycle, and per-tick logging.
- clients/simlingo/garage_adapter.py: coordinate conversion, command/target-point navigation, and control conversion.
- clients/simlingo/make_replay.py: route replay rendering.
- clients/simlingo/trajectory-gen/: derived inference engines and tiled replay renderers for existing input/trajectory perturbations.
- server/close_loop_runner.py: benchmark-facing generic agent.
- server/scripts/: single-route, benchmark, commentator, and experiment launchers.
- server/expert/: optional PDM-Lite shadow labels; disabled unless CLOSE_LOOP_EXPERT=1.
- docker-compose/: single-GPU and parallel pair launches.

## Outputs

Both containers mount this directory at /workspace/close-loop-eval and therefore write to the same route directory.

- The garage writes dense route geometry, route BEV, leaderboard checkpoints, and scoring results.
- The SimLingo client writes frames, inferences.jsonl, control.jsonl, and replay output.
- The shadow expert, when enabled, writes measurements, boxes, and expert records.

Each benchmark runner invokes the reward pass only after the evaluator checkpoint exists, so metrics retain CARLA ground-truth infractions.
