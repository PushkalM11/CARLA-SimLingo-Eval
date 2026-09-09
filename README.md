# CARLA Closed-Loop evaluation

This repository is the evaluation stack for VLA models on **Bench2Drive** and **Fail2Drive**, currently setup for SimLingo model.

The stack runs two host-networked containers:

```text
CARLA + benchmark evaluator (garage)  <---->  persistent SimLingo inference server
       close_loop_runner.py                         clients/simlingo/
```

The garage owns the CARLA world, benchmark evaluator, route execution, and scoring. The SimLingo container owns preprocessing, prompt/input construction, inference, controls, and replay artifacts.

## Included scope

- close-loop-eval/ — closed-loop agent, SimLingo client, routes, experiment variants, benchmark runners, commentator, scoring, and replay tools.
- simlingo/ — SimLingo source submodule.
- fail2drive/ — Fail2Drive evaluator/source submodule; its simulator asset is downloaded separately into fail2drive/f2d_carla/.
- bench2drive/ — Bench2Drive source submodule.
- carla-garage/ — required CARLA 0.9.15 leaderboard/scenario-runner fork for the standard Bench2Drive stack.
- Dockerfile.carla, Dockerfile.simlingo, and garage-env.yml — the two runtime images.

CARLA binaries, Fail2Drive simulator assets, SimLingo checkpoints, Docker cache, outputs, and credentials are deliberately untracked.

## Prerequisites

Use a Linux host with an NVIDIA GPU, current NVIDIA driver, Docker Engine with the Compose plugin, and NVIDIA Container Toolkit. Install Git LFS before retrieving the SimLingo checkpoint.

## Clone and initialize submodules

```bash
git clone --recurse-submodules https://github.com/PushkalM11/CARLA-SimLingo-Eval.git
cd CARLA-SimLingo-Eval
git submodule update --init --recursive
git submodule status
```

## Install simulator and model assets

### CARLA Installation

Download **CARLA 0.9.15 for Linux** and its AdditionalMaps archive from the [CARLA 0.9.15 release](https://github.com/carla-simulator/carla/releases/tag/0.9.15). From this repository root:

```bash
mkdir -p carla-sim
tar -xvf /path/to/CARLA_0.9.15.tar.gz -C carla-sim
tar -xvf /path/to/AdditionalMaps_0.9.15.tar.gz -C carla-sim/Import
cd carla-sim && ./ImportAssets.sh
chmod +x carla-sim/CarlaUE4.sh carla-sim/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping
```

Then go to ./carla-sim/CarlaUE4.sh file and comment ou the following line:

```bash
chmod +x "$UE4_PROJECT_ROOT/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"
```

The garage compose file mounts carla-sim/ as /carla.

### Fail2Drive simulator assets

Do this if you want to run the Fail2Drive stack only, since it uses its own leaderboard/scenario-runner instead of the standard CARLA stack. Initialize fail2drive/ first, then extract the simulator where its runner expects it:

```bash
mkdir -p fail2drive/f2d_carla
curl -L https://huggingface.co/datasets/SimonGer/fail2drive/resolve/main/fail2drive_simulator.tar.gz \
  | tar -xz -C fail2drive/f2d_carla
chmod +x fail2drive/f2d_carla/CarlaUE4.sh
```

If the archive adds an enclosing directory, move its contents so the final path is exactly fail2drive/f2d_carla/CarlaUE4.sh.

### SimLingo checkpoint

The checkpoint is not in the SimLingo submodule. Clone the LFS repository at the path expected by the compose files:

```bash
git lfs install
git clone https://huggingface.co/RenzKa/simlingo simlingo/simlingo_checkpoint
git -C simlingo/simlingo_checkpoint lfs pull
```

The default weights file is simlingo/simlingo_checkpoint/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt. Set SIMLINGO_CKPT_PATH in the compose environment for another checkpoint.

## Build and smoke-test

The compose files default to GPU 0; update device_ids if another GPU is intended. The SimLingo build creates the pinned Conda environment and FlashAttention, so the first build can take a while.

In terminal A, build and start inference:

```bash
docker compose -f close-loop-eval/docker-compose/simlingo.yml build
docker compose -f close-loop-eval/docker-compose/simlingo.yml up
```

Wait for “model loaded, listening on 127.0.0.1:9911”. In terminal B:

```bash
docker compose -f close-loop-eval/docker-compose/garage.yml build
docker compose -f close-loop-eval/docker-compose/garage.yml up -d
docker compose -f close-loop-eval/docker-compose/garage.yml exec garage \
  bash /workspace/close-loop-eval/server/scripts/run_simlingo.sh
```

Tear down the pair with the same two compose files and down. Outputs are under close-loop-eval/outputs/<run>/. A route records its model input/prediction in inferences.jsonl, applied controls in control.jsonl, frames, replay, and leaderboard artifacts.

## Run Bench2Drive and Fail2Drive

With simlingo.yml and garage.yml already running, execute inside the garage container:

```bash
# Bench2Drive: one official split, 1 through 10.
bash /workspace/close-loop-eval/server/scripts/run_simlingo_b2d.sh 1

# Fail2Drive: all route XML files, or one file / bare route name.
bash /workspace/close-loop-eval/server/scripts/run_simlingo_fail2drive.sh
bash /workspace/close-loop-eval/server/scripts/run_simlingo_fail2drive.sh <route.xml>
```

Their artifacts go to outputs/simlingo_b2d/ and outputs/simlingo_f2d/. The runners resume completed per-route results by default. tools/f2d_result_parser.py summarizes the Fail2Drive res/ directory.

## Optional shadow commentator

server/expert/ is a PDM-Lite shadow commentator that writes per-tick privileged labels beside a SimLingo-driven route; it never controls the vehicle. It is enabled only with CLOSE_LOOP_EXPERT=1. The b2d/f2d commentator runners and parallel compose files expose it. The expert is primarily validated on the standard Bench2Drive stack; treat Fail2Drive commentator mode as an experiment and inspect its outputs before using it as a benchmark baseline.

