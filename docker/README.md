# WorldLeague evaluator in Docker

The image runs headless Isaac Sim, OmniGibson, WorldLeague, and WorldHarness. WorldLeague task definitions, licensed BEHAVIOR assets, prepared robot assets, and episode outputs are mounted at runtime. VLM evaluation uses the configured provider API. Continuous evaluation connects to an external WebSocket policy server.

## Build

Build on x86-64 Linux with Docker Engine and Buildx. Allow about 80 GB of free Docker storage for image layers, dependencies, and build cache. The build pulls the pinned NVIDIA Isaac Sim 4.5.0 image from NGC and fetches the OmniGibson v3.7.1 source commit. The numerical dependencies are pinned in `docker/constraints.txt`.

Run these commands from the WorldLeague checkout. If you already have a WorldHarness checkout at `../WorldHarness`, start with the build command.

```bash
git clone https://github.com/xyangzhou/WorldHarness.git ../WorldHarness
docker build --build-context worldharness=../WorldHarness \
  -t worldleague:0.4.2-isaac4.5 .
```

## Runtime inputs

Set `BENCHMARK_DIR` to the absolute path of the downloaded WorldLeague benchmark. For GPU evaluation, set `BEHAVIOR_DIR` to the licensed BEHAVIOR-1K assets for OmniGibson 3.7.1 and `OUTPUT_DIR` to an existing directory where Docker can write results. Record the benchmark revision used for any reported run. [WorldLeague benchmark](https://huggingface.co/datasets/xyangzhou/WorldLeague) · [BEHAVIOR-1K assets](https://behavior.stanford.edu/)

GPU evaluation requires an NVIDIA RTX GPU, the NVIDIA Container Toolkit, and acceptance of the Isaac Sim license. Set `GPU` to the physical GPU index before running an evaluation. [Isaac Sim container license](https://catalog.ngc.nvidia.com/orgs/nvidia/-/containers/isaac-sim/4.5.0)

## List tasks

Mount the benchmark directory and run the task catalogue on CPU.

```bash
docker run --rm \
  --mount "type=bind,src=$BENCHMARK_DIR,dst=/data/benchmark,readonly" \
  worldleague:0.4.2-isaac4.5 tasks
```

## VLM evaluation

Export `OPENAI_API_KEY` for the Luna preset.

```bash
GPU_UUID=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
docker run --rm --init --gpus "device=$GPU_UUID" \
  -e ACCEPT_EULA=Y -e OPENAI_API_KEY --shm-size 2g --tmpfs /tmp:rw,exec,size=22g \
  --mount "type=bind,src=$BENCHMARK_DIR,dst=/data/benchmark,readonly" \
  --mount "type=bind,src=$BEHAVIOR_DIR,dst=/data/behavior,readonly" \
  --mount "type=bind,src=$OUTPUT_DIR,dst=/outputs" \
  worldleague:0.4.2-isaac4.5 eval T04 \
  --config luna-medium --seed 0 --gpu 0 --output /outputs/luna-T04
```

WorldLeague uses ordinal `0` inside a single-device container. Use a fresh episode directory for each run. The temporary mount is private to the container and is released when it exits.

On a cold start, Kit can download extensions and compile RTX shaders before loading the task. Each VLM episode writes renderer and scene initialization messages to `simulator.log`.

## Continuous evaluation

Start the policy server in its own environment and use its WorldLeague WebSocket endpoint. This example uses Linux host networking for a policy server on the Docker host.

```bash
GPU_UUID=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
docker run --rm --init --network host --gpus "device=$GPU_UUID" \
  -e ACCEPT_EULA=Y --shm-size 2g --tmpfs /tmp:rw,exec,size=22g \
  --mount "type=bind,src=$BENCHMARK_DIR,dst=/data/benchmark,readonly" \
  --mount "type=bind,src=$BEHAVIOR_DIR,dst=/data/behavior,readonly" \
  --mount "type=bind,src=$OUTPUT_DIR,dst=/outputs" \
  worldleague:0.4.2-isaac4.5 continuous pi0.5 T04 \
  --url ws://127.0.0.1:8000 --seed 0 --gpu 0 --output /outputs/pi05-T04
```

For PandaOmron, mount the target directory at `/data/robots` and the matching robosuite assets at `/data/robosuite-assets`. With the same GPU, license, scratch, and BEHAVIOR mounts, run these image commands in separate invocations.

```bash
python -m worldleague.prepare_robot native --gpu 0 \
  --robot-assets /data/robots --robosuite-assets /data/robosuite-assets
python -m worldleague.prepare_robot compound --gpu 0 --robot-assets /data/robots
```

Mount the prepared robot directory at `/data/robots` for PandaOmron evaluation. Run `worldleague profile` on the output directory with the benchmark mounted so the scorer can resolve task metadata.
