<h1 align="center">Remember what you did?<br>Learning Behavioral Memories for Partially Observable Object Manipulation</h1>

<p align="center">Kuancheng Wang, Seungho Yeom, Jinglin Cao, Yuheng Zhi, Nikhil Shinde, Michael Yip</p>

<p align="center">
  <a href="https://arxiv.org/abs/2606.21188"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2606.21188-b31b1b?logo=arxiv&logoColor=white"></a>
  &nbsp;
  <a href="https://robo-camp.github.io/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-2f6fe4?logo=googlechrome&logoColor=white"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/harrywang01/Memory-T-Bench"><img alt="Memory-T-Bench" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Memory--T--Bench-ffbf00"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/harrywang01/Memory-Manip-Bench"><img alt="Memory-Manip-Bench" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Memory--Manip--Bench-ffbf00"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/TianxingChen/RMBench"><img alt="RMBench dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-RMBench%20dataset-ffbf00"></a>
  &nbsp;
  <a href="https://huggingface.co/harrywang01/CAMP-RMBench-Checkpoints"><img alt="CAMP RMBench checkpoints" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-CAMP--RMBench%20checkpoints-ffbf00"></a>
</p>

<p align="center"><img src="media/teaser.png" width="100%"></p>

CAMP (Compressed Action Memory Policy) gives a visuomotor policy a **behavioral memory**: a recurrent
memory module is pretrained to reconstruct a compressed (DCT) version of the robot's own past actions,
so its hidden state has to summarise what the robot already did, and a Diffusion Policy is then
conditioned on that state. The memory lets the policy track task progress and learn from its own
failed attempts, which a memoryless policy cannot do when the current observation does not determine
the next action. This repository contains the method and the two benchmarks of the paper, **Memory-T-Bench** (2D, Push-T based) and **Memory-Manip-Bench** (3D,
robosuite / Franka Panda): simulators, demonstration collection, staged training and evaluation.
It also integrates the external dual-arm benchmark **[RMBench](https://github.com/RoboTwin-Platform/RMBench)**
(RoboTwin 2.0): training from the authors' official demonstrations, closed-loop evaluation under
RMBench's protocol, and [released checkpoints](https://huggingface.co/harrywang01/CAMP-RMBench-Checkpoints) for all nine tasks (see [RMBench](#-rmbench)).

## 🛠️ Installation

The verified environment is the Docker image (PyTorch 2.8 / CUDA 12.8, Python 3.11, gym 0.21,
MuJoCo 3.2.3, robosuite 1.5.1, EGL rendering). It needs an NVIDIA GPU with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/).

```bash
git clone --recurse-submodules https://github.com/KuanchengWang/CAMP.git
cd CAMP
./docker_run.sh build          # builds the image camp:latest (~30 GB, one-off)
./docker_run.sh test           # runs the test-suite inside the container
./docker_run.sh shell          # interactive shell; the repository is live-mounted at /workspace
```

`./docker_run.sh train ...` and `./docker_run.sh eval ...` wrap `python train.py` / `python eval.py`;
`./docker_run.sh run <cmd>` runs anything else. `GPU=0 ./docker_run.sh ...` selects GPUs.
`docker-compose.yaml` mounts the repository at `/workspace` and `~/.cache/huggingface` (dataset
downloads) and forwards `WANDB_API_KEY` and `HF_TOKEN` from your shell. All commands below are run
inside the container (or through `./docker_run.sh run`).

Installing by hand is not covered by the tests; if you need it, follow the `Dockerfile` step by
step: `requirements.txt`, then `gym==0.21.0` with the pinned pip/setuptools, then
`pip install -e third_party/pytorch3d_transforms third_party/diffusion_policy .`.

## ⚡ Quick start

One command runs the whole procedure for a task — Stage 1 memory pretraining, Stage 2
memory-conditioned Diffusion Policy, then 50 evaluation episodes — and puts everything under
`data/outputs/camp/<benchmark>/<task>/`:

```bash
./docker_run.sh camp memory_t_bench multi_goals --smoke        # ~3 min end-to-end check
./docker_run.sh camp memory_t_bench multi_goals                # Multi-Goals (data downloads automatically)
./docker_run.sh camp memory_manip_bench find_soda              # a 3D task (needs data/image_findsoda.hdf5)
```

Inside the container the same thing is `bash scripts/run_camp.sh <benchmark> <task> [...]`.

`--frozen` keeps the memory frozen in Stage 2 (Memory-T-Bench), `--skip-stage1` reuses an existing
Stage-1 run, and anything after `--` is passed to both training stages as Hydra overrides. The
sections below explain each step.

## 📥 Datasets

Both benchmarks' demonstration datasets are on the Hugging Face Hub. Memory-T-Bench is one
`data.zarr.zip` per task (320 episodes each, 96×96 images, agent position, action);
Memory-Manip-Bench is one robomimic-style hdf5 per task (100 teleoperated demonstrations, two
256×256 cameras, proprioception, delta and absolute actions).

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download harrywang01/Memory-T-Bench --repo-type dataset --local-dir data/Memory-T-Bench
huggingface-cli download harrywang01/Memory-Manip-Bench --repo-type dataset \
    --include image_uncoverblock.hdf5 --local-dir data/          # 11–48 GB per task, pick what you need
```

Every Memory-T config downloads its task on first use (cached under `~/.cache/huggingface`), so the
first command is optional; the Memory-Manip configs read `data/<file>.hdf5`.

**RMBench** uses the official demonstrations released by the RMBench authors,
[`TianxingChen/RMBench`](https://huggingface.co/datasets/TianxingChen/RMBench) (`demo_clean`, 50 per
task, RoboTwin 2.0 episodes). `scripts/rmbench/convert_rmbench.py` turns a task into the hdf5 layout
the RMBench configs read (`data/rmbench/converted/<task>.hdf5`: 240×320 head camera, 14-D joint
state, absolute joint targets); `scripts/rmbench/train_rmbench.sh` downloads and converts on demand:

```bash
huggingface-cli download TianxingChen/RMBench --repo-type dataset --include "data/swap_T/demo_clean/data/*" --local-dir data/rmbench/raw
python scripts/rmbench/convert_rmbench.py --src data/rmbench/raw/data --task swap_T --out data/rmbench/converted/swap_T.hdf5
```

## 🎯 Tasks

Every task hides one piece of information that the policy can only discover by interacting and
must then remember; forgetting it makes the episode fail. Full task tables, success criteria and
environment names are in [`memory_t_bench/README.md`](memory_t_bench/README.md) and
[`memory_manip_bench/README.md`](memory_manip_bench/README.md).

**Memory-T-Bench** (pymunk, 2D). The observation never shows which targets are done, where a block
started or which track is passable.

<table align="center">
<tr>
<td align="center" valign="top" width="25%"><img src="media/memory_t_bench/multi_goals.gif" width="200"><br><b>Multi-Goals</b><br>push the T onto each of three targets, none twice</td>
<td align="center" valign="top" width="25%"><img src="media/memory_t_bench/swap_direct.gif" width="200"><br><b>Swap-Direct</b><br>swap the two T blocks via the black dot</td>
<td align="center" valign="top" width="25%"><img src="media/memory_t_bench/swap_shuffle.gif" width="200"><br><b>Swap-Shuffle</b><br>swap the two T blocks through the empty buffer</td>
<td align="center" valign="top" width="25%"><img src="media/memory_t_bench/find_track.gif" width="200"><br><b>Find-Track</b><br>find the one passable track to the target</td>
</tr>
</table>

**Memory-Manip-Bench** (robosuite 1.5.1 / MuJoCo 3, Franka Panda). Probing the same option twice
fails the episode.

<table align="center">
<tr>
<td align="center" valign="top"><img src="media/memory_manip_bench/uncover_blocks.gif" width="200"><br><b>Uncover-Blocks</b><br>which covers were already lifted</td>
<td align="center" valign="top"><img src="media/memory_manip_bench/swap_block.gif" width="200"><br><b>Swap-Block</b><br>where each cube started</td>
<td align="center" valign="top"><img src="media/memory_manip_bench/probe_insert.gif" width="200"><br><b>Probe-Insert</b><br>which holes were already tried</td>
<td align="center" valign="top"><img src="media/memory_manip_bench/button_lightbulb.gif" width="200"><br><b>Button-Lightbulb</b><br>which button toggles which bulb</td>
</tr>
<tr>
<td align="center" valign="top"><img src="media/memory_manip_bench/stack_lego.gif" width="200"><br><b>Stack-Lego</b><br>which colour is the solid-bottom brick</td>
<td align="center" valign="top"><img src="media/memory_manip_bench/find_soda.gif" width="200"><br><b>Find-Soda</b><br>which drawers were already checked</td>
<td align="center" valign="top"><img src="media/memory_manip_bench/open_door.gif" width="200"><br><b>Open-Door</b><br>which doors were already tried</td>
</tr>
</table>

**RMBench** ([RoboTwin 2.0](https://github.com/RoboTwin-Platform/RMBench), Aloha-AgileX dual-arm, SAPIEN).
Nine memory-dependent tasks by the RMBench authors, trained from their official 50 demonstrations per
task. The clips are RMBench's scripted expert, seen through the head camera the policy is trained on;
click one for the full-resolution video.

<table align="center">
<tr>
<td align="center" valign="top" width="33%"><a href="https://huggingface.co/harrywang01/CAMP-RMBench-Checkpoints/blob/main/previews/rearrange_blocks.mp4"><img src="media/rmbench/rearrange_blocks.gif" width="240"></a><br><b>Rearrange-Blocks</b><br>whether the button was already pressed</td>
<td align="center" valign="top" width="33%"><a href="https://huggingface.co/harrywang01/CAMP-RMBench-Checkpoints/blob/main/previews/put_back_block.mp4"><img src="media/rmbench/put_back_block.gif" width="240"></a><br><b>Put-Back-Block</b><br>which mat the block came from</td>
<td align="center" valign="top" width="33%"><a href="https://huggingface.co/harrywang01/CAMP-RMBench-Checkpoints/blob/main/previews/swap_blocks.mp4"><img src="media/rmbench/swap_blocks.gif" width="240"></a><br><b>Swap-Blocks</b><br>where each block started</td>
</tr>
<tr>
<td align="center" valign="top" width="33%"><a href="https://huggingface.co/harrywang01/CAMP-RMBench-Checkpoints/blob/main/previews/swap_T.mp4"><img src="media/rmbench/swap_T.gif" width="240"></a><br><b>Swap-T</b><br>both T-blocks' starting poses</td>
<td align="center" valign="top" width="33%"><a href="https://huggingface.co/harrywang01/CAMP-RMBench-Checkpoints/blob/main/previews/cover_blocks.mp4"><img src="media/rmbench/cover_blocks.gif" width="240"></a><br><b>Cover-Blocks</b><br>which block is under which cover</td>
<td align="center" valign="top" width="33%"><a href="https://huggingface.co/harrywang01/CAMP-RMBench-Checkpoints/blob/main/previews/observe_and_pickup.mp4"><img src="media/rmbench/observe_and_pickup.gif" width="240"></a><br><b>Observe-and-Pickup</b><br>the object shown before the wall drops</td>
</tr>
<tr>
<td align="center" valign="top" width="33%"><a href="https://huggingface.co/harrywang01/CAMP-RMBench-Checkpoints/blob/main/previews/press_button.mp4"><img src="media/rmbench/press_button.gif" width="240"></a><br><b>Press-Button</b><br>how many presses each button got</td>
<td align="center" valign="top" width="33%"><a href="https://huggingface.co/harrywang01/CAMP-RMBench-Checkpoints/blob/main/previews/battery_try.mp4"><img src="media/rmbench/battery_try.gif" width="240"></a><br><b>Battery-Try</b><br>which orientations were already tried</td>
<td align="center" valign="top" width="33%"><a href="https://huggingface.co/harrywang01/CAMP-RMBench-Checkpoints/blob/main/previews/blocks_ranking_try.mp4"><img src="media/rmbench/blocks_ranking_try.gif" width="240"></a><br><b>Blocks-Ranking-Try</b><br>which orders were already rejected</td>
</tr>
</table>

| benchmark | config names (`task=` / `memory_task=`) |
|---|---|
| Memory-T-Bench | `memory_t_bench/{multi_goals,swap_direct,swap_shuffle,find_track}` |
| Memory-Manip-Bench | `memory_manip_bench/{uncover_blocks,swap_block,probe_insert,button_lightbulb,stack_lego,find_soda,open_door}` |
| RMBench | `rmbench/{rearrange_blocks,put_back_block,swap_blocks,swap_T,cover_blocks,observe_and_pickup,press_button,battery_try,blocks_ranking_try}` |

## 📦 Collecting demonstrations

**Memory-T-Bench** demonstrations are collected with the mouse, one script per task; this is how the
released datasets were produced (320 episodes each):

```bash
python scripts/memory_t_bench/collect_multi_goals.py  -o data/memory_t_bench/multi_goals.zarr
python scripts/memory_t_bench/collect_swap_direct.py  -o data/memory_t_bench/swap_direct.zarr
python scripts/memory_t_bench/collect_swap_shuffle.py -o data/memory_t_bench/swap_shuffle.zarr
python scripts/memory_t_bench/collect_find_track.py   -o data/memory_t_bench/find_track.zarr
```

Each script opens a pygame window (needs a display; hover the mouse near the agent to start, `R`
retries, `Q` quits, `Space` pauses, see `--help`). Episodes are appended to the zarr as they are
completed. The recorded zarrs also hold privileged arrays (keypoints, goal indicators, hidden task
variables); `scripts/memory_t_bench/package_memory_t_bench.py` strips them into the release layout,
`downsample_zarr.py` resizes images and `scripts/inspect_zarr.py` prints any zarr. Any episode can be
replayed and rendered at high resolution with `scripts/memory_t_bench/render_demo_gif.py` (the gifs
above). Point a config at
your own data with `task.dataset.zarr_path=<zarr or .zarr.zip>` (Stage 2) or
`memory_task.zarr_path=...` (Stage 1).

**Memory-Manip-Bench** demonstrations are teleoperated (Sony DualSense Edge, keyboard, or a Phantom
Omni through ROS 2) with the scripts in `scripts/memory_manip_bench/teleop/`, then rendered from the
recorded MuJoCo states and converted to absolute end-effector actions:

```bash
python scripts/memory_manip_bench/teleop/dualsense_tele.py --environment UncoverBlockVisionHard   # -> custom_dataset/<env>/demo.hdf5
python scripts/memory_manip_bench/tools/run_robomimic_no_lang.py \
    <robomimic>/robomimic/scripts/dataset_states_to_obs.py --dataset custom_dataset/UncoverBlockVisionHard/demo.hdf5 \
    --output_name image_uncoverblock.hdf5 --camera_names agentview robot0_eye_in_hand --camera_height 256 --camera_width 256 --done_mode 2
python third_party/diffusion_policy/diffusion_policy/scripts/robomimic_dataset_conversion.py -i image_uncoverblock.hdf5 -o data/image_uncoverblock.hdf5
```

Details, the other devices and the hdf5 inspection tools are in
[`memory_manip_bench/README.md`](memory_manip_bench/README.md). A demonstration can be replayed at
any resolution with `scripts/memory_manip_bench/tools/render_demo_gif.py` (that is how the gifs
above were made).

## 🚀 Training

Training is **staged** and both stages run through the Hydra entry point `train.py`. Runs are written
to `data/outputs/<date>/<time>_<name>_<task>/` and logged to Weights & Biases (`logging.mode=offline`
or `disabled` to skip). Rollouts during training run in parallel simulator instances;
`rollout_mode=local` keeps the videos on disk instead of uploading them and `rollout_n_envs=<k>`
bounds the number of parallel environments.

**Stage 1 — pretrain the memory.** The memory reads per-step image features and actions of a
demonstration and reconstructs a DCT-compressed version of its own past action trajectory.

```bash
python train.py --config-name=pretrain_memory_image    memory_task=memory_t_bench/multi_goals          # Memory-T-Bench
python train.py --config-name=pretrain_memory_image_3d memory_task=memory_manip_bench/uncover_blocks   # Memory-Manip-Bench
```

The run directory receives `best_model.pt` (lowest validation loss), `latest.pt`,
`checkpoint_epoch_*.pt`, `normalizer.pt` and `config.yaml`. Per-task memory settings (hidden size,
`past_chunk_H` = the longest demonstration the memory must cover, observation subset) live in
`camp/config/memory_task/`; everything else in `camp/config/pretrain_memory_*.yaml`
(`memory_pretrain.*` overrides on the command line). To see what the memory learned, overlay its
past-trajectory reconstructions on the camera image:

```bash
python -m camp.scripts.eval_memory_image    --checkpoint <run>/best_model.pt --output_dir <run>/eval_viz
python -m camp.scripts.eval_memory_image_3d --checkpoint <run>/best_model.pt --output_dir <run>/eval_viz --camera agentview
```

**Stage 2 — memory-conditioned Diffusion Policy.** Pass the Stage-1 checkpoint as
`lstm_checkpoint_path` (its `normalizer.pt` is picked up from the same directory). The memory core is
either kept **frozen** or **finetuned** together with the policy (warm-up, then joint training with a
lower learning rate); `lstm_hidden_size` is taken from `task.memory.hidden_size` and must match the
checkpoint.

```bash
CKPT=data/outputs/<stage1_run>/best_model.pt
python train.py --config-name=train_camp_image_frozen      task=memory_t_bench/multi_goals_image_camp_frozen        lstm_checkpoint_path=$CKPT
python train.py --config-name=train_camp_image_finetune    task=memory_t_bench/multi_goals_image_camp_finetune      lstm_checkpoint_path=$CKPT
python train.py --config-name=train_camp_image_3d_finetune task=memory_manip_bench/uncover_blocks_image_camp_finetune lstm_checkpoint_path=$CKPT
```

Finetuning follows a warm-up-then-joint schedule: the memory stays frozen for `freeze_lstm_epochs`
while the policy adapts to it, then both train together with the memory at `lstm_lr_scale` × the
policy learning rate. Other knobs in the workspace yaml (all overridable on the command line):
`use_vq` / `vq_num_embeddings`, `use_hidden_projection` / `projection_output_dim`, `use_dct_loss`.
Checkpoints land in `<run>/checkpoints/` (`latest.ckpt` plus the top-k by test score, named
`epoch=<E>-test_mean_score=<S>.ckpt`).

**Baselines.** Vanilla Diffusion Policy on the same tasks:

```bash
python train.py --config-name=train_dp_image    task=memory_t_bench/multi_goals_image
python train.py --config-name=train_dp_image_3d task=memory_manip_bench/uncover_blocks_image
```

**Smoke run.** `training.debug=true` runs two epochs of three steps with a one-episode rollout:

```bash
python train.py --config-name=train_camp_image_frozen task=memory_t_bench/multi_goals_image_camp_frozen \
    lstm_checkpoint_path=$CKPT training.debug=true logging.mode=disabled rollout_mode=local \
    task.env_runner.n_train=1 task.env_runner.n_test=1
```

## 🎥 Rollout

```bash
python eval.py --checkpoint data/outputs/<run>/checkpoints/latest.ckpt --output_dir data/eval/<run> --rollout_mode local \
    --override task.env_runner.n_test=50 --override task.env_runner.test_start_seed=100000
```

`eval.py` rebuilds the workspace from the config embedded in the checkpoint, takes the EMA weights and
runs the task's environment runner exactly as during training, writing `eval_summary.json` (success
rates), `eval_log.json` (per-episode results) and the videos. `--override key=value` edits any config
entry before instantiation; `--no-ema` uses the online weights.

* Environments are seeded (`test_start_seed`, 50 episodes by default) and the diffusion sampler is
  seeded by `training.seed`, so a rollout is reproducible. The success rate of a single 50-episode
  rollout has a standard deviation of several points; for a paper number, average over a few
  `--override training.seed=<n>` values.
* Memory-Manip-Bench episodes end with a sparse 0/1 reward and terminate on a memory failure;
  the Memory-T-Bench overlap criterion is an env argument
  (`task.env_runner.success_threshold` for Multi-Goals).
* **Checkpoints from the pre-release code base.** CAMP was developed under the package name
  `memory_diffusion_policy` (and, before that, inside a fork of `diffusion_policy`); checkpoints saved
  by that code embed the old module and class names. `eval.py` remaps them (`camp/common/legacy.py`)
  and importing `camp` installs import aliases so their pickled objects load. A finetuned checkpoint
  also names the Stage-1 file it was trained from; when that file is missing, `eval.py` rebuilds it
  from the memory weights the checkpoint carries (2D image policies) and writes it next to the
  rollout outputs as `stage1_from_stage2.pt`. Config keys prefixed `lstm_*` are kept for the same
  reason: the memory module is an LSTM.

## 🤖 RMBench

[RMBench](https://github.com/RoboTwin-Platform/RMBench) (Chen et al., 2026) is a memory-dependent
dual-arm manipulation benchmark built on RoboTwin 2.0. CAMP is trained on each task from the
**official RMBench demonstrations** ([`TianxingChen/RMBench`](https://huggingface.co/datasets/TianxingChen/RMBench),
`demo_clean`, 50 per task) and evaluated in closed loop with **RMBench's protocol**: the `demo_clean`
configuration, the first 100 test seeds from 100000 that the scripted expert solves, the task's step
limit, and the task's own success check. The released policies for all nine tasks are on Hugging Face:
[`harrywang01/CAMP-RMBench-Checkpoints`](https://huggingface.co/harrywang01/CAMP-RMBench-Checkpoints).

| Task | Memory needed for | Step limit | Success (100 episodes) |
|:--|:--|:-:|:-:|
| Rearrange-Blocks | task progress | 700 | **100%** |
| Blocks-Ranking-Try | learning from failure | 3500 | **100%** |
| Put-Back-Block | task progress | 500 | **100%** |
| Battery-Try | learning from failure | 1000 | **97%** |
| Swap-T | task progress | 600 | 24% |
| Swap-Blocks | task progress | 1000 | 19% |
| Cover-Blocks | task progress | 1500 | 17% |
| Observe-and-Pickup | a past observation | 250 | 9% |
| Press-Button | counting | 1500 | 5% |
| **Average** | | | **52.3%** |

**Evaluate the released checkpoints.** Evaluation needs RoboTwin's simulator stack, which lives in a
second image built on top of `camp:latest`, and a checkout of RMBench with its assets:

```bash
docker build -f docker/Dockerfile.rmbench -t camp-rmbench:latest .       # SAPIEN 3, mplib, CuRobo on top of camp:latest
git clone https://github.com/RoboTwin-Platform/RMBench ~/rmbench
(cd ~/rmbench && bash script/_download_assets.sh)

huggingface-cli download harrywang01/CAMP-RMBench-Checkpoints --local-dir ckpts/hf
T=swap_T                                                                  # any of the nine tasks
mkdir -p ckpts/stage2/$T/checkpoints ckpts/stage1/$T
cp ckpts/hf/$T/policy.ckpt ckpts/stage2/$T/checkpoints/policy.ckpt
cp ckpts/hf/$T/memory/*    ckpts/stage1/$T/

export RMBENCH=~/rmbench STAGE1=$PWD/ckpts/stage1 STAGE2=$PWD/ckpts/stage2 EVAL_OUT=$PWD/data/rmbench_eval
E=scripts/rmbench/eval
$E/docker_rmbench.sh python /workspace/$E/rmbench_eval.py seeds --task $T               # the 100 expert-solvable test seeds (cached)
$E/docker_rmbench.sh python /workspace/$E/rmbench_eval.py eval  --task $T --ckpt policy  # 100 episodes -> data/rmbench_eval/results/$T/policy/results.json
```

`rmbench_eval.py` reproduces RMBench's `script/eval_policy.py` (same seeds, success check and step
limits) but shards the episodes over worker processes and GPUs (`--workers`, `--gpus`) and resumes an
interrupted run. The policy is loaded through the adapter in `scripts/rmbench/eval/policy_CAMP`, which
implements RMBench's `get_model / eval / reset_model` policy interface.

**Train.** Inside the `camp` container, one command downloads and converts the official
demonstrations, pretrains the memory and trains the CAMP policy with the released settings:

```bash
bash scripts/rmbench/train_rmbench.sh swap_T                    # -> data/outputs/rmbench/swap_T/{stage1_memory,stage2}
bash scripts/rmbench/train_rmbench.sh swap_T --stage 2 -- training.seed=1
```

The recipe is the same for every task. The memory (hidden size 128) reads the head camera and the
14-D joint state and reconstructs its past actions, subsampled ×4. The Diffusion Policy predicts
8-step chunks of absolute joint targets from the 240×320 head camera, conditioned on the memory. The
memory stays frozen for 400 epochs, then memory and policy are finetuned jointly until epoch 600
(1000 for Put-Back-Block). Actions are range-normalised per joint, and training adds joint-state
noise and image noise and colour jitter. Evaluation checkpoints are written every 100 epochs; the
released one per task is the best of these under the 100-episode evaluation.

* **Observe-and-Pickup** is the only task whose memory reads every frame (subsampling 1): during
  evaluation the target object is visible in the first frame only, before a wall hides it.
* **Battery-Try.** RMBench's success check tests each battery's position in the plane and its
  orientation, not whether it is seated, so a battery held above the slot counts.
  `CAMP_STRICT_SUCCESS=1` adds a seated-and-released requirement (evaluation only; the table uses
  RMBench's check).
* **Previews.** `scripts/rmbench/eval/record_demo.py` re-renders an expert demonstration from the
  training camera at any resolution (the clips above), and `record_rollout.py` does the same for a
  policy rollout.

## 🔧 Troubleshooting

* **Rendering.** Memory-Manip-Bench renders headless through EGL (`MUJOCO_GL=egl`, set in the image);
  `MUJOCO_GL=osmesa` renders on the CPU. Memory-T-Bench collection scripts need a display for pygame;
  rollouts do not.
* **Files owned by root.** Containers write `__pycache__`, `*.egg-info` and outputs into the mounted
  repository as root. Clean them with a throw-away container, e.g.
  `docker run --rm -v $PWD:/w alpine chown -R $(id -u):$(id -g) /w`.
* **Disk.** The image is about 30 GB; `docker builder prune` reclaims failed build layers.
* **Hugging Face.** Set `HF_TOKEN` (or run `huggingface-cli login`) if a dataset is gated.

## 🗂️ Repository layout

```
train.py / eval.py             Hydra training entry point / checkpoint rollout
scripts/run_camp.sh            Stage 1 → Stage 2 → evaluation in one command
camp/                          the method
├── config/                    Hydra configs: pretrain_memory_*, train_camp_*, train_dp_*, memory_task/, task/
├── model/memory/              CAMPMemory (recurrent core + DCT heads), CAMPMemoryImage (2D), CAMPMemoryImage3D (3D)
├── policy/                    CAMPImagePolicy (frozen memory), CAMPImageFinetunePolicy, CAMPImage3DFinetunePolicy
├── workspace/                 training loops (pretrain_memory_*, train_camp_*, train_dp_*)
├── dataset/                   Memory-T zarr loaders, Memory-Manip and RMBench hdf5 loaders, memory-conditioned variants
├── env/ env_runner/ gym_util/ rollout wrappers and parallel runners
├── common/                    checkpoint utilities, legacy-name remapping
└── scripts/ visualization/    memory evaluation and reconstruction plots
memory_t_bench/                Memory-T-Bench environments (PushT-derived, pymunk)
memory_manip_bench/            Memory-Manip-Bench environments, assets, teleop devices (stock robosuite 1.5.1)
scripts/memory_t_bench/        demo collection, packaging, downsampling
scripts/memory_manip_bench/    teleoperation, hdf5 tools, demo rendering
scripts/rmbench/               RMBench: demo conversion, config generation, training launcher, checkpoint export
└── eval/                      RMBench evaluator, policy adapter (policy_CAMP), demo / rollout rendering
docker/Dockerfile.rmbench      camp-rmbench image: camp:latest + the RoboTwin simulator stack for RMBench evaluation
third_party/diffusion_policy   upstream Diffusion Policy (git submodule, consumed verbatim)
third_party/pytorch3d_transforms  pure-PyTorch subset of pytorch3d.transforms
tests/                         pytest suite: imports, configs, envs, legacy remap, end-to-end pipelines on synthetic data
media/                         teaser and task gifs
```

To add a task, copy an existing one: an env under the benchmark package, an env runner (Memory-T) or
an entry in `camp/env_runner/memory_manip_image_runner.py::_ENV_MODULES` (Memory-Manip), a
`memory_task/<benchmark>/<task>.yaml` and the `task/<benchmark>/<task>_*.yaml` files.

## 📄 License and acknowledgements

The code is released under the MIT License (`LICENSE`). It builds on
[Diffusion Policy](https://github.com/real-stanford/diffusion_policy) (Chi et al., consumed verbatim
as a submodule), [robosuite](https://github.com/ARISE-Initiative/robosuite) and
[robomimic](https://github.com/ARISE-Initiative/robomimic); the RMBench integration evaluates on
[RMBench](https://github.com/RoboTwin-Platform/RMBench) / RoboTwin 2.0 and trains on the RMBench
authors' demonstrations (their own licenses apply); `third_party/pytorch3d_transforms` is a
subset of [PyTorch3D](https://github.com/facebookresearch/pytorch3d) and keeps its own license.

## 📚 Citation

```bibtex
@misc{wang2026rememberdidlearningbehavioral,
      title={Remember what you did?: Learning Behavioral Memories for Partially Observable Object Manipulation},
      author={Kuancheng Wang and Seungho Yeom and Jinglin Cao and Yuheng Zhi and Nikhil Shinde and Michael Yip},
      year={2026},
      eprint={2606.21188},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2606.21188},
}
```
