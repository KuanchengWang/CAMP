#!/usr/bin/env python3
"""Write the Stage-2 task configs for every RMBench task from memory_task/rmbench/*.yaml:
  camp/config/task/rmbench/<task>_image.yaml                (vanilla Diffusion Policy baseline)
  camp/config/task/rmbench/<task>_image_camp_finetune.yaml  (CAMP: DP conditioned on the finetuned memory)

    python scripts/rmbench/make_task_configs.py
"""
import glob, os, yaml

MEM_DIR = "camp/config/memory_task/rmbench"
OUT_DIR = "camp/config/task/rmbench"
SHAPE = """image_shape: &image_shape [3, 240, 320]      # native RMBench head camera (the memory sees a 96x128 copy)
shape_meta: &shape_meta
  obs:
    head_camera_image:
      shape: *image_shape
      type: rgb
    joint_pos:
      shape: [14]
      type: low_dim
  action:
    shape: [14]         # absolute joint targets: left arm (6), left gripper, right arm (6), right gripper
"""
RUNNER = """env_runner:
  # RoboTwin is not part of the training image: no rollouts during training
  # (training.rollout_every = 0); evaluate checkpoints with scripts/rmbench/ afterwards.
  _target_: camp.env_runner.noop_runner.NoopRunner
  max_steps: {max_steps}
"""
DP = """name: {task}_image

# Vanilla Diffusion Policy on the RMBench task "{task}" (head camera + 14-D joint state,
# 14-D absolute joint-target action). Data: data/rmbench/converted/{task}.hdf5 from
# scripts/rmbench/convert_rmbench.py.
#
# Pair with:  python train.py --config-name=train_dp_rmbench task=rmbench/{task}_image

task_name: {task}
env_name: {task}
dataset_path: data/rmbench/converted/{task}.hdf5
abs_action: false                # joint targets are used as recorded (no pose conversion)
rotation_rep: none
action_step_subsample: {sub}

{shape}
{runner}
dataset:
  _target_: camp.dataset.memory_manip_image_dataset.MemoryManipImageDataset
  shape_meta: *shape_meta
  dataset_path: ${{task.dataset_path}}
  horizon: ${{horizon}}
  pad_before: ${{eval:'${{n_obs_steps}}-1+${{n_latency_steps}}'}}
  pad_after: ${{eval:'${{n_action_steps}}-1'}}
  n_obs_steps: ${{dataset_obs_steps}}
  abs_action: ${{task.abs_action}}
  rotation_rep: ${{task.rotation_rep}}
  action_key: actions
  use_legacy_normalizer: false
  use_cache: true
  max_demos: null
  seed: 42
  val_ratio: 0.0                   # all demos train (no validation split)
"""
CAMP = """name: {task}_image_camp_finetune

# CAMP (Stage 2) on the RMBench task "{task}": Diffusion Policy on the 14-D joint-target
# action, conditioned on the pretrained memory (camp/config/memory_task/rmbench/{task}.yaml),
# whose recurrent core is finetuned jointly.
#
# Pair with:
#   python train.py --config-name=train_camp_rmbench_finetune task=rmbench/{task}_image_camp_finetune \\
#     lstm_checkpoint_path=data/rmbench_runs/{task}/best_model.pt

task_name: {task}
env_name: {task}
dataset_path: data/rmbench/converted/{task}.hdf5
abs_action: false
rotation_rep: none
action_step_subsample: {sub}     # must match the Stage-1 memory (camp/config/memory_task/rmbench/{task}.yaml)

memory:
  hidden_size: {hidden}

{shape}
{runner}
dataset:
  _target_: camp.dataset.rmbench_camp_finetune_dataset.RMBenchCAMPFinetuneDataset
  min_range: 0.4                   # rad; joints/actions with a smaller training range are not amplified beyond 2/0.4
  joint_noise_std: 0.01            # rad; Gaussian noise on the observed joint vector (training only)
  image_noise_std: 0.02            # Gaussian pixel noise on the policy image ([0,1] units, training only)
  brightness_jitter: 0.15          # +- additive brightness
  contrast_jitter: 0.15            # +- relative contrast
  image_blackout_prob: 0.0         # probability of feeding the policy a black image (forces use of the memory)
  shape_meta: *shape_meta
  dataset_path: ${{task.dataset_path}}
  lstm_checkpoint_path: ${{lstm_checkpoint_path}}
  lstm_normalizer_path: null       # defaults to <ckpt_dir>/normalizer.pt
  horizon: ${{horizon}}
  pad_before: ${{eval:'${{n_obs_steps}}-1+${{n_latency_steps}}'}}
  pad_after: ${{eval:'${{n_action_steps}}-1'}}
  n_obs_steps: ${{n_obs_steps}}
  abs_action: ${{task.abs_action}}
  rotation_rep: ${{task.rotation_rep}}
  action_key: actions
  dp_pos_slice: [0, 14]            # memory continuous channel = the whole joint vector
  dp_gripper_index: null           # memory has no separate gripper channel
  use_legacy_normalizer: false
  use_cache: true
  max_demos: null
  seed: 42
  val_ratio: 0.0                   # all demos train (no validation split)
  device: ${{training.device}}      # where the one-time pre-encoding runs
"""
STEP_LIMITS = {"observe_and_pickup": 250, "rearrange_blocks": 700, "cover_blocks": 1500, "swap_T": 600, "press_button": 1500,
               "swap_blocks": 1000, "blocks_ranking_try": 3500, "put_back_block": 500, "battery_try": 1000}
os.makedirs(OUT_DIR, exist_ok=True)
for f in sorted(glob.glob(os.path.join(MEM_DIR, "*.yaml"))):
    m = yaml.safe_load(open(f)); task = m["name"]
    kw = dict(task=task, sub=int(m.get("action_step_subsample", 1)), hidden=int(m["hidden_size"]), shape=SHAPE,
              runner=RUNNER.format(max_steps=STEP_LIMITS.get(task, 1000)))
    open(os.path.join(OUT_DIR, f"{task}_image.yaml"), "w").write(DP.format(**kw))
    open(os.path.join(OUT_DIR, f"{task}_image_camp_finetune.yaml"), "w").write(CAMP.format(**kw))
    print(f"{task}: subsample {kw['sub']}, hidden {kw['hidden']}")
