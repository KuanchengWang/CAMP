#!/usr/bin/env python3
"""Write camp/config/memory_task/rmbench/<task>.yaml from the converted hdf5 files.

Reads each task's episode lengths and writes the memory settings of the released checkpoints
(RELEASED below): action subsampling 4, except observe_and_pickup, whose target is visible in the
first frame only and therefore needs every frame (subsampling 1). A task not in the table gets
subsampling --subsample and past_chunk_H = longest demo / subsampling + a small margin.

    python scripts/rmbench/make_memory_task_configs.py --data data/rmbench/converted
"""
import argparse, glob, math, os
import h5py

TMPL = """# Stage-1 memory pretraining source for the RMBench task "{task}".
# Used by:  python train.py --config-name=pretrain_memory_rmbench memory_task=rmbench/{task}
name: {task}
env_name: {task}
hdf5_path: data/rmbench/converted/{task}.hdf5

# Observation subset the memory module sees: the head camera + the 14-D joint state.
shape_meta:
  obs:
    head_camera_image:
      shape: [3, 96, 128]
      type: rgb
    joint_pos:
      shape: [14]
      type: low_dim
  action:
    shape: [14]         # left arm (6), left gripper, right arm (6), right gripper — all continuous

hidden_size: {hidden}
action_step_subsample: {sub}
past_chunk_H: {H}         # >= longest demo / action_step_subsample (demos: {mn}-{mx} steps, median {med})
"""

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/rmbench/converted")
ap.add_argument("--out", default="camp/config/memory_task/rmbench")
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--subsample", type=int, default=4)
a = ap.parse_args()
# (action_step_subsample, past_chunk_H) of the memories behind the released RMBench checkpoints
RELEASED = {"rearrange_blocks": (4, 130), "blocks_ranking_try": (4, 650), "put_back_block": (4, 115),
            "battery_try": (4, 240), "swap_T": (4, 115), "swap_blocks": (4, 180), "cover_blocks": (4, 290),
            "press_button": (4, 180), "observe_and_pickup": (1, 250)}
os.makedirs(a.out, exist_ok=True)
for path in sorted(glob.glob(os.path.join(a.data, "*.hdf5"))):
    task = os.path.splitext(os.path.basename(path))[0]
    with h5py.File(path, "r") as f:
        lens = sorted(int(f["data"][d].attrs["num_samples"]) for d in f["data"])
    mn, mx, med = lens[0], lens[-1], lens[len(lens) // 2]
    sub, H = RELEASED.get(task, (a.subsample, int(math.ceil(mx / a.subsample / 5.0) * 5 + 25)))
    with open(os.path.join(a.out, f"{task}.yaml"), "w") as fh:
        fh.write(TMPL.format(task=task, hidden=a.hidden, sub=sub, H=H, mn=mn, mx=mx, med=med))
    print(f"{task:22s} episodes={len(lens)} steps {mn}/{med}/{mx} -> subsample {sub}, past_chunk_H {H}")
