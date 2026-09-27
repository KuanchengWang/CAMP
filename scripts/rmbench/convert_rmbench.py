#!/usr/bin/env python3
"""Convert RMBench (RoboTwin 2.0) demonstrations into the robomimic-style hdf5 CAMP reads.

RMBench stores one hdf5 per episode (``data/<task>/demo_clean/data/episode<i>.hdf5``)
with JPEG-encoded camera frames under ``observation/<cam>/rgb`` and the 14-D joint
vector ``joint_action/vector`` = [left arm (6), left gripper, right arm (6), right
gripper]. This script writes one file per task::

    data/
      demo_<i>/
        obs/head_camera_image   (T, H, W, 3) uint8   decoded head camera
        obs/joint_pos           (T, 14)      float32 joint vector at step t
        actions                 (T, 14)      float32 joint vector at step t+1 (the target)
        actions_abs             (T, 14)      float32 same as actions (absolute joint targets)
      attrs: env_args, num_samples
    mask/train, mask/valid                   episode-level split (val_ratio, seeded)

Following RMBench's own Diffusion Policy pipeline, frame t's action is the joint
vector recorded at t+1, so the last recorded frame is dropped.

    python scripts/rmbench/convert_rmbench.py --src data/rmbench/data --task battery_try \\
        --out data/rmbench/battery_try.hdf5 [--cameras head_camera] [--size 240 320]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

import cv2
import h5py
import numpy as np


def episode_files(task_dir: Path):
    files = glob.glob(str(task_dir / "data" / "episode*.hdf5"))
    return sorted(files, key=lambda p: int(re.search(r"episode(\d+)\.hdf5$", p).group(1)))


def decode_frames(raw, size=None):
    frames = []
    for b in raw:
        img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if size is not None and (img.shape[0], img.shape[1]) != tuple(size):
            img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_AREA)
        frames.append(img)
    return np.stack(frames)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="RMBench data root (contains <task>/demo_clean/data/episode*.hdf5)")
    ap.add_argument("--task", required=True)
    ap.add_argument("--config", default="demo_clean")
    ap.add_argument("--cameras", nargs="+", default=["head_camera"])
    ap.add_argument("--size", nargs=2, type=int, default=None, metavar=("H", "W"), help="resize frames (default: keep 240x320)")
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    files = episode_files(Path(a.src) / a.task / a.config)
    if not files:
        raise SystemExit(f"no episodes under {Path(a.src) / a.task / a.config}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(a.seed)
    n_val = int(round(a.val_ratio * len(files)))
    val_idx = set(rng.choice(len(files), size=n_val, replace=False).tolist())
    lengths = []
    with h5py.File(a.out, "w") as out:
        data = out.create_group("data")
        for i, fp in enumerate(files):
            with h5py.File(fp, "r") as f:
                vec = np.asarray(f["joint_action/vector"][...], dtype=np.float32)   # (T, 14)
                cams = {c: decode_frames(f[f"observation/{c}/rgb"][...], a.size) for c in a.cameras}
            T = len(vec) - 1
            g = data.create_group(f"demo_{i}")
            obs = g.create_group("obs")
            for c, frames in cams.items():
                obs.create_dataset(f"{c}_image", data=frames[:T], chunks=(1, *frames.shape[1:]), compression="gzip", compression_opts=4)
            obs.create_dataset("joint_pos", data=vec[:T])
            g.create_dataset("actions", data=vec[1:T + 1])
            g.create_dataset("actions_abs", data=vec[1:T + 1])
            g.attrs["num_samples"] = T
            lengths.append(T)
            print(f"\r{a.task}: episode {i + 1}/{len(files)} (T={T})", end="", flush=True)
        data.attrs["env_args"] = json.dumps({"env_name": a.task, "type": "rmbench", "task_config": a.config,
                                             "embodiment": "aloha-agilex", "action": "joint_vector_14",
                                             "cameras": a.cameras, "image_size": list(a.size) if a.size else [240, 320]})
        data.attrs["total"] = int(sum(lengths))
        mask = out.create_group("mask")
        names = np.array([f"demo_{i}".encode() for i in range(len(files))])
        is_val = np.array([i in val_idx for i in range(len(files))])
        mask.create_dataset("train", data=names[~is_val]); mask.create_dataset("valid", data=names[is_val])
    print(f"\n{a.task}: {len(files)} episodes, steps min/median/max {min(lengths)}/{int(np.median(lengths))}/{max(lengths)}, "
          f"{os.path.getsize(a.out) / 1e9:.2f} GB -> {a.out}")


if __name__ == "__main__":
    main()
