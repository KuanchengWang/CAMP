"""
Standalone evaluation + visualization for a pretrained 3D LSTM checkpoint.

For each held-out validation episode we **replay both trajectories in the
memory_manip_bench env**:
  * GT: the demo's ``actions_abs`` driven through the env from the demo's
    initial state.
  * Recon: the same trajectory but with the LSTM's DCT-decoded predicted
    dimensions overwritten on top of GT (xyz always; gripper too if the
    pretrained ckpt has ``use_gripper_past_head=True``; rotation always GT
    for the current rot_repr='none' family of ckpts).

Per episode we save one MP4 in ``<ckpt_dir>/eval_viz/ep{i}_replay.mp4`` laid
out as a 2-row grid: row 0 = GT replay frames across every requested camera,
row 1 = Recon replay frames across the same cameras. So the comparison stays
inside the robot env's own view rather than being a 2-D projection onto a
static frame (which is misleading whenever the trajectory leaves the camera
frustum).

All replay/render logic comes from
``camp.visualization.memory_env_replay_viz_3d``; this script
is the loader / CLI driver.

Usage
-----
    python scripts/memory_manip_bench/viz_memory_pretrain.py \
        data/outputs/<stage1_run_a>/best_model.pt \
        data/outputs/<stage1_run_b>/best_model.pt

    # Or with explicit overrides:
    python scripts/memory_manip_bench/viz_memory_pretrain.py \
        <ckpt.pt> --n-episodes 6 --cameras peg_focus_view frontview sideview birdview \
        --image-size 384 --output-dir my_eval_dir
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

# Force a process-wide single-precision policy + headless matplotlib backend
# before any matplotlib import inside the viz module.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from camp.model.memory.camp_memory_image_3d import (
    CAMPMemoryImage3D,
)
from camp.dataset.memory_manip_memory_pretrain_dataset import (
    MemoryManipMemoryPretrainDataset,
    rot_repr_action_dim,
)
from camp.visualization.memory_pretrain_viz_3d import (
    _read_env_args,
)
from camp.visualization.memory_env_replay_viz_3d import (
    replay_and_compare,
)
from camp.scripts.eval_memory_image_3d import (
    evaluate as evaluate_camera_overlay_pdf,
)


def _resolve_hdf5_path(p: str) -> str:
    p = Path(p)
    if p.is_absolute():
        return str(p)
    cand = REPO / p
    if cand.exists():
        return str(cand)
    return str(p)


def _build_dataset_from_ckpt_args(args: dict, shape_meta: dict, hdf5_override: Optional[str]):
    hdf5_path = hdf5_override or args.get("hdf5_path")
    if hdf5_path is None:
        raise ValueError("ckpt['args'] has no hdf5_path; pass --hdf5 explicitly.")
    hdf5_path = _resolve_hdf5_path(hdf5_path)
    if not Path(hdf5_path).exists():
        raise FileNotFoundError(f"hdf5 not found: {hdf5_path}")

    rot_repr = str(args.get("rot_repr", "none"))
    gripper_dim = int(args.get("gripper_dim", 1))
    val_ratio = float(args.get("val_ratio", 0.1))
    seed = int(args.get("seed", 42))
    sub = int(args.get("action_step_subsample", 1))
    abs_action_key = str(args.get("abs_action_key", "actions_abs"))

    train_dataset = MemoryManipMemoryPretrainDataset(
        hdf5_path=hdf5_path,
        obs_shape_meta=shape_meta["obs"],
        val_ratio=val_ratio,
        seed=seed,
        action_step_subsample=sub,
        rot_repr=rot_repr,
        gripper_dim=gripper_dim,
        abs_action_key=abs_action_key,
    )
    return train_dataset.get_validation_dataset(), hdf5_path


def _build_model_from_ckpt_args(args: dict, shape_meta: dict, device: str):
    rot_repr = str(args.get("rot_repr", "none"))
    gripper_dim = int(args.get("gripper_dim", 1))
    action_dim = rot_repr_action_dim(rot_repr, gripper_dim)
    sm = {**shape_meta, "action": {"shape": [action_dim]}}

    model = CAMPMemoryImage3D(
        shape_meta=sm,
        action_dim=action_dim,
        gripper_dim=gripper_dim,
        hidden_size=int(args.get("hidden_size", 256)),
        num_layers=int(args.get("num_layers", 2)),
        dropout=float(args.get("dropout", 0.1)),
        past_chunk_H=int(args.get("past_chunk_H", 700)),
        past_n_bases=int(args.get("past_n_bases", 32)),
        past_abstraction=str(args.get("past_abstraction", "dct")),
        use_gripper_past_head=bool(args.get("use_gripper_past_head", True)),
        gripper_past_n_bases=args.get("gripper_past_n_bases"),
        gripper_past_abstraction=str(args.get("gripper_past_abstraction", "dct")),
        use_future_head=bool(args.get("use_future_head", False)),
        chunk_H=int(args.get("chunk_H", 16)),
        future_abstraction=str(args.get("future_abstraction", "raw")),
        future_n_bases=int(args.get("future_n_bases", 32)),
        num_future_modes=int(args.get("num_future_modes", 1)),
        use_vq=bool(args.get("use_vq", False)),
        vq_n_codes=int(args.get("vq_n_codes", 512)),
        vq_commitment_weight=float(args.get("vq_commitment_weight", 0.25)),
        crop_shape=tuple(args["crop_shape"]) if args.get("crop_shape") else None,
        obs_encoder_group_norm=bool(args.get("obs_encoder_group_norm", True)),
        eval_fixed_crop=True,
        freeze_encoder=False,
        num_kp=int(args.get("num_kp", 32)),
    ).to(device)
    return model


def evaluate(
    ckpt_path: str,
    *,
    output_dir: Optional[str] = None,
    n_episodes: int = 4,
    cameras: Optional[List[str]] = None,
    image_size: int = 256,
    hdf5_override: Optional[str] = None,
    device: str = "cuda",
    video_fps: int = 20,
    max_steps_per_episode: Optional[int] = None,
    # PDF (per-timestep camera-overlay) options
    pdf_enabled: bool = True,
    pdf_n_episodes: int = 8,
    pdf_n_timesteps: int = 12,
    pdf_cameras: Optional[List[str]] = None,
    pdf_splits: Optional[List[str]] = None,
) -> Path:
    ckpt_path = Path(ckpt_path).resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)
    print(f"\n========== Eval: {ckpt_path} ==========")
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    args = ckpt.get("args", {})
    shape_meta = ckpt["shape_meta"]

    # Print enough context that the user knows what's being evaluated.
    print(f"  rot_repr        : {args.get('rot_repr', 'none')}")
    print(f"  hidden_size     : {args.get('hidden_size')}")
    print(f"  past_chunk_H    : {args.get('past_chunk_H')}")
    print(f"  past_n_bases    : {args.get('past_n_bases')}")
    print(f"  past_abstr      : {args.get('past_abstraction')}")
    print(f"  use_grip_head   : {args.get('use_gripper_past_head', True)}")
    print(f"  grip_loss_type  : {args.get('gripper_past_loss_type', 'mse')}")
    print(f"  action_step_sub : {args.get('action_step_subsample', 1)}")
    print(f"  obs keys        : {list(shape_meta['obs'].keys())}")

    # Build val dataset.
    val_dataset, hdf5_path = _build_dataset_from_ckpt_args(args, shape_meta, hdf5_override)
    print(f"  hdf5            : {hdf5_path}  (val episodes: {len(val_dataset)})")
    env_args = _read_env_args(hdf5_path)
    if env_args is not None:
        print(f"  env_name        : {env_args.get('env_name')}")

    # Build model + load weights.
    model = _build_model_from_ckpt_args(args, shape_meta, device=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params          : {n_params:,}  (loaded {ckpt['epoch']=})") if "epoch" in ckpt else print(f"  params          : {n_params:,}")

    # Load normalizer next to the ckpt.
    norm_path = ckpt_path.parent / "normalizer.pt"
    if not norm_path.exists():
        raise FileNotFoundError(f"normalizer not found at {norm_path}")
    normalizer = torch.load(str(norm_path), map_location="cpu")
    print(f"  normalizer      : {norm_path}")

    # Output dir.
    out = Path(output_dir) if output_dir else (ckpt_path.parent / "eval_viz")
    out.mkdir(parents=True, exist_ok=True)
    print(f"  output_dir      : {out}")

    # Cap n_episodes to what's actually available.
    n_episodes = min(int(n_episodes), len(val_dataset))
    cams = tuple(cameras) if cameras else ("agentview", "frontview", "sideview", "birdview")
    written = replay_and_compare(
        model=model,
        val_dataset=val_dataset,
        normalizer=normalizer,
        hdf5_path=hdf5_path,
        output_dir=out,
        n_episodes=n_episodes,
        cameras=cams,
        image_size=int(image_size),
        device=device,
        video_fps=int(video_fps),
        max_steps_per_episode=max_steps_per_episode,
    )
    print(f"  wrote {len(written)} MP4 file(s)")

    # ---- Per-timestep camera-overlay PDF (uses the hdf5's stored intrinsics +
    # the recorded per-timestep frame, NOT a robosuite re-render). One pose PDF
    # (+ one gripper PDF when a pretrained gripper head exists) per (split,
    # demo, camera). Cameras default to whichever ones are in this hdf5's
    # camera_info AND have a matching obs/<cam>_image dataset.
    if pdf_enabled:
        import h5py
        import json
        with h5py.File(hdf5_path, "r") as _f:
            d0 = _f["data"][sorted(_f["data"].keys())[0]]
            ci = json.loads(d0.attrs["camera_info"])
            obs_cams = {k[:-len("_image")] for k in d0["obs"].keys() if k.endswith("_image")}
            usable = [c for c in ci.keys() if c in obs_cams]
        cams_for_pdf = list(pdf_cameras) if pdf_cameras else usable
        splits_for_pdf = tuple(pdf_splits) if pdf_splits else ("val",)
        for cam in cams_for_pdf:
            if cam not in usable:
                print(f"  [pdf] skipping camera {cam!r} (not in camera_info ∩ obs_keys: {usable})")
                continue
            pdf_out = out / "pdf" / cam
            print(f"  [pdf] camera={cam!r} -> {pdf_out}")
            evaluate_camera_overlay_pdf(
                checkpoint=str(ckpt_path),
                output_dir=str(pdf_out),
                n_episodes=int(pdf_n_episodes),
                n_timesteps=int(pdf_n_timesteps),
                camera=cam,
                device=device,
                splits=splits_for_pdf,
            )
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Standalone eval + multi-camera viz for a pretrained 3D LSTM ckpt.")
    parser.add_argument("ckpt", nargs="+", type=str,
                        help="One or more *.pt files to evaluate (each gets its own eval_viz/ dir).")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override output dir (per-ckpt subdir is NOT created — pass once per ckpt).")
    parser.add_argument("--n-episodes", type=int, default=4,
                        help="How many held-out val episodes to render (default 4).")
    parser.add_argument("--cameras", nargs="+", default=None,
                        help="Robosuite camera names. Default: agentview frontview sideview birdview. "
                             "The training-view camera is added implicitly if not in this list.")
    parser.add_argument("--image-size", type=int, default=256,
                        help="H=W for the robosuite off-screen render (default 256).")
    parser.add_argument("--hdf5", type=str, default=None,
                        help="Override the hdf5 path stored in the ckpt (useful when the dataset moved).")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--video-fps", type=int, default=20,
                        help="MP4 frame rate (default 20 = the demo control rate).")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Optional per-episode cap on replay length (in control steps). "
                             "Useful for fast iteration; default = full episode.")
    # --- camera-overlay PDF eval (per-timestep projection on the recorded camera frame)
    parser.add_argument("--no-pdf", action="store_true",
                        help="Skip the per-timestep camera-overlay PDF eval; only write the MP4 replay.")
    parser.add_argument("--pdf-n-episodes", type=int, default=8,
                        help="Number of episodes per split for the PDF eval (default 8).")
    parser.add_argument("--pdf-n-timesteps", type=int, default=12,
                        help="Number of sampled timesteps per PDF page-grid (default 12).")
    parser.add_argument("--pdf-cameras", nargs="+", default=None,
                        help="Cameras for the PDF eval. Must be present in the hdf5's camera_info "
                             "AND have a matching obs/<cam>_image. Defaults to all such cameras.")
    parser.add_argument("--pdf-splits", nargs="+", default=("val",),
                        choices=("train", "val"),
                        help="Which splits to render PDFs for (default: val).")
    a = parser.parse_args()

    for ck in a.ckpt:
        evaluate(
            ck,
            output_dir=a.output_dir,
            n_episodes=a.n_episodes,
            cameras=a.cameras,
            image_size=a.image_size,
            hdf5_override=a.hdf5,
            device=a.device,
            video_fps=a.video_fps,
            max_steps_per_episode=a.max_steps,
            pdf_enabled=not a.no_pdf,
            pdf_n_episodes=a.pdf_n_episodes,
            pdf_n_timesteps=a.pdf_n_timesteps,
            pdf_cameras=a.pdf_cameras,
            pdf_splits=list(a.pdf_splits),
        )


if __name__ == "__main__":
    main()
