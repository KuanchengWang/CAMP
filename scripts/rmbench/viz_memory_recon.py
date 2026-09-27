#!/usr/bin/env python3
"""Project the memory's reconstructed past-action trajectory into the RMBench head camera.

For validation episodes of a task, runs the Stage-1 memory (best_model.pt) over the
whole episode, takes the DCT past-head reconstruction of the last ``past_chunk_H``
14-D joint targets at a few time steps, converts ground truth and reconstruction to
end-effector positions of both arms with the Aloha-Agilex URDF (pytorch_kinematics),
and draws them on the 240x320 head-camera frame using the camera calibration stored
in the RMBench episodes (constant for demo_clean).

    python scripts/rmbench/viz_memory_recon.py --ckpt data/rmbench_runs/battery_try/best_model.pt \\
        --urdf data/rmbench/viz_src/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf \\
        --out data/rmbench_runs/viz/battery_try [--episodes 2] [--n_times 6] [--gif]

Outputs: <out>/<demo>_grid.png (GT vs reconstruction at n_times steps), <out>/<demo>.gif
(if --gif), <out>/metrics.json (per-arm end-effector and joint reconstruction errors).
Colours: ground truth left/right arm = cyan/blue, reconstruction = orange/red, current
end-effector = filled dot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from camp.scripts.eval_memory_image_3d import _build_model_from_ckpt, _load_torch, _normalize_seq, _unnormalize_chunk
from camp.workspace.pretrain_memory_image_workspace import build_past_chunk_targets
from camp.dataset.rmbench_memory_pretrain_dataset import RMBenchMemoryPretrainDataset

# Aloha-Agilex demo_clean head camera (constant in every episode) and robot base pose.
DEFAULT_K = np.array([[257.34, 0.0, 160.0], [0.0, 257.34, 120.0], [0.0, 0.0, 1.0]])
DEFAULT_E = np.array([[1.0, 0.0, 0.0, 0.032], [0.0, -0.8, -0.6, 0.45], [0.0, 0.6, -0.8, 1.35]])
ROBOT_POSE = np.array([0.0, -0.65, 0.0, 0.707, 0.0, 0.0, 0.707])   # xyz, quaternion (w, x, y, z)
ARMS = {"left": (slice(0, 6), "fl_link6"), "right": (slice(7, 13), "fr_link6")}
COL_GT = {"left": (255, 220, 0), "right": (255, 90, 0)}      # BGR: cyan-ish / blue-ish
COL_PRED = {"left": (0, 160, 255), "right": (0, 0, 230)}     # orange / red


def robot_to_world():
    T = np.eye(4)
    T[:3, :3] = R.from_quat([ROBOT_POSE[4], ROBOT_POSE[5], ROBOT_POSE[6], ROBOT_POSE[3]]).as_matrix()
    T[:3, 3] = ROBOT_POSE[:3]
    return T


class ArmFK:
    def __init__(self, urdf_path):
        import pytorch_kinematics as pk
        urdf = open(urdf_path, "rb").read()
        self.chains = {arm: pk.build_serial_chain_from_urdf(urdf, link) for arm, (_, link) in ARMS.items()}
        self.T_rw = robot_to_world()

    def world_positions(self, joints14: np.ndarray) -> dict:
        """(N, 14) joint vectors -> {arm: (N, 3) world positions of the wrist link}."""
        out = {}
        for arm, (sl, _) in ARMS.items():
            q = torch.as_tensor(np.ascontiguousarray(joints14[:, sl]), dtype=torch.float32)
            m = self.chains[arm].forward_kinematics(q).get_matrix().numpy()
            out[arm] = (self.T_rw[None] @ m)[:, :3, 3]
        return out


def project(points_world, K, E):
    pc = (E @ np.c_[points_world, np.ones(len(points_world))].T).T
    z = pc[:, 2:3]
    px = (K @ pc.T).T[:, :2] / np.maximum(z, 1e-6)
    return px, (z[:, 0] > 0.05)


def draw_traj(img, px, valid, color, thickness=1, closed_dot=False):
    pts = [(int(round(x)), int(round(y))) for (x, y), v in zip(px, valid) if v]
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
    if pts and closed_dot:
        cv2.circle(img, pts[0], 4, color, -1, cv2.LINE_AA)


def run_episode_full(model, normalizer, sample, device):
    """Full-width GT/pred past chunks: {gt: (T,pH,D), pred: (T,pH,D), mask: (T,pH)}."""
    T = sample["action"].shape[0]
    nobs = {k: sample[k].unsqueeze(0).to(device) for k in model.rgb_keys}
    for k in model.lowdim_keys:
        nobs[k] = _normalize_seq(normalizer, sample[k].unsqueeze(0).to(device), k)
    action_norm = _normalize_seq(normalizer, sample["action"].unsqueeze(0).to(device), "action")
    lengths = torch.tensor([T])
    with torch.no_grad():
        out = model(nobs, action_norm, lengths=lengths)
    gt_norm, mask = build_past_chunk_targets(action_norm.cpu().numpy(), lengths.numpy(), model.past_chunk_H)
    gt = _unnormalize_chunk(normalizer, torch.from_numpy(gt_norm[0]), "action")
    pred = _unnormalize_chunk(normalizer, out["past_pred_cont"][0].cpu(), "action")
    return {"gt": gt, "pred": pred, "mask": mask[0], "T": T}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--hdf5", default=None, help="override the hdf5 path stored in the checkpoint")
    ap.add_argument("--calib_episode", default=None, help="raw RMBench episode hdf5 to read K/E from (default: built-in constants)")
    ap.add_argument("--episodes", type=int, default=2, help="validation episodes to visualise")
    ap.add_argument("--n_times", type=int, default=6)
    ap.add_argument("--gif", action="store_true", help="also write a per-step gif of the first episode")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(a.ckpt)
    ckpt = _load_torch(ckpt_path, "cpu")
    args = ckpt.get("args", {})
    device = a.device if torch.cuda.is_available() else "cpu"
    model, shape_meta, args, _ = _build_model_from_ckpt(ckpt, device)
    normalizer = _load_torch(ckpt_path.parent / "normalizer.pt", "cpu")
    sub = int(args.get("action_step_subsample", 1))
    hdf5_path = a.hdf5 or args["hdf5_path"]
    dataset = RMBenchMemoryPretrainDataset(
        hdf5_path=hdf5_path, obs_shape_meta=shape_meta["obs"], val_ratio=float(args.get("val_ratio", 0.1)),
        seed=int(args.get("seed", 42)), action_step_subsample=sub, pos_dim=int(shape_meta["action"]["shape"][0]))
    val = dataset.get_validation_dataset()
    fk = ArmFK(a.urdf)
    K, E = DEFAULT_K, DEFAULT_E
    if a.calib_episode:
        with h5py.File(a.calib_episode, "r") as f:
            K = f["observation/head_camera/intrinsic_cv"][0].astype(np.float64)
            E = f["observation/head_camera/extrinsic_cv"][0].astype(np.float64)
    task = Path(hdf5_path).stem
    print(f"{task}: ckpt epoch {ckpt.get('epoch')} val_loss {ckpt.get('val_loss')}, past_chunk_H {model.past_chunk_H}, "
          f"subsample {sub}, val episodes {len(val)}")

    metrics = {}
    with h5py.File(hdf5_path, "r") as f:
        for li in range(min(a.episodes, len(val))):
            demo = val.demo_names[int(val.episode_indices[li])]
            sample = val[li]
            res = run_episode_full(model, normalizer, sample, device)
            T, pH = res["T"], model.past_chunk_H
            frames_native = f["data"][demo]["obs"]["head_camera_image"]     # (T_raw, 240, 320, 3)
            raw_index = lambda t: min(t * sub + (sub - 1), len(frames_native) - 1)
            # ---- quantitative: EE and joint errors over valid slots, all t ----
            ee_err = {arm: [] for arm in ARMS}; joint_err = []
            for t in range(1, T):
                m = res["mask"][t] > 0
                if not m.any():
                    continue
                g, p = res["gt"][t][m], res["pred"][t][m]
                joint_err.append(np.mean((g - p) ** 2))
                pg, pp = fk.world_positions(g), fk.world_positions(p)
                for arm in ARMS:
                    ee_err[arm].append(np.linalg.norm(pg[arm] - pp[arm], axis=1).mean())
            metrics[demo] = {"steps": int(T), "joint_mse_rad2": float(np.mean(joint_err)),
                             **{f"ee_err_cm_{arm}": float(np.mean(ee_err[arm]) * 100) for arm in ARMS}}
            print(f"  {demo}: {T} steps | joint MSE {metrics[demo]['joint_mse_rad2']:.4f} rad^2 | "
                  f"EE error left {metrics[demo]['ee_err_cm_left']:.1f} cm, right {metrics[demo]['ee_err_cm_right']:.1f} cm")
            # ---- qualitative ----
            times = np.unique(np.linspace(max(8, T // 12), T - 1, a.n_times).astype(int))
            panels = []
            gif_frames = []
            for t in (range(1, T) if (a.gif and li == 0) else times):
                img = np.ascontiguousarray(frames_native[raw_index(t)][..., ::-1])  # RGB -> BGR for cv2
                m = res["mask"][t] > 0
                # slot 0 is a_{t-1}; draw from oldest to newest so the line ends at the current pose
                order = np.where(m)[0][::-1]
                for kind, arr, cols, th in (("gt", res["gt"], COL_GT, 2), ("pred", res["pred"], COL_PRED, 1)):
                    pos = fk.world_positions(arr[t][order])
                    for arm in ARMS:
                        px, ok = project(pos[arm], K, E)
                        draw_traj(img, px, ok, cols[arm], th, closed_dot=(kind == "gt"))
                cv2.putText(img, f"{demo}  t={t}/{T}", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(img, f"{demo}  t={t}/{T}", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
                if t in times:
                    panels.append(img.copy())
                if a.gif and li == 0:
                    gif_frames.append(img[..., ::-1].copy())
            cols = 3; rows = int(np.ceil(len(panels) / cols))
            H, W = panels[0].shape[:2]
            grid = np.full((rows * H, cols * W, 3), 255, np.uint8)
            for i, pimg in enumerate(panels):
                r, c = divmod(i, cols); grid[r * H:(r + 1) * H, c * W:(c + 1) * W] = pimg
            legend = np.full((26, cols * W, 3), 255, np.uint8)
            cv2.putText(legend, "GT past trajectory: left=cyan right=blue | memory reconstruction: left=orange right=red",
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.imwrite(str(out / f"{demo}_grid.png"), np.vstack([legend, grid]))
            if gif_frames:
                from PIL import Image
                ims = [Image.fromarray(fr) for fr in gif_frames[::max(1, len(gif_frames) // 150)]]
                ims[0].save(out / f"{demo}.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
    metrics["_mean"] = {k: float(np.mean([v[k] for d, v in metrics.items() if not d.startswith("_")]))
                        for k in ("joint_mse_rad2", "ee_err_cm_left", "ee_err_cm_right")}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"mean over episodes: {metrics['_mean']} -> {out}")


if __name__ == "__main__":
    main()
