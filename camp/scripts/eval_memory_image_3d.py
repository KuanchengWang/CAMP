#!/usr/bin/env python3
"""
Evaluation & visualisation for the 3D CAMPMemoryImage3D.

For each sampled episode it runs the model through the full episode, then for a
handful of timesteps t renders:

  * the input ``agentview`` camera frame at t, with the **past goal-position
    trajectory** ``[goal_pos_{t-1}, …, goal_pos_{t-past_chunk_H}]`` projected
    into the camera and overlaid two ways — the recorded ground truth (orange)
    vs. the model's DCT reconstruction (sienna);
  * a companion strip of 1-D plots of the **past gripper command** over the same
    window (GT vs. the model's gripper-head DCT reconstruction).

Projection: ``goal_pos`` is the controller goal in the robot base frame (the
``actions_abs`` convention).  We Kabsch-fit the constant base→world rigid
transform from the recorded ``(actions_abs[:, :3], obs/robot0_eef_pos)`` pairs,
apply it to *both* GT and predicted points (so any small fit error affects them
equally), then project to pixels with the per-demo
``camera_info['<cam>']['intrinsics' | 'extrinsics']`` (extrinsics = camera pose
in world; MuJoCo camera looks down -z, so a ``diag(1, -1, -1)`` flip is applied
before the pinhole).

Usage
-----
python -m camp.scripts.eval_memory_image_3d \
    --checkpoint data/outputs/<stage1_run>/best_model.pt \
    --output_dir data/outputs/<stage1_run>/eval_viz \
    --n_episodes 20 --n_timesteps 20 --camera agentview
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

from camp.dataset.memory_manip_memory_pretrain_dataset import (
    MemoryManipMemoryPretrainDataset, collate_fn_lstm_obs_dict)  # noqa: F401  (collate kept for callers)
from camp.model.memory.camp_memory_image_3d import CAMPMemoryImage3D
from camp.workspace.pretrain_memory_image_workspace import (
    build_past_chunk_targets,
)


def _resolve_dataset_class(dotted_path):
    """Resolve the dataset class named in the checkpoint args (defaults to the
    generalizable MemoryManipMemoryPretrainDataset)."""
    from camp.common.legacy import remap_legacy_target
    dotted_path = remap_legacy_target(dotted_path)
    if not dotted_path:
        return MemoryManipMemoryPretrainDataset
    import importlib
    module_path, cls_name = dotted_path.rsplit('.', 1)
    return getattr(importlib.import_module(module_path), cls_name)

# Colours (mirrors the 2D eval script).
_C_GT_PAST   = "#fb8500"   # orange   — recorded past goal-pos trajectory
_C_PRED_PAST = "#bc6c25"   # sienna   — DCT-reconstructed past goal-pos trajectory
_C_EEF_NOW   = "#4169e1"   # royal blue — current end-effector position
_C_GRIP_GT   = "#fb8500"
_C_GRIP_PRED = "#bc6c25"


# ---------------------------------------------------------------------------
# small numerics
# ---------------------------------------------------------------------------

def _load_torch(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _normalize_seq(normalizer, x: torch.Tensor, key: str) -> torch.Tensor:
    B, T, D = x.shape
    return normalizer[key].normalize(x.reshape(B * T, D).unsqueeze(1)).squeeze(1).reshape(B, T, D).to(x.device)


def _unnormalize_chunk(normalizer, x: torch.Tensor, key: str) -> np.ndarray:
    """(T, K, D) normalised -> (T, K, D) numpy unnormalised."""
    T, K, D = x.shape
    return normalizer[key].unnormalize(x.reshape(T * K, D).unsqueeze(1)).squeeze(1).reshape(T, K, D).cpu().numpy()


def _kabsch(A: np.ndarray, B: np.ndarray):
    """Best rigid R, t with B ≈ A @ R.T + t  (det R = +1).  A, B: (N, 3)."""
    cA, cB = A.mean(0), B.mean(0)
    H = (A - cA).T @ (B - cB)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cB - R @ cA


def _world_to_pixel_matrix(K: np.ndarray, ext: np.ndarray, mode: str = "B") -> np.ndarray:
    """3x4 matrix mapping a homogeneous world point to homogeneous pixel coords,
    for one of four candidate camera conventions:
        'A': ext = camera-to-world,  OpenGL camera (looks down -z) -> flip y,z
        'B': ext = camera-to-world,  OpenCV camera (looks down +z) -> no flip   [robosuite hdf5]
        'C': ext = world-to-camera,  OpenGL                        -> flip y,z
        'D': ext = world-to-camera,  OpenCV                        -> no flip
    The robomimic-style ``camera_info['<cam>']['extrinsics']`` stored in these
    hdf5s is convention 'B' (verified across uncover / fruitswap / insertpeg /
    buttonlightbulb), but :func:`_pick_world_to_pixel` re-detects it from the
    data so this never silently goes wrong."""
    K4 = np.zeros((3, 4)); K4[:3, :3] = K
    if mode in ("A", "B"):                       # ext = camera-to-world -> invert
        R_wc = np.eye(4)
        R_wc[:3, :3] = ext[:3, :3].T
        R_wc[:3, 3] = -ext[:3, :3].T @ ext[:3, 3]
        ext_used = R_wc
    else:
        ext_used = ext
    flip = np.diag([1.0, -1.0, -1.0, 1.0]) if mode in ("A", "C") else np.eye(4)
    return K4 @ flip @ ext_used                   # (3, 4)


def _project(points_world: np.ndarray, T: np.ndarray):
    """(N,3) world -> ((N,2) pixel [u,v], (N,) bool valid)."""
    ph = np.concatenate([points_world, np.ones((len(points_world), 1))], axis=1)  # (N,4)
    px = ph @ T.T                                # (N,3)
    z = px[:, 2]
    valid = z > 1e-6
    zz = np.where(valid, z, 1.0)
    return np.stack([px[:, 0] / zz, px[:, 1] / zz], axis=1), valid


def _inbounds_frac(eef_world, K, ext, mode, H, W):
    px, valid = _project(eef_world, _world_to_pixel_matrix(K, ext, mode))
    inb = valid & (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
    return float(inb.mean())


def _pick_world_to_pixel(eef_world: np.ndarray, K: np.ndarray, ext: np.ndarray, H: int, W: int):
    """Use convention 'B' (verified across the robomimic uncover / fruitswap /
    insertpeg / buttonlightbulb hdf5s).  Only fall back to another convention if
    'B' is clearly broken for this demo (projects most eef points off-frame) —
    this keeps the verified-correct choice as the default and the search as a
    pure safety net (short / near-static trajectories can otherwise fool a
    'pick the most-centred' heuristic)."""
    if _inbounds_frac(eef_world, K, ext, "B", H, W) >= 0.5:
        return _world_to_pixel_matrix(K, ext, "B"), "B"
    best_mode = max(("A", "D", "C", "B"), key=lambda m: _inbounds_frac(eef_world, K, ext, m, H, W))
    return _world_to_pixel_matrix(K, ext, best_mode), best_mode


# ---------------------------------------------------------------------------
# model / dataset reconstruction from a checkpoint
# ---------------------------------------------------------------------------

def _build_model_from_ckpt(ckpt, device):
    a = ckpt.get("args", {})
    shape_meta = ckpt["shape_meta"]
    action_dim = int(shape_meta["action"]["shape"][0])
    gripper_dim = int(a.get("gripper_dim", 1))
    cs = a.get("crop_shape", [76, 76])
    crop_shape = tuple(cs) if isinstance(cs, (list, tuple)) else cs  # None -> no crop
    model = CAMPMemoryImage3D(
        shape_meta=shape_meta, action_dim=action_dim, gripper_dim=gripper_dim,
        hidden_size=int(a.get("hidden_size", 256)), num_layers=int(a.get("num_layers", 2)),
        dropout=float(a.get("dropout", 0.1)),
        past_chunk_H=int(a.get("past_chunk_H", 600)), past_n_bases=int(a.get("past_n_bases", 64)),
        past_abstraction=str(a.get("past_abstraction", "dct")),
        use_gripper_past_head=bool(a.get("use_gripper_past_head", True)),
        gripper_past_n_bases=a.get("gripper_past_n_bases", None),
        gripper_past_abstraction=str(a.get("gripper_past_abstraction", "dct")),
        use_future_head=bool(a.get("use_future_head", False)), chunk_H=int(a.get("chunk_H", 16)),
        future_abstraction=str(a.get("future_abstraction", "raw")), future_n_bases=int(a.get("future_n_bases", 32)),
        num_future_modes=int(a.get("num_future_modes", 1)),
        use_vq=bool(a.get("use_vq", False)), vq_n_codes=int(a.get("vq_n_codes", 512)),
        vq_commitment_weight=float(a.get("vq_commitment_weight", 0.25)),
        crop_shape=crop_shape,
        obs_encoder_group_norm=bool(a.get("obs_encoder_group_norm", True)),
        eval_fixed_crop=True, freeze_encoder=False, num_kp=int(a.get("num_kp", 32)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, shape_meta, a, gripper_dim


def _build_dataset_from_ckpt(ckpt_args, shape_meta):
    DatasetCls = _resolve_dataset_class(ckpt_args.get("dataset_class"))
    return DatasetCls(
        hdf5_path=ckpt_args.get("hdf5_path", "data/image_uncover.hdf5"),
        obs_shape_meta=shape_meta["obs"],
        val_ratio=float(ckpt_args.get("val_ratio", 0.05)),
        seed=int(ckpt_args.get("seed", 42)),
        max_train_episodes=ckpt_args.get("max_train_episodes", None),
        action_step_subsample=int(ckpt_args.get("action_step_subsample", 1)),
        rot_repr=str(ckpt_args.get("rot_repr", "none")),
        gripper_dim=int(ckpt_args.get("gripper_dim", 1)),
        abs_action_key=str(ckpt_args.get("abs_action_key", "actions_abs")),
    )


# ---------------------------------------------------------------------------
# per-episode forward
# ---------------------------------------------------------------------------

def _run_episode(model, normalizer, sample, device):
    """Returns dict with unnormalised GT/pred past goal_pos & gripper for one episode."""
    obs_keys = model.rgb_keys + model.lowdim_keys
    T = sample["action"].shape[0]
    nobs = {}
    for k in model.rgb_keys:
        nobs[k] = sample[k].unsqueeze(0).to(device)                       # (1,T,3,H,W) in [0,1]
    for k in model.lowdim_keys:
        nobs[k] = _normalize_seq(normalizer, sample[k].unsqueeze(0).to(device), k)
    action_norm = _normalize_seq(normalizer, sample["action"].unsqueeze(0).to(device), "action")  # (1,T,D)
    lengths = torch.tensor([T])
    with torch.no_grad():
        out = model(nobs, action_norm, lengths=lengths)

    pH = model.past_chunk_H
    Dc = model.continuous_action_dim
    has_grip = model.use_gripper_past_head and out.get("past_pred_grip") is not None
    # GT past (normalised) -> unnormalise (full action width) -> split
    gt_full_norm, past_mask = build_past_chunk_targets(action_norm.cpu().numpy(), lengths.numpy(), pH)  # (1,T,pH,D)
    gt_full = _unnormalize_chunk(normalizer, torch.from_numpy(gt_full_norm[0]), "action")               # (T,pH,D)
    # Pred past (normalised): concat continuous head + (gripper head | zeros) -> (T,pH,D) -> unnormalise.
    # (zeros for the trailing gripper dim(s) when there's no gripper head — we only read [:3] for the
    # pose trajectory, so the placeholder value is irrelevant; it just lets the 'action' normalizer apply.)
    cont0 = out["past_pred_cont"][0]                                                                   # (T,pH,Dc)
    if has_grip:
        tail = out["past_pred_grip"][0]
    else:
        tail = torch.zeros(*cont0.shape[:-1], model.action_dim - Dc, device=cont0.device, dtype=cont0.dtype)
    pred_full = _unnormalize_chunk(normalizer, torch.cat([cont0, tail], dim=-1).cpu(), "action")        # (T,pH,D)

    return {
        "T": T, "pH": pH, "has_grip": has_grip,
        "past_mask": past_mask[0],                       # (T, pH)  1 = valid slot
        "gt_pos": gt_full[..., :3],                      # (T, pH, 3)  base-frame goal_pos
        "pred_pos": pred_full[..., :3],                  # (T, pH, 3)
        "gt_grip": gt_full[..., -1],                     # (T, pH)
        "pred_grip": (pred_full[..., -1] if has_grip else None),  # (T, pH) or None
    }


# ---------------------------------------------------------------------------
# visualisation
# ---------------------------------------------------------------------------

def _visualise_episode(res, raw_img, Tproj, base_to_world, sampled_t, label, out_path):
    """raw_img: (T_raw, H, W, 3) uint8 already subsampled to match res['T'].
    Tproj: (3,4) world->pixel matrix (in the raw_img resolution)."""
    R_bw, t_bw = base_to_world
    H_img, W_img = raw_img.shape[1:3]

    ncols = min(4, len(sampled_t))
    nrows = (len(sampled_t) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows), squeeze=False)

    def _to_world_px(pos_base):                 # pos_base: (K,3)
        pos_world = pos_base @ R_bw.T + t_bw
        px, valid = _project(pos_world, Tproj)
        return px, valid

    for panel_idx, t in enumerate(sampled_t):
        ax = axes[panel_idx // ncols][panel_idx % ncols]
        ax.imshow(raw_img[t], extent=[0, W_img, H_img, 0])
        valid_slot = res["past_mask"][t] > 0.5
        if valid_slot.any():
            # ordered recent (k=0) -> older; reverse so the line reads oldest -> newest = up-to-t
            order = np.where(valid_slot)[0][::-1]
            for tag, pos, c, z in (("gt", res["gt_pos"][t], _C_GT_PAST, 6),
                                   ("pred", res["pred_pos"][t], _C_PRED_PAST, 7)):
                px, vp = _to_world_px(pos[order])
                m = vp
                if m.any():
                    ax.plot(px[m, 0], px[m, 1], "-o", color=c, ms=2.0, lw=1.0, alpha=0.75, zorder=z)
                    ax.plot(px[m, 0][0],  px[m, 1][0],  "s", color=c, ms=5, zorder=z + 4)   # oldest
                    ax.plot(px[m, 0][-1], px[m, 1][-1], "*", color=c, ms=8, zorder=z + 4)   # newest (≈ a_{t-1})
        # current eef position (from the proprio that was fed in) -> project too
        # (we only kept goal_pos in `res`; current eef ≈ goal_pos at slot 0 of next step, skip if unavailable)
        ax.set_xlim(0, W_img); ax.set_ylim(H_img, 0)
        ax.set_title(f"t = {t}", fontsize=9); ax.set_aspect("equal")
    for j in range(len(sampled_t), nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    handles = [
        Line2D([0], [0], color=_C_GT_PAST,   marker="o", lw=1.5, label="past goal_pos — GT"),
        Line2D([0], [0], color=_C_PRED_PAST, marker="o", lw=1.5, label="past goal_pos — DCT recon"),
        Line2D([0], [0], color="gray", ls="none", marker="s", ms=6, label="oldest"),
        Line2D([0], [0], color="gray", ls="none", marker="*", ms=9, label="newest (≈ a_{t-1})"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8,
               frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(label, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _visualise_gripper(res, sampled_t, label, out_path):
    ncols = min(4, len(sampled_t))
    nrows = (len(sampled_t) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.4 * nrows), squeeze=False)
    for panel_idx, t in enumerate(sampled_t):
        ax = axes[panel_idx // ncols][panel_idx % ncols]
        valid = res["past_mask"][t] > 0.5
        k = np.where(valid)[0]
        if len(k):
            # x-axis: "steps before t" (slot 0 = t-1)  -> plot oldest-on-left
            x = -(k + 1)[::-1]
            ax.plot(x, res["gt_grip"][t][k][::-1], "-", color=_C_GRIP_GT, lw=1.4, label="GT cmd")
            ax.plot(x, res["pred_grip"][t][k][::-1], "--", color=_C_GRIP_PRED, lw=1.4, label="DCT recon")
        ax.axhline(0, color="k", lw=0.4, alpha=0.4)
        ax.set_ylim(-1.4, 1.4); ax.set_title(f"t = {t}", fontsize=9)
        ax.set_xlabel("steps before t", fontsize=7); ax.set_ylabel("gripper cmd", fontsize=7)
    for j in range(len(sampled_t), nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)
    handles = [Line2D([0], [0], color=_C_GRIP_GT, lw=1.5, label="GT command"),
               Line2D([0], [0], color=_C_GRIP_PRED, ls="--", lw=1.5, label="DCT reconstruction")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=True, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"{label} — past gripper command", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# quantitative
# ---------------------------------------------------------------------------

def _quant(res):
    valid = res["past_mask"] > 0.5
    if valid.sum() == 0:
        return dict(pos_mae=0.0, pos_rmse=0.0, grip_mae=float("nan"))
    de = np.abs(res["pred_pos"] - res["gt_pos"])[valid]                       # (Nvalid, 3)
    grip_mae = float(np.abs(res["pred_grip"] - res["gt_grip"])[valid].mean()) if res.get("pred_grip") is not None else float("nan")
    return dict(pos_mae=float(de.mean()), pos_rmse=float(np.sqrt((de ** 2).mean())), grip_mae=grip_mae)


# ---------------------------------------------------------------------------
# Callable entry (used by both the CLI below and the standalone eval driver
# in /workspace/eval_memory_pretrain_viz.py).
# ---------------------------------------------------------------------------

def evaluate(
    checkpoint,
    output_dir,
    *,
    n_episodes: int = 8,
    n_timesteps: int = 12,
    camera: str = "agentview",
    device: str = "cuda",
    splits=("train", "val"),
):
    """Run the per-timestep camera-overlay eval on one ckpt, writing
    ``{demo_name}_pose.pdf`` (+ ``{demo_name}_gripper.pdf`` when a pretrained
    gripper head is present) for ``n_episodes`` episodes in each requested
    split. Returns the output directory."""
    ckpt_path = Path(checkpoint)
    assert ckpt_path.exists(), f"not found: {ckpt_path}"
    ckpt = _load_torch(ckpt_path, "cpu")
    dev = device if torch.cuda.is_available() else "cpu"

    norm_path = ckpt_path.parent / "normalizer.pt"
    assert norm_path.exists(), f"normalizer not found at {norm_path}"
    normalizer = _load_torch(norm_path, "cpu")

    model, shape_meta, ckpt_args, gripper_dim = _build_model_from_ckpt(ckpt, dev)
    dataset = _build_dataset_from_ckpt(ckpt_args, shape_meta)
    val_dataset = dataset.get_validation_dataset()
    s_sub = int(ckpt_args.get("action_step_subsample", 1))

    print(f"\n{'='*66}\nCAMPMemoryImage3D — eval & viz\n{'='*66}")
    print(f"checkpoint : {ckpt_path}  (epoch {ckpt.get('epoch','?')}, val_loss={ckpt.get('val_loss', float('nan')):.5f})")
    print(f"device     : {dev}   |   camera: {camera}   |   subsample: {s_sub}")
    print(f"obs keys   : rgb={model.rgb_keys}  low_dim={model.lowdim_keys}")
    print(f"action     : dim={model.action_dim} (continuous={model.continuous_action_dim}, gripper={gripper_dim}), rot_repr={ckpt_args.get('rot_repr','none')}")
    print(f"past_chunk_H={model.past_chunk_H}  train/val episodes: {len(dataset)}/{len(val_dataset)}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in splits:
        (out_dir / sub).mkdir(exist_ok=True)

    import h5py
    f = h5py.File(dataset.hdf5_path, "r")
    try:
        import json
        all_splits = {"train": dataset, "val": val_dataset}
        for split_name in splits:
            ds = all_splits[split_name]
            n_ep = min(int(n_episodes), len(ds))
            if n_ep == 0:
                continue
            ep_local = np.round(np.linspace(0, len(ds) - 1, n_ep)).astype(int)
            agg = []
            print(f"\n--- {split_name} ({n_ep} episodes) ---")
            for rank, li in enumerate(ep_local):
                li = int(li)
                demo_name = ds.demo_names[int(ds.episode_indices[li])]
                sample = ds[li]
                res = _run_episode(model, normalizer, sample, dev)
                T = res["T"]
                q = _quant(res); agg.append(q)

                # raw camera frame + camera_info + base->world correspondence, sub-sampled to match `res`
                g = f["data"][demo_name]
                ci_all = json.loads(g.attrs["camera_info"])
                if camera not in ci_all:
                    raise KeyError(
                        f"camera {camera!r} not in {Path(dataset.hdf5_path).name}'s camera_info "
                        f"(have: {list(ci_all)}).")
                cam_info = ci_all[camera]
                K = np.asarray(cam_info["intrinsics"], dtype=np.float64)
                ext = np.asarray(cam_info["extrinsics"], dtype=np.float64)
                img_key = f"{camera}_image"
                if img_key not in g["obs"]:
                    raise KeyError(
                        f"obs '{img_key}' not in {Path(dataset.hdf5_path).name} "
                        f"(have: {list(g['obs'].keys())}).")
                raw_img = np.asarray(g["obs"][img_key][...])                               # (T_raw, H, W, 3) uint8
                eef_w = np.asarray(g["obs"]["robot0_eef_pos"][...], dtype=np.float64)      # (T_raw, 3) world
                gpos_b = np.asarray(g["actions_abs"][...], dtype=np.float64)[:, :3]        # (T_raw, 3) base
                n0 = min(len(raw_img), len(eef_w), len(gpos_b))
                raw_img, eef_w, gpos_b = raw_img[:n0], eef_w[:n0], gpos_b[:n0]
                if s_sub > 1:
                    raw_img, eef_w, gpos_b = raw_img[s_sub - 1::s_sub], eef_w[s_sub - 1::s_sub], gpos_b[s_sub - 1::s_sub]
                m = min(len(raw_img), T)
                raw_img, eef_w, gpos_b = raw_img[:m], eef_w[:m], gpos_b[:m]
                base_to_world = _kabsch(gpos_b, eef_w)                                     # R, t : world ≈ base@R.T + t
                Tproj, cam_mode = _pick_world_to_pixel(eef_w, K, ext, raw_img.shape[1], raw_img.shape[2])

                sampled_t = np.unique(np.clip(np.round(np.linspace(min(5, m - 1), m - 2, int(n_timesteps))).astype(int), 0, m - 1))
                label = f"{split_name} {demo_name} (T={T}, cam={camera})"
                p_img = out_dir / split_name / f"{demo_name}_pose.pdf"
                _visualise_episode(res, raw_img, Tproj, base_to_world, sampled_t, label, p_img)
                grip_str = f"{q['grip_mae']:.3f}" if not np.isnan(q['grip_mae']) else "n/a"
                made = [p_img.name]
                if res.get("has_grip"):
                    p_grip = out_dir / split_name / f"{demo_name}_gripper.pdf"
                    _visualise_gripper(res, sampled_t, label, p_grip)
                    made.append(p_grip.name)
                print(f"  [{rank+1}/{n_ep}] {label}  pos_MAE={q['pos_mae']:.4f}m  grip_MAE={grip_str}  cam_conv={cam_mode}  -> {', '.join(made)}")
            if agg:
                grip_vals = [a['grip_mae'] for a in agg if not np.isnan(a['grip_mae'])]
                grip_msg = f"  |  gripper MAE={np.mean(grip_vals):.3f}" if grip_vals else "  |  gripper head: off"
                print(f"  >> {split_name} mean: past goal_pos MAE={np.mean([a['pos_mae'] for a in agg]):.4f}m "
                      f"RMSE={np.mean([a['pos_rmse'] for a in agg]):.4f}m{grip_msg}")
    finally:
        f.close()
    print(f"\nSaved to: {out_dir}")
    return out_dir


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Evaluate / visualise CAMPMemoryImage3D")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--n_episodes", type=int, default=8)
    ap.add_argument("--n_timesteps", type=int, default=12)
    ap.add_argument("--camera", type=str, default="agentview",
                    help="camera_info key to project into (must have a matching obs/<camera>_image in the hdf5)")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--splits", nargs="+", default=("train", "val"),
                    help="Which splits to render (default: train val).")
    args = ap.parse_args()
    evaluate(
        checkpoint=args.checkpoint, output_dir=args.output_dir,
        n_episodes=args.n_episodes, n_timesteps=args.n_timesteps,
        camera=args.camera, device=args.device, splits=tuple(args.splits),
    )


if __name__ == "__main__":
    main()
