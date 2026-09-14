"""
Rollout-time visualization for the 3D LSTM-DP stitch — **fully aligned with
the standalone eval CLI** (``eval_memory_pretrain_viz.py``):

For each chosen seed of the rollout we save the same two artifacts the eval
CLI saves for a pretrained-LSTM val episode:

  1. ``epoch{N:04d}_{seed}_replay.mp4`` — env-replay video, GT actions on top
     row vs LSTM-recon-overwritten actions on the bottom row, one column per
     requested robosuite camera. Same producer as the eval CLI.

  2. ``pdf/<camera>/epoch{N:04d}_{seed}_pose.pdf`` — per-timestep camera
     overlay. At ~12 sampled snapshot times we render the env's camera frame
     at that step and project both trajectories onto it via the env's
     intrinsics+extrinsics + a Kabsch base→world fit. Same producer as the
     eval CLI (re-uses ``_visualise_episode`` / ``_visualise_gripper`` from
     ``camp.scripts.eval_memory_image_3d``).
     One PDF per camera the user requested; the model's training camera is
     auto-prepended.

  3. ``pdf/<camera>/epoch{N:04d}_{seed}_gripper.pdf`` — only when the LSTM
     ckpt has ``use_gripper_past_head=True``.

The trajectory data comes from the env_runner's record_for_viz pipeline:
each trajectory carries ``gt_actions`` (every control-step action the policy
sent), ``eef_world`` (the post-step end-effector world position from the
robosuite obs — used for the Kabsch fit), and a list of ``snapshots`` each
holding the LSTM's ``past_pred_cont`` / ``past_pred_grip`` at a particular
control-step counter ``t``.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from camp.visualization.memory_pretrain_viz_3d import (
    _read_env_args,
)
from camp.visualization.memory_env_replay_viz_3d import (
    _build_replay_env, _replay, _build_recon_actions,
    _stitch_panel, _draw_labels, _save_video,
)


# ---------------------------------------------------------------------------
# Policy-action -> env-action (7-dim) conversion.
#
# The rollout's gt_actions are the POLICY's output: 4-, 8- or 10-dim depending
# on rot_repr ('none' / 'quat' / 'rot6d'). The raw robosuite env that we build
# for replay expects the 7-dim [pos, axisangle, grip] absolute command.
# ``MemoryManipImageWrapper._undo_transform_action`` does this at rollout
# time; for replay we need the same conversion.
# ---------------------------------------------------------------------------

def _policy_action_to_env_action(
    action: np.ndarray,
    *,
    default_orientation_axisangle: Sequence[float] = (np.pi, 0.0, 0.0),
) -> np.ndarray:
    """``(T, action_dim) policy action -> (T, 7) env action``.

    Layout dispatch (single-arm pomdp tasks):
      * action_dim == 7  -> already in env format, identity passthrough.
      * action_dim == 10 -> [pos(3), rot6d(6), grip(1)] -> [pos(3), axisangle(3), grip(1)]
      * action_dim == 8  -> [pos(3), quat(4),  grip(1)] -> [pos(3), axisangle(3), grip(1)]
      * action_dim == 4  -> [pos(3),           grip(1)] -> [pos(3), default(3),   grip(1)]
    """
    action = np.asarray(action, dtype=np.float32)
    if action.ndim != 2:
        raise ValueError(f"expected (T, D) shape, got {action.shape}")
    T, D = action.shape

    pos = action[:, :3]
    grip = action[:, -1:]

    if D == 7:
        return action.astype(np.float32, copy=True)
    if D == 10:
        from diffusion_policy.model.common.rotation_transformer import RotationTransformer
        rot = RotationTransformer(from_rep="rotation_6d", to_rep="axis_angle").forward(
            action[:, 3:9].astype(np.float32))
    elif D == 8:
        from diffusion_policy.model.common.rotation_transformer import RotationTransformer
        rot = RotationTransformer(from_rep="quaternion", to_rep="axis_angle").forward(
            action[:, 3:7].astype(np.float32))
    elif D == 4:
        rot = np.broadcast_to(
            np.asarray(default_orientation_axisangle, dtype=np.float32).reshape(1, 3),
            (T, 3)).astype(np.float32)
    else:
        raise ValueError(
            f"unsupported single-arm policy action_dim={D}; expected 4/7/8/10.")
    return np.concatenate([pos, rot.astype(np.float32), grip], axis=-1)
# Re-use the verified-correct camera-projection helpers + PDF makers from
# the standalone eval script — this is the alignment point.
from camp.scripts.eval_memory_image_3d import (
    _kabsch, _world_to_pixel_matrix, _pick_world_to_pixel,
    _visualise_episode, _visualise_gripper,
)


# ---------------------------------------------------------------------------
# Camera-projection matrix from a *live* robosuite env (instead of the hdf5's
# camera_info dict that the eval CLI reads). We still go through the same
# 4-convention auto-detect helper for safety.
# ---------------------------------------------------------------------------

def _env_camera_KE(env, camera_name: str, image_size: int):
    """Return (K, ext) for a camera registered with the env. K is the 3x3
    intrinsic matrix, ext is the 4x4 camera-to-world extrinsic (convention
    'B' in :func:`_pick_world_to_pixel` — i.e. the same convention the
    robomimic-style hdf5s store)."""
    from robosuite.utils.camera_utils import (
        get_camera_intrinsic_matrix, get_camera_extrinsic_matrix,
    )
    K = np.asarray(get_camera_intrinsic_matrix(
        sim=env.sim, camera_name=camera_name,
        camera_height=int(image_size), camera_width=int(image_size)),
        dtype=np.float64)
    ext = np.asarray(get_camera_extrinsic_matrix(
        sim=env.sim, camera_name=camera_name), dtype=np.float64)
    return K, ext


# ---------------------------------------------------------------------------
# Build the per-timestep `res` dict the eval-CLI PDF makers expect.
# ---------------------------------------------------------------------------

def _denormalise_per_key(normalizer, x: torch.Tensor, key: str) -> torch.Tensor:
    """Inverse of the workspace's _normalize_batch helper — mirror of the one
    in memory_pretrain_viz_3d (kept local so this module doesn't depend on the
    pretrain viz internals)."""
    shape = x.shape
    if x.dim() == 2:
        D = shape[-1]
        flat = x.unsqueeze(1)
    elif x.dim() == 3:
        B, T, D = shape
        flat = x.reshape(B * T, D).unsqueeze(1)
    else:
        raise ValueError(f"unexpected shape for unnormalize: {tuple(shape)}")
    out = normalizer[key].unnormalize(flat).squeeze(1)
    return out.reshape(*shape).to(x.device)


def _build_res_from_rollout(
    *,
    gt_actions: np.ndarray,           # (T, action_dim)  raw absolute action (post-denorm DP output)
    snapshots: List[dict],            # snapshots @ various control-step counters
    pH: int,
    Dc: int,                          # continuous dims (3 for rot_repr=none, 9 for rot6d, ...)
    Dg: int,
    grip_loss_type: str,              # 'bce' or 'mse'
    normalizer,                       # the LSTM-side LinearNormalizer
):
    """Build (gt_pos / pred_pos / gt_grip / pred_grip / past_mask) tensors
    indexed by control-step `t`, matching the layout `_visualise_episode` /
    `_visualise_gripper` consume.

    Slot semantics (same as eval script + pretraining loss):
      ``past[t, k, :] ≈ a_{t-1-k}``   (k=0 -> a_{t-1}, k=1 -> a_{t-2}, …)

    For `pred_pos[t]` at non-snapshot steps we forward-fill from the most
    recent snapshot whose ``t`` ≤ current step. The PDF maker only ever reads
    `pred_pos[t]` for t∈sampled_t, and we choose sampled_t from snapshot
    times below — so the fill is just defensive padding.
    """
    T = int(gt_actions.shape[0])
    gt_pos = np.zeros((T + 1, pH, 3), dtype=np.float32)
    pred_pos = np.zeros((T + 1, pH, 3), dtype=np.float32)
    gt_grip = np.zeros((T + 1, pH), dtype=np.float32)
    pred_grip = np.zeros((T + 1, pH), dtype=np.float32)
    past_mask = np.zeros((T + 1, pH), dtype=np.float32)

    # GT past chunks: dense.
    for t in range(T + 1):
        for k in range(pH):
            idx = t - 1 - k
            if 0 <= idx < T:
                gt_pos[t, k, :] = gt_actions[idx, :3]
                gt_grip[t, k]    = gt_actions[idx, -1]
                past_mask[t, k]  = 1.0

    # Recon past chunks: filled at snapshot times, forward-filled in between.
    # Denormalisation: the LSTM normalizer is fit over the full action
    # (cont_dim + gripper_dim); we pad with the GT gripper to recover the
    # cont channels, since LinearNormalizer is per-dim.
    has_recon = any(s.get("past_pred_cont") is not None for s in snapshots)
    has_grip_recon = any(s.get("past_pred_grip") is not None for s in snapshots)
    if has_recon:
        sorted_snaps = sorted(snapshots, key=lambda s: int(s["t"]))
        # Pre-compute each snapshot's denormalised cont + gripper.
        denorm_cont = {}    # snap_t -> (pH, 3)
        denorm_grip = {}    # snap_t -> (pH,)
        for s in sorted_snaps:
            sp = s.get("past_pred_cont")
            if sp is None:
                continue
            sp = np.asarray(sp, dtype=np.float32)                                  # (pH, Dc)
            # Pad to (pH, Dc + Dg) for denorm using LSTM normalizer.
            full = np.zeros((sp.shape[0], Dc + Dg), dtype=np.float32)
            full[:, :Dc] = sp
            full_t = torch.from_numpy(full)
            out = _denormalise_per_key(normalizer, full_t, "action").numpy()
            denorm_cont[int(s["t"])] = out[:, :3]                                  # first 3 cont dims = xyz
            grip = s.get("past_pred_grip")
            if grip is not None:
                grip = np.asarray(grip, dtype=np.float32)                          # (pH, Dg)
                if grip_loss_type == "bce":
                    grip_p = 1.0 / (1.0 + np.exp(-grip[:, 0]))                     # sigmoid -> prob closed
                    grip_v = 2.0 * (grip_p > 0.5).astype(np.float32) - 1.0          # binary -> ±1 (matches GT)
                else:
                    grip_v = grip[:, 0]
                denorm_grip[int(s["t"])] = grip_v

        # Forward-fill across t.
        last_cont = None
        last_grip = None
        snap_ts = sorted(denorm_cont.keys())
        snap_iter = iter(snap_ts)
        next_snap = next(snap_iter, None)
        for t in range(T + 1):
            while next_snap is not None and next_snap <= t:
                last_cont = denorm_cont[next_snap]
                last_grip = denorm_grip.get(next_snap)
                next_snap = next(snap_iter, None)
            if last_cont is not None:
                pred_pos[t] = last_cont
            if last_grip is not None:
                pred_grip[t] = last_grip
    return dict(
        T=T, pH=pH,
        has_grip=has_grip_recon,
        past_mask=past_mask,
        gt_pos=gt_pos,
        pred_pos=pred_pos,
        gt_grip=gt_grip,
        pred_grip=(pred_grip if has_grip_recon else None),
    )


# ---------------------------------------------------------------------------
# Top-level entry — fully aligned with eval_memory_pretrain_viz.evaluate(...)
# ---------------------------------------------------------------------------

def visualize_rollout(
    *,
    policy,
    trajectories: List[Dict],
    output_dir,
    epoch: int,
    n_seeds: int = 10,
    viz_timesteps_count: int = 12,
    hdf5_path: Optional[str] = None,
    cameras: Sequence[str] = ("agentview", "frontview", "sideview", "birdview"),
    image_size: int = 256,
    use_robosuite_render: bool = True,
    video_fps: int = 20,
) -> List[Path]:
    """Produce one MP4 + one pose PDF per (seed, camera) for the rollout.

    Output layout (mirrors :func:`eval_memory_pretrain_viz.evaluate`'s):

        <output_dir>/epoch{N:04d}_{seed}_replay.mp4
        <output_dir>/pdf/<camera>/epoch{N:04d}_{seed}_pose.pdf
        <output_dir>/pdf/<camera>/epoch{N:04d}_{seed}_gripper.pdf   # only when gripper head present

    Args
    ----
    policy : the LSTM-DP finetune policy. Must expose ``_lstm_normalizer`` +
        the ``lstm_*`` attributes set by ``_load_lstm_checkpoint``.
    trajectories : output of ``MemoryManipImageRunner.get_recorded_trajectories()``.
    output_dir : where to write outputs.
    epoch : current training epoch — embedded in every filename.
    n_seeds : at most this many seeds. The first ``n_seeds`` of trajectories.
    viz_timesteps_count : number of sampled snapshot times per pose PDF.
    hdf5_path : the task's training hdf5; used only to recover the env_args.
    cameras : robosuite cameras. The model's training camera is auto-prepended.
    image_size : H=W for the replay render.
    use_robosuite_render : if False, returns empty list (no env is built).
    video_fps : MP4 frame rate (default 20 = control rate).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not trajectories or n_seeds <= 0:
        return []
    if not use_robosuite_render:
        warnings.warn("[rollout_viz] use_robosuite_render=False -> skipping (no env build).")
        return []

    Dc = int(policy.lstm_continuous_action_dim)
    Dg = int(policy.lstm_gripper_dim)
    grip_loss_type = str(getattr(policy, "lstm_gripper_past_loss_type", "mse"))
    pH = int(getattr(policy.lstm_model, "past_chunk_H", 700))

    # Build replay env once (reused across seeds).
    env_args = _read_env_args(hdf5_path) if hdf5_path else None
    if env_args is None:
        warnings.warn(f"[rollout_viz] no env_args at {hdf5_path}; skipping.")
        return []

    # Auto-include the LSTM's training camera if missing.
    cam_list = list(cameras)
    training_cam = None
    rgb_keys = list(getattr(policy.lstm_model, "rgb_keys", []) or [])
    if rgb_keys:
        first = rgb_keys[0]
        training_cam = first[:-len("_image")] if first.endswith("_image") else first
    if training_cam is not None and training_cam not in cam_list:
        cam_list = [training_cam] + cam_list

    try:
        env = _build_replay_env(env_args, cameras=cam_list, image_size=image_size)
    except Exception as e:
        warnings.warn(f"[rollout_viz] failed to build replay env: {e!r}")
        return []

    written: List[Path] = []

    try:
        for traj in trajectories[:int(n_seeds)]:
            seed = int(traj["seed"])
            gt_actions = np.asarray(traj["gt_actions"], dtype=np.float32)            # (T_full, action_dim) raw 7-dim abs
            eef_world  = np.asarray(traj.get("eef_world", np.zeros((0, 3))),
                                    dtype=np.float64)                                # (T_full, 3)
            snapshots = list(traj.get("snapshots", []))
            T_full = int(gt_actions.shape[0])
            if T_full == 0 or len(snapshots) == 0:
                warnings.warn(f"[rollout_viz] seed={seed}: empty trajectory; skipping")
                continue

            # ---- Replay GT (one env reset per seed; capture per-cam frames) ----
            # Seed numpy + env.rng for the deterministic init state used during the rollout.
            np.random.seed(seed=seed)
            if hasattr(env, "rng"):
                env.rng = np.random.default_rng(int(seed))
            env.reset()
            init_state = env.sim.get_state().flatten()
            # Convert the policy's gt_actions (4 / 8 / 10-dim depending on
            # rot_repr) to the env's 7-dim [pos, axisangle, grip] format.
            gt_actions_env = _policy_action_to_env_action(gt_actions)
            gt_frames = _replay(env, init_state, model_xml=None,
                                actions_7d=gt_actions_env, camera_names=cam_list,
                                image_size=image_size)
            # ---- Replay Recon (overwrite xyz / gripper from snapshots) ----
            # For the MP4 (GT vs Recon) we still need a recon action sequence.
            # Use the LATEST snapshot's reconstruction (covers up to T_full-1
            # actions), forward-fill missing tail with GT.
            recon_xyz_full = None
            recon_grip_bin = None
            if snapshots:
                last = snapshots[-1]
                pp = last.get("past_pred_cont")
                if pp is not None:
                    pp = np.asarray(pp, dtype=np.float32)                            # (pH, Dc)
                    # Reverse: slot 0 -> a_{t-1} -> forward-time order.
                    pp_fwd = pp[::-1][:, :3]                                         # (pH, 3) un-denorm
                    # Denormalise via the LSTM normalizer.
                    full = np.zeros((pp.shape[0], Dc + Dg), dtype=np.float32)
                    full[:, :Dc] = pp[::-1]                                          # (pH, Dc) forward time
                    out = _denormalise_per_key(normalizer=policy._lstm_normalizer,
                                                x=torch.from_numpy(full),
                                                key="action").numpy()
                    pp_world = out[:, :3]                                            # (pH, 3) denorm world coords (base frame for actions_abs)
                    t_end = int(last["t"])
                    valid_k = min(pH, t_end)
                    recon_xyz_full = np.zeros((T_full, 3), dtype=np.float32)
                    recon_xyz_full[:] = gt_actions[:, :3]
                    if valid_k > 0:
                        recon_xyz_full[t_end - valid_k:t_end] = pp_world[-valid_k:]
                # gripper from last snapshot
                pg = last.get("past_pred_grip")
                if pg is not None and Dg > 0:
                    pg = np.asarray(pg, dtype=np.float32)
                    pg_fwd = pg[::-1, 0]
                    if grip_loss_type == "bce":
                        grip_b = (1.0 / (1.0 + np.exp(-pg_fwd)) > 0.5).astype(np.float32)
                    else:
                        grip_b = (pg_fwd > 0).astype(np.float32)
                    t_end = int(last["t"])
                    valid_k = min(pH, t_end)
                    recon_grip_bin = np.zeros((T_full,), dtype=np.float32)
                    recon_grip_bin[:] = (gt_actions[:, -1] > 0).astype(np.float32)
                    if valid_k > 0:
                        recon_grip_bin[t_end - valid_k:t_end] = grip_b[-valid_k:]

            if recon_xyz_full is None:
                # No usable cont recon -> the MP4 would equal GT; just save GT.
                rc_frames = gt_frames
            else:
                # Build recon actions in env 7-dim form: convert the policy
                # gt_actions first (so it's [pos, axisangle, grip] matching the
                # env), then overlay the LSTM's predicted xyz / gripper.
                gt_env_for_overlay = gt_actions_env  # already 7-dim
                recon_actions = _build_recon_actions(
                    gt_actions_abs=gt_env_for_overlay, recon_xyz=recon_xyz_full,
                    recon_grip_bin=recon_grip_bin)
                # second reset to the same init state
                np.random.seed(seed=seed)
                if hasattr(env, "rng"):
                    env.rng = np.random.default_rng(int(seed))
                env.reset()
                env.sim.set_state_from_flattened(init_state)
                env.sim.forward()
                rc_frames = _replay(env, init_state, model_xml=None,
                                    actions_7d=recon_actions, camera_names=cam_list,
                                    image_size=image_size)

            # ---- MP4: GT row vs Recon row, stitched per-camera ----
            n_steps = min(min(arr.shape[0] for arr in gt_frames.values()),
                           min(arr.shape[0] for arr in rc_frames.values()))
            panels: List[np.ndarray] = []
            for tt in range(n_steps):
                gt_row = [gt_frames[c][tt] for c in cam_list]
                rc_row = [rc_frames[c][tt] for c in cam_list]
                panel = _stitch_panel(gt_row, rc_row)
                panel = _draw_labels(panel, cam_list, t=tt, T=n_steps)
                panels.append(panel)
            mp4_path = output_dir / f"epoch{int(epoch):04d}_{seed}_replay.mp4"
            _save_video(panels, mp4_path, fps=int(video_fps))
            print(f"[rollout_viz] wrote {mp4_path}  ({n_steps} frames × {len(cam_list)} cams)")
            written.append(mp4_path)

            # ---- Per-camera pose PDF (uses the eval CLI's _visualise_episode) ----
            res = _build_res_from_rollout(
                gt_actions=gt_actions, snapshots=snapshots,
                pH=pH, Dc=Dc, Dg=Dg, grip_loss_type=grip_loss_type,
                normalizer=policy._lstm_normalizer,
            )
            # sampled_t: pick `viz_timesteps_count` snapshot times.
            snap_ts = sorted({int(s["t"]) for s in snapshots})
            if not snap_ts:
                continue
            chosen_idx = np.linspace(0, len(snap_ts) - 1,
                                     min(int(viz_timesteps_count), len(snap_ts))).astype(int)
            sampled_t = np.unique([snap_ts[i] for i in chosen_idx]).astype(int)
            sampled_t = np.clip(sampled_t, 0, T_full)

            # Kabsch base->world fit from the recorded (gt_actions[:,:3], eef_world).
            # If the eef_world buffer was not captured, fall back to identity (i.e.
            # treat the action as already-world-frame). The first ~25 % of the
            # episode is enough for a tight fit.
            if eef_world.shape[0] >= 4 and eef_world.shape[0] == gt_actions.shape[0]:
                base_to_world = _kabsch(
                    gt_actions[:, :3].astype(np.float64),
                    eef_world.astype(np.float64))
            else:
                base_to_world = (np.eye(3), np.zeros(3))

            pdf_root = output_dir / "pdf"
            for cam in cam_list:
                # imgs[t] = the frame AFTER t actions have been executed.
                # The `res` arrays from _build_res_from_rollout are sized
                # (T_full+1, pH, ...), so the t∈sampled_t (which come from
                # snapshot times in [n_action_steps, T_full]) all index in.
                imgs = gt_frames[cam]                                                # (T_full + 1, H, W, 3)
                # 3x4 world->pixel matrix for this camera.
                try:
                    K, ext = _env_camera_KE(env, cam, imgs.shape[1] if imgs.ndim == 4 else image_size)
                    Tproj, cam_mode = _pick_world_to_pixel(
                        eef_world if eef_world.shape[0] else np.zeros((1, 3)),
                        K, ext, imgs.shape[1], imgs.shape[2])
                except Exception as e:
                    warnings.warn(f"[rollout_viz] cam={cam} projection setup failed: {e!r}")
                    continue

                pdf_dir = pdf_root / cam
                pdf_dir.mkdir(parents=True, exist_ok=True)
                pose_path = pdf_dir / f"epoch{int(epoch):04d}_{seed}_pose.pdf"
                label = f"epoch {int(epoch)} seed {seed} (T={int(gt_actions.shape[0])}, cam={cam})"
                _visualise_episode(res, imgs, Tproj, base_to_world, sampled_t, label, pose_path)
                print(f"[rollout_viz] wrote {pose_path}")
                written.append(pose_path)

                if res.get("has_grip"):
                    grip_path = pdf_dir / f"epoch{int(epoch):04d}_{seed}_gripper.pdf"
                    _visualise_gripper(res, sampled_t, label, grip_path)
                    print(f"[rollout_viz] wrote {grip_path}")
                    written.append(grip_path)
    finally:
        try:
            env.close()
        except Exception:                                                            # pragma: no cover
            pass

    return written
