"""
Env-replay visualization for the 3D LSTM pretrained model.

Different from :mod:`memory_pretrain_viz_3d` (which projects trajectory points
onto a *static* initial-frame render and ends up off-frame whenever the camera
geometry doesn't put the workspace where you'd expect): this module
**actually replays the GT vs the LSTM-reconstructed action trajectory inside
the memory_manip_bench env** and captures per-step frames from each camera. The
output is one MP4 per validation episode, laid out as a grid:

    row 0: GT replay frames     [cam1 | cam2 | cam3 | ...]
    row 1: Recon replay frames  [cam1 | cam2 | cam3 | ...]

So the user sees the robot in the actual scene — moving as the ground-truth
demo did vs how it would move if it followed the LSTM's DCT-reconstructed
trajectory — from every requested view at once.

State restoration uses the per-demo ``states[:]`` array + ``model_file`` attr
that robomimic-style hdf5s carry, so the replay starts from the same scene
the demo started in (objects in their per-episode poses).

For ckpts where ``use_gripper_past_head=False`` and/or ``rot_repr='none'``,
the recon only covers a subset of the 7-dim env action ([pos, rotvec, grip]).
The missing channels are filled from the GT at each step — i.e. we isolate
the LSTM's predicted dimensions while keeping the rest aligned with the demo.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import h5py
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Env construction (mirrors the env_runner's abs-action setup)
# ---------------------------------------------------------------------------

def _build_replay_env(env_args: dict, cameras: Sequence[str], image_size: int):
    """Instantiate a raw robosuite env from the hdf5's ``env_args``, configured
    for absolute-action replay with off-screen rendering of N cameras."""
    import importlib
    import inspect
    import robosuite
    from robosuite.environments.base import REGISTERED_ENVS
    from camp.env_runner.memory_manip_image_runner import (
        _ENV_MODULES, _patch_controller_for_abs,
    )
    env_name = env_args["env_name"]
    if env_name in _ENV_MODULES:
        importlib.import_module(_ENV_MODULES[env_name])
    if env_name not in REGISTERED_ENVS:
        raise KeyError(
            f"robosuite env {env_name!r} is not registered; add it to "
            f"_ENV_MODULES in env_runner/memory_manip_image_runner.py.")

    kwargs = dict(env_args.get("env_kwargs", {}))
    kwargs["has_renderer"] = False
    kwargs["has_offscreen_renderer"] = True
    kwargs["use_camera_obs"] = True
    kwargs["hard_reset"] = False
    kwargs["camera_names"] = tuple(cameras)
    kwargs["camera_heights"] = int(image_size)
    kwargs["camera_widths"] = int(image_size)
    kwargs["render_gpu_device_id"] = kwargs.get("render_gpu_device_id", -1)
    # Crucial: replay the absolute actions through an absolute-input controller.
    kwargs["controller_configs"] = _patch_controller_for_abs(kwargs.get("controller_configs"))

    cls = REGISTERED_ENVS[env_name]
    sig = inspect.signature(cls.__init__)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if not has_var_kw:
        accepted = set(sig.parameters) - {"self"}
        kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    import memory_manip_bench  # noqa: F401  (registers the benchmark envs)
    return robosuite.make(env_name, **kwargs)


def _read_env_args(hdf5_path: str) -> Optional[dict]:
    try:
        import json
        with h5py.File(hdf5_path, "r") as f:
            if "env_args" not in f["data"].attrs:
                return None
            return json.loads(f["data"].attrs["env_args"])
    except Exception as e:                                                       # pragma: no cover
        warnings.warn(f"[env_replay] failed to read env_args from {hdf5_path}: {e!r}")
        return None


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def _decode(maybe_bytes) -> Optional[str]:
    if maybe_bytes is None:
        return None
    if isinstance(maybe_bytes, (bytes, bytearray, np.bytes_)):
        return maybe_bytes.decode()
    return str(maybe_bytes)


def _sanitize_mujoco_xml(xml: str) -> str:
    """The per-demo MuJoCo XML stored in robomimic-style hdf5s was written by a
    newer MuJoCo than the one bundled here (``mujoco==2.3.x`` series). Strip
    attributes / elements that the older parser rejects. We only remove things
    that have no functional effect on the kinematic replay (colorspace is just
    a texture-rendering hint; setting it doesn't change geometry or physics)."""
    import re
    if not xml:
        return xml
    # <texture ... colorspace="srgb" ...>  -> remove the attribute
    return re.sub(r'\s+colorspace="[^"]*"', '', xml)


def _render_one_frame(env, camera_names: Sequence[str], image_size: int) -> Dict[str, np.ndarray]:
    """One off-screen render per camera. robosuite renders bottom-up, so we
    flip vertically once here so the user sees the conventional top-down image."""
    out: Dict[str, np.ndarray] = {}
    for cam in camera_names:
        try:
            frame = env.sim.render(
                camera_name=cam, height=int(image_size), width=int(image_size))
            out[cam] = np.ascontiguousarray(np.flipud(frame))
        except Exception:                                                        # pragma: no cover
            out[cam] = np.zeros((int(image_size), int(image_size), 3), dtype=np.uint8)
    return out


def _replay(env, init_state, model_xml, actions_7d, camera_names, image_size):
    """Reset env to the demo's initial state + XML, step through ``actions_7d``,
    capture per-camera frames each step (including the initial frame).

    Returns: ``{cam: (T+1, H, W, 3) uint8 array}``.
    """
    # Per-demo XMLs stored by older robomimic captures use MuJoCo>=3 attributes
    # (`colorspace`, light/heightfield extensions, ...) that the bundled MuJoCo
    # 2.3.x parser rejects. Skip the reset_from_xml_string call and just
    # restore qpos/qvel — for the memory_manip_bench tasks the per-episode
    # randomisation lives in the state vector (object & robot joint poses),
    # not in the XML schema. The env's native XML (loaded by robosuite.make)
    # carries the same robot + object types.
    env.reset()
    env.sim.set_state_from_flattened(np.asarray(init_state, dtype=np.float64))
    env.sim.forward()

    per_cam: Dict[str, List[np.ndarray]] = {cam: [] for cam in camera_names}

    # Initial frame.
    f0 = _render_one_frame(env, camera_names, image_size)
    for cam in camera_names:
        per_cam[cam].append(f0[cam])

    actions_7d = np.asarray(actions_7d, dtype=np.float32)
    for action in actions_7d:
        try:
            env.step(action)
        except Exception as e:                                                   # pragma: no cover
            warnings.warn(f"[env_replay] env.step failed: {e!r}; truncating")
            break
        f = _render_one_frame(env, camera_names, image_size)
        for cam in camera_names:
            per_cam[cam].append(f[cam])
    return {cam: np.stack(per_cam[cam], axis=0) for cam in camera_names}


# ---------------------------------------------------------------------------
# Build the recon action sequence
# ---------------------------------------------------------------------------

def _build_recon_actions(
    *,
    gt_actions_abs: np.ndarray,        # (T, 7) raw [pos(3), rotvec(3), grip(1)]
    recon_xyz: np.ndarray,             # (T_recon, 3) denormalised world coords
    recon_grip_bin: Optional[np.ndarray] = None,    # (T_recon,) in {0, 1} or None
    grip_mapping_one_to_plus_one: bool = True,
    recon_orient: Optional[np.ndarray] = None,   # (T_recon, 4|6) LSTM-predicted orientation
    rot_repr: str = 'none',                       # 'none' | 'quat' | 'rot6d'
) -> np.ndarray:
    """Stitch the LSTM's predicted dimensions over the GT for everything else.
    Returns a (T, 7) action array ready for env.step.

    Behaviour matrix:
      * xyz   : always replaced with ``recon_xyz`` (length is min(T_recon, T);
                earlier steps that the LSTM didn't see fall back to GT xyz).
      * rotvec: replaced with ``recon_orient`` converted to axis_angle when
                ``rot_repr`` is 'quat' or 'rot6d' AND ``recon_orient`` is
                provided. Falls back to GT for ``rot_repr='none'`` ckpts.
      * grip  : replaced when ``recon_grip_bin`` is provided; otherwise GT.
                The binary {0,1} prediction is mapped to {-1, +1} env command.
    """
    T = gt_actions_abs.shape[0]
    out = gt_actions_abs.copy()

    # xyz
    n_xyz = min(int(recon_xyz.shape[0]), T)
    if n_xyz > 0:
        out[T - n_xyz:T, :3] = recon_xyz[-n_xyz:]

    # rotation
    if recon_orient is not None and rot_repr in ('quat', 'rot6d'):
        from diffusion_policy.model.common.rotation_transformer import RotationTransformer
        from_rep = 'quaternion' if rot_repr == 'quat' else 'rotation_6d'
        rt = RotationTransformer(from_rep=from_rep, to_rep='axis_angle')
        n_r = min(int(recon_orient.shape[0]), T)
        if n_r > 0:
            out[T - n_r:T, 3:6] = rt.forward(recon_orient[-n_r:])

    # gripper
    if recon_grip_bin is not None:
        n_g = min(int(recon_grip_bin.shape[0]), T)
        if n_g > 0:
            if grip_mapping_one_to_plus_one:
                out[T - n_g:T, 6] = 2.0 * (recon_grip_bin[-n_g:] > 0.5).astype(np.float32) - 1.0
            else:
                out[T - n_g:T, 6] = recon_grip_bin[-n_g:].astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Video writing
# ---------------------------------------------------------------------------

def _stitch_panel(gt_row: List[np.ndarray], recon_row: List[np.ndarray]) -> np.ndarray:
    """Two-row × N-camera panel: GT on top, Recon on bottom."""
    top = np.concatenate(gt_row, axis=1)
    bot = np.concatenate(recon_row, axis=1)
    return np.concatenate([top, bot], axis=0)


def _draw_labels(panel: np.ndarray, camera_names: Sequence[str], t: int, T: int) -> np.ndarray:
    """Overlay 'GT' / 'Recon' on the two rows + camera names on top.

    Uses cv2 for in-place text — keeps the dependency surface tiny (already a
    transitive dep) and avoids matplotlib for every frame."""
    import cv2
    img = np.ascontiguousarray(panel.copy())
    H, W = img.shape[:2]
    row_h = H // 2
    cam_w = W // max(1, len(camera_names))
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(img, "GT",    (5, 22),       font, 0.6, (0, 200, 0), 2, cv2.LINE_AA)
    cv2.putText(img, "Recon", (5, row_h + 22), font, 0.6, (240, 140, 0), 2, cv2.LINE_AA)
    for i, cam in enumerate(camera_names):
        cv2.putText(img, cam, (i * cam_w + 5, H - 8),
                    font, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(img, f"t={t}/{T}", (W - 110, 22),
                font, 0.55, (240, 240, 240), 2, cv2.LINE_AA)
    return img


def _save_video(frames: List[np.ndarray], path: Path, fps: int):
    import imageio
    with imageio.get_writer(str(path), fps=int(fps), codec="libx264",
                            quality=8, macro_block_size=1) as w:
        for fr in frames:
            w.append_data(fr)


# ---------------------------------------------------------------------------
# Get the LSTM's full-rate recon trajectory denormalised to world coords
# ---------------------------------------------------------------------------

def _lstm_recon_for_episode(
    *,
    model,
    val_dataset,
    ep_idx: int,
    normalizer,
    device: str,
) -> Dict[str, np.ndarray]:
    """Forward the LSTM on val_dataset[ep_idx]; return denormalised xyz +
    binary gripper for the full episode in forward-time order.

    The recon at time t in the LSTM's output ``past_pred_cont[T-1, k]`` covers
    action ``a_{T-2-k}``. We pick t=T-1 (end of episode) and reverse to get
    forward-time xyz, then pad/clip to the dataset's episode length.
    """
    from camp.visualization.memory_pretrain_viz_3d import (
        _gather_episode_predictions,
    )
    sample = val_dataset[ep_idx]
    return _gather_episode_predictions(model, sample, normalizer, device)


# ---------------------------------------------------------------------------
# Top-level entry
# ---------------------------------------------------------------------------

def replay_and_compare(
    *,
    model,
    val_dataset,
    normalizer,
    hdf5_path: str,
    output_dir,
    n_episodes: int = 4,
    cameras: Sequence[str] = ("agentview", "frontview", "sideview", "birdview"),
    image_size: int = 256,
    device: str = "cuda",
    video_fps: int = 20,
    epoch: Optional[int] = None,
    max_steps_per_episode: Optional[int] = None,
) -> List[Path]:
    """For each of ``n_episodes`` val episodes, replay GT vs LSTM-reconstructed
    actions in the memory_manip_bench env, capture per-camera frames, and save
    one MP4 per episode. Returns the list of MP4 paths written.

    The training camera (the first rgb key in ``val_dataset.obs_shape_meta``)
    is auto-prepended to the camera list if not already there, so the user
    always sees what the model itself saw plus the standard side views.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env_args = _read_env_args(hdf5_path)
    if env_args is None:
        raise RuntimeError(f"{hdf5_path} has no env_args attr — can't build replay env.")

    # Auto-include the model's training camera if missing.
    cam_list = list(cameras)
    training_cam = None
    if getattr(val_dataset, "rgb_keys", None):
        first = val_dataset.rgb_keys[0]
        training_cam = first[:-len("_image")] if first.endswith("_image") else first
    if training_cam is not None and training_cam not in cam_list:
        cam_list = [training_cam] + cam_list

    # Build env once (reused across episodes).
    env = _build_replay_env(env_args, cameras=cam_list, image_size=image_size)

    # Map val episode index -> raw demo name in the hdf5.
    demo_names_for_val = [val_dataset.demo_names[int(i)] for i in val_dataset.episode_indices]
    n = min(int(n_episodes), len(demo_names_for_val))
    if n <= 0:
        return []

    written: List[Path] = []
    try:
        with h5py.File(hdf5_path, "r") as f:
            for ep_i in range(n):
                demo_name = demo_names_for_val[ep_i]
                demo = f["data"][demo_name]
                gt_actions_full = np.asarray(demo["actions_abs"][:], dtype=np.float32)   # (T, 7)
                init_state = np.asarray(demo["states"][0], dtype=np.float64)
                model_xml = _decode(demo.attrs.get("model_file", None))

                # Forward the LSTM on this episode.
                try:
                    res = _lstm_recon_for_episode(
                        model=model, val_dataset=val_dataset,
                        ep_idx=ep_i, normalizer=normalizer, device=device)
                except Exception as e:                                                   # pragma: no cover
                    warnings.warn(f"[env_replay] forward failed on ep {ep_i}: {e!r}; skipping")
                    continue

                # The dataset emits subsampled-rate actions; the env replay
                # runs at the original control rate. Map back when sub > 1.
                sub = int(getattr(val_dataset, "action_step_subsample", 1))
                T_full = int(gt_actions_full.shape[0])
                if max_steps_per_episode is not None:
                    T_full = min(T_full, int(max_steps_per_episode))
                gt_actions_full = gt_actions_full[:T_full]

                # The recon_xyz returned by _gather_episode_predictions lives in
                # subsampled time. Up-sample by repetition to align with the
                # full-rate env (sub=1 is the common case and is the identity).
                recon_xyz_sub = np.asarray(res["gt_xyz" if "recon_xyz" not in res else "recon_xyz"],
                                          dtype=np.float32)
                recon_xyz_sub = np.asarray(res["recon_xyz"], dtype=np.float32)            # (T_sub, 3)
                if sub > 1:
                    recon_xyz_full = np.repeat(recon_xyz_sub, sub, axis=0)[:T_full]
                else:
                    recon_xyz_full = recon_xyz_sub[:T_full]
                # Gripper recon (only when use_gripper_past_head=True).
                recon_grip_bin = None
                rg = res.get("recon_grip")
                gt_g = res.get("gt_grip")
                if rg is not None and gt_g is not None and not np.array_equal(rg, gt_g):
                    # not the GT-fallback path -> there's an actual recon
                    rg = np.asarray(rg, dtype=np.float32)
                    if sub > 1:
                        recon_grip_bin = np.repeat(rg, sub, axis=0)[:T_full]
                    else:
                        recon_grip_bin = rg[:T_full]

                # Rotation recon (only for rot_repr in {'quat','rot6d'}).
                # Pull the orientation block out of the full LSTM action; xyz
                # lives in dims [0:3] and gripper in the last gripper_dim dims.
                recon_orient_full = None
                cad = int(getattr(model, "continuous_action_dim", 3))
                _ROT_REPR_BY_CAD = {3: 'none', 7: 'quat', 9: 'rot6d'}
                rot_repr = _ROT_REPR_BY_CAD.get(cad, 'none')
                if rot_repr in ('quat', 'rot6d') and "recon_action" in res:
                    recon_action_sub = np.asarray(res["recon_action"], dtype=np.float32)  # (T_sub, A)
                    orient_sub = recon_action_sub[:, 3:cad]                                # (T_sub, 4|6)
                    if sub > 1:
                        recon_orient_full = np.repeat(orient_sub, sub, axis=0)[:T_full]
                    else:
                        recon_orient_full = orient_sub[:T_full]

                # Build the 7-dim recon action by overwriting GT channels with recon.
                recon_actions = _build_recon_actions(
                    gt_actions_abs=gt_actions_full, recon_xyz=recon_xyz_full,
                    recon_grip_bin=recon_grip_bin,
                    recon_orient=recon_orient_full, rot_repr=rot_repr)

                # Replay GT, then Recon (env reset to the same init state each time).
                print(f"[env_replay] ep{ep_i} demo={demo_name} T={T_full} -- GT replay ...")
                gt_frames = _replay(env, init_state, model_xml, gt_actions_full,
                                    cam_list, image_size)
                print(f"[env_replay] ep{ep_i} -- Recon replay ...")
                rc_frames = _replay(env, init_state, model_xml, recon_actions,
                                    cam_list, image_size)

                # Stitch + write MP4.
                n_steps = min(*(arr.shape[0] for arr in gt_frames.values()),
                              *(arr.shape[0] for arr in rc_frames.values()))
                panels: List[np.ndarray] = []
                for t in range(n_steps):
                    gt_row = [gt_frames[c][t] for c in cam_list]
                    rc_row = [rc_frames[c][t] for c in cam_list]
                    panel = _stitch_panel(gt_row, rc_row)
                    panel = _draw_labels(panel, cam_list, t=t, T=n_steps)
                    panels.append(panel)
                tag = f"epoch{int(epoch):04d}_" if epoch is not None else ""
                out_path = output_dir / f"{tag}ep{ep_i}_replay.mp4"
                _save_video(panels, out_path, fps=video_fps)
                print(f"[env_replay] saved {out_path}  ({n_steps} frames, {len(cam_list)} cams)")
                written.append(out_path)
    finally:
        try:
            env.close()
        except Exception:                                                                # pragma: no cover
            pass
    return written
