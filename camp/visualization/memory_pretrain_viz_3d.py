"""
Qualitative visualization for the 3D-workspace LSTM pretraining
(``CAMPMemoryImage3D``).

For a handful of held-out validation episodes we render:

  (a) **Matplotlib 3D plot** of the GT vs reconstructed end-effector ``xyz``
      trajectory, viewed from four angles (oblique / top-down / front / right),
      with gripper open/closed encoded as marker color. This view is
      ground-truth: it requires no env, no MuJoCo, and is always available.

  (b) **Robosuite multi-camera render** (optional): for each requested camera
      (training-view + frontview + sideview + birdview by default), we spin up
      a fresh raw robosuite env reconstructed from the hdf5's ``env_args``, take
      one off-screen render, and project both trajectories from world coords
      onto the rendered image plane using
      ``robosuite.utils.camera_utils.project_points_from_world_to_camera``. This
      is best-effort — when the env can't be built (unknown env_name, MuJoCo
      load failure, ...) we log a warning and fall back to (a) only.

The point of the side views is to verify that the LSTM's reconstructed
trajectory is aligned to the ground truth **in 3D**, not just in the 2D
training-view projection where two very different 3D paths can overlap.

All outputs are returned as ``(name -> np.uint8 (H,W,3))`` images. The
workspace wraps them in ``wandb.Image`` / writes to TensorBoard.
"""
from __future__ import annotations

import io
import json
import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# --- gripper / dim helpers --------------------------------------------------

# The action layout the dataset emits is always
#   [goal_pos(3), <orientation 0|4|6>, gripper(gripper_dim)]
# so xyz lives at the first three continuous dims regardless of rot_repr.
_XYZ_DIMS = (0, 1, 2)


def _normalize_per_key(normalizer, x: torch.Tensor, key: str) -> torch.Tensor:
    """Mirror of the workspace's ``_normalize_batch``: flatten (B,T,D)->(B*T,1,D),
    run the LP normalizer, and bounce back to the input's device. Required
    because ``LinearNormalizer.normalize`` returns whatever device its internal
    parameters live on (CPU by default), so a naive call breaks for CUDA input."""
    orig_shape = x.shape
    if x.dim() == 3:
        B, T, D = orig_shape
        flat = x.reshape(B * T, D).unsqueeze(1)
    elif x.dim() == 2:
        D = orig_shape[-1]
        flat = x.unsqueeze(1)
    else:
        raise ValueError(f"unexpected shape for normalize: {tuple(orig_shape)}")
    out = normalizer[key].normalize(flat).squeeze(1)
    return out.reshape(*orig_shape).to(x.device)


def _denormalize_per_key(normalizer, x: torch.Tensor, key: str) -> torch.Tensor:
    """Inverse of :func:`_normalize_per_key`."""
    orig_shape = x.shape
    if x.dim() == 3:
        B, T, D = orig_shape
        flat = x.reshape(B * T, D).unsqueeze(1)
    elif x.dim() == 2:
        D = orig_shape[-1]
        flat = x.unsqueeze(1)
    else:
        raise ValueError(f"unexpected shape for unnormalize: {tuple(orig_shape)}")
    out = normalizer[key].unnormalize(flat).squeeze(1)
    return out.reshape(*orig_shape).to(x.device)


def _gather_episode_predictions(
    model,
    sample: Dict[str, torch.Tensor],
    normalizer,
    device: str,
) -> Dict[str, np.ndarray]:
    """Run the model on a single full episode and pull out GT vs reconstructed
    xyz trajectory and binary gripper sequence.

    Returns:
        gt_xyz       : (T, 3)
        recon_xyz    : (T, 3)
        gt_grip      : (T,) in {0, 1}
        recon_grip   : (T,) in {0, 1}
        recon_grip_p : (T,) sigmoid(logit) probability of "closed"
    """
    # Build the batched inputs (B=1).
    batch = {k: v.unsqueeze(0).to(device) for k, v in sample.items() if torch.is_tensor(v)}
    T = int(batch['action'].shape[1])
    lengths = torch.tensor([T], dtype=torch.long)

    # Mirror the workspace's obs/action normalization path so the model sees
    # the same inputs as during training (the recon target lives in the
    # normalised action space; we denormalise at the end).
    nobs: Dict[str, torch.Tensor] = {}
    for k in model.rgb_keys:
        nobs[k] = batch[k]
    for k in model.lowdim_keys:
        nobs[k] = _normalize_per_key(normalizer, batch[k], k)
    action_norm = _normalize_per_key(normalizer, batch['action'], 'action')

    model.eval()
    with torch.no_grad():
        out = model(nobs, action_norm, lengths=lengths)

    # past_pred_cont @ t = T-1 covers a_{T-2} (k=0) ... a_{T-1-past_chunk_H} (k=last)
    # — i.e. the model's reconstruction of the whole past at the last valid step.
    # We want the past trajectory in forward time order, so we reverse the k axis
    # and align it to a_0 ... a_{T-2}.
    Dc = model.continuous_action_dim
    past_chunk_H = model.past_chunk_H
    last_t = T - 1
    past_cont_pred = out['past_pred_cont'][0, last_t]                          # (pH, Dc)
    past_grip_pred = out['past_pred_grip']
    past_grip_pred = past_grip_pred[0, last_t] if past_grip_pred is not None else None  # (pH, Dg)

    # Reverse k -> forward time, clip to T-1 valid past slots.
    valid_k = min(T - 1, past_chunk_H)
    cont_fwd = past_cont_pred[:valid_k].flip(0)                                 # (T-1, Dc)
    if past_grip_pred is not None:
        grip_fwd = past_grip_pred[:valid_k].flip(0)                             # (T-1, Dg)
    else:
        grip_fwd = None

    # Pad recon back to length T with the GT first step (the model never had
    # a chance to reconstruct a_0 — at t=0 it hasn't seen anything yet).
    Dg = model.gripper_dim
    recon_cont_full = torch.zeros(T, Dc, device=device, dtype=cont_fwd.dtype)
    recon_cont_full[1:1 + valid_k] = cont_fwd
    recon_cont_full[0] = action_norm[0, 0, :Dc]
    if valid_k + 1 < T:                                                         # any tail beyond pH
        recon_cont_full[1 + valid_k:] = action_norm[0, 1 + valid_k:T, :Dc]

    if grip_fwd is not None:
        recon_grip_logits = torch.zeros(T, Dg, device=device, dtype=grip_fwd.dtype)
        recon_grip_logits[1:1 + valid_k] = grip_fwd
        # Slots without a recon get GT (in the same logit-ish space) so that the
        # padded positions don't pollute the visual:
        #   GT action gripper is {-1, +1} in real coords / {-1, +1} normalised;
        #   plug those in as "large-magnitude" logits to read the right side of
        #   sigmoid. The user's BCE target is built from `>0`, matching this.
        gt_grip_norm = action_norm[0, :, Dc:Dc + Dg]
        recon_grip_logits[0] = 6.0 * (gt_grip_norm[0] > 0).float() - 3.0
        if valid_k + 1 < T:
            recon_grip_logits[1 + valid_k:] = 6.0 * (gt_grip_norm[1 + valid_k:T] > 0).float() - 3.0
        recon_grip_prob = torch.sigmoid(recon_grip_logits[:, 0])               # (T,) — first gripper dim
        recon_grip_bin = (recon_grip_prob > 0.5).float()
    else:
        recon_grip_prob = None
        recon_grip_bin = None

    # Denormalise to world coords (action layout: [pos(3), orient, grip]).
    action_input_full = torch.zeros(T, Dc + Dg, device=device, dtype=action_norm.dtype)
    action_input_full[..., :Dc] = recon_cont_full
    action_input_full[..., Dc:] = action_norm[0, :, Dc:]
    recon_action = _denormalize_per_key(normalizer, action_input_full, 'action')  # (T, action_dim)
    gt_action = _denormalize_per_key(normalizer, action_norm[0], 'action')        # (T, action_dim)

    out_d = {
        'gt_xyz':       gt_action[:, list(_XYZ_DIMS)].detach().cpu().numpy(),
        'recon_xyz':    recon_action[:, list(_XYZ_DIMS)].detach().cpu().numpy(),
        'gt_grip':      (gt_action[:, Dc] > 0).float().detach().cpu().numpy(),  # {0,1}, "closed"
        # Full denormalised recon/gt action in the LSTM's rot_repr layout
        # ([pos(3), orient(0|4|6), grip(gripper_dim)]). Callers that want the
        # LSTM-predicted rotation use these directly.
        'recon_action': recon_action.detach().cpu().numpy(),
        'gt_action':    gt_action.detach().cpu().numpy(),
    }
    if recon_grip_bin is not None:
        out_d['recon_grip']   = recon_grip_bin.detach().cpu().numpy()
        out_d['recon_grip_p'] = recon_grip_prob.detach().cpu().numpy()
    else:
        out_d['recon_grip']   = out_d['gt_grip'].copy()
        out_d['recon_grip_p'] = out_d['gt_grip'].copy()
    return out_d


# --- matplotlib 3D plot -----------------------------------------------------

def _figure_to_uint8(fig) -> np.ndarray:
    fig.canvas.draw()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight')
    buf.seek(0)
    import PIL.Image as Image
    img = np.array(Image.open(buf).convert('RGB'))
    return img


def render_matplotlib_3d(
    gt_xyz: np.ndarray,
    recon_xyz: np.ndarray,
    gt_grip: np.ndarray,
    recon_grip: np.ndarray,
    *,
    title: str = '',
) -> np.ndarray:
    """4-view 3D plot of GT (green) vs reconstructed (orange) xyz trajectory.

    Gripper is encoded as marker size + edgecolor:
        closed (1) -> larger filled marker with black edge
        open   (0) -> smaller filled marker, no edge.

    Returns: (H, W, 3) uint8.
    """
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3D projection)

    views = [
        ('oblique', 30, -60),
        ('top',     90, -90),
        ('front',    0, -90),
        ('right',    0,   0),
    ]

    fig = plt.figure(figsize=(11, 9))
    for i, (name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(2, 2, i + 1, projection='3d')
        ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], gt_xyz[:, 2],
                color='tab:green', linewidth=1.0, alpha=0.7, label='GT')
        ax.plot(recon_xyz[:, 0], recon_xyz[:, 1], recon_xyz[:, 2],
                color='tab:orange', linewidth=1.0, alpha=0.7, label='Recon')

        # Gripper markers: closed = filled black-edge, open = small dot.
        for xyz, grip, color in (
            (gt_xyz,    gt_grip,    'tab:green'),
            (recon_xyz, recon_grip, 'tab:orange'),
        ):
            closed = grip > 0.5
            opened = ~closed
            if opened.any():
                ax.scatter(xyz[opened, 0], xyz[opened, 1], xyz[opened, 2],
                           s=4, c=color, alpha=0.5, depthshade=False)
            if closed.any():
                ax.scatter(xyz[closed, 0], xyz[closed, 1], xyz[closed, 2],
                           s=18, c=color, edgecolors='black', linewidths=0.5,
                           alpha=0.9, depthshade=False)

        ax.view_init(elev=elev, azim=azim)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel('x', fontsize=7); ax.set_ylabel('y', fontsize=7); ax.set_zlabel('z', fontsize=7)
        ax.tick_params(labelsize=6)
        if i == 0:
            ax.legend(fontsize=8, loc='upper left')
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    img = _figure_to_uint8(fig)
    plt.close(fig)
    return img


# --- robosuite multi-camera projection --------------------------------------

def _read_env_args(hdf5_path: str) -> Optional[dict]:
    try:
        import h5py
        with h5py.File(hdf5_path, 'r') as f:
            if 'env_args' not in f['data'].attrs:
                return None
            return json.loads(f['data'].attrs['env_args'])
    except Exception as e:                                                       # pragma: no cover - best-effort
        warnings.warn(f"[memory_pretrain_viz] failed to read env_args from {hdf5_path}: {e!r}")
        return None


def _build_render_env(env_name: str, env_kwargs: dict, cameras: Sequence[str], image_size: int):
    """Build a raw robosuite env with the requested cameras for off-screen render."""
    import importlib
    import inspect
    import robosuite
    from robosuite.environments.base import REGISTERED_ENVS
    # Re-use the env-name -> module map maintained by the env_runner.
    from camp.env_runner.memory_manip_image_runner import (
        _POMDP_ENV_MODULES,
    )
    if env_name in _POMDP_ENV_MODULES:
        importlib.import_module(_POMDP_ENV_MODULES[env_name])

    if env_name not in REGISTERED_ENVS:
        raise KeyError(
            f"robosuite env {env_name!r} is not registered; known memory_manip_bench "
            f"envs are {sorted(_POMDP_ENV_MODULES)}. If this is a new task, add a "
            f"mapping to _POMDP_ENV_MODULES in memory_manip_image_runner.py."
        )
    kwargs = dict(env_kwargs)
    kwargs['has_renderer'] = False
    kwargs['has_offscreen_renderer'] = True
    kwargs['use_camera_obs'] = True
    kwargs['hard_reset'] = False
    kwargs['camera_names'] = tuple(cameras)
    kwargs['camera_heights'] = int(image_size)
    kwargs['camera_widths'] = int(image_size)
    kwargs['render_gpu_device_id'] = kwargs.get('render_gpu_device_id', -1)
    # Strip kwargs the env class doesn't accept (robomimic-isms).
    cls = REGISTERED_ENVS[env_name]
    sig = inspect.signature(cls.__init__)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if not has_var_kw:
        accepted = set(sig.parameters) - {'self'}
        kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    import memory_manip_bench  # noqa: F401  (registers the benchmark envs)
    return robosuite.make(env_name, **kwargs)


def render_robosuite_overlay(
    *,
    env,
    cameras: Sequence[str],
    gt_xyz: np.ndarray,
    recon_xyz: np.ndarray,
    gt_grip: np.ndarray,
    recon_grip: np.ndarray,
    image_size: int,
    title: str = '',
) -> Optional[np.ndarray]:
    """Render the scene from each camera; project GT (green) + recon (orange)
    trajectories onto the image plane via robosuite's camera utils.

    Returns a single tiled image (1 row x len(cameras) columns) or ``None`` if
    a camera could not be rendered (e.g. invalid name).
    """
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from robosuite.utils.camera_utils import (
        get_camera_transform_matrix,
        project_points_from_world_to_camera,
    )

    obs = env.reset()                                # fresh scene context

    n = len(cameras)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    sim = env.sim
    for ax, cam_name in zip(axes, cameras):
        img_key = f'{cam_name}_image'
        if img_key not in obs:
            ax.text(0.5, 0.5, f"{cam_name!r}\n(not rendered)",
                    ha='center', va='center', transform=ax.transAxes, fontsize=9)
            ax.set_axis_off()
            continue
        # robosuite renders top-down flipped — flip the image so up is up.
        cam_img = np.flipud(np.asarray(obs[img_key]))
        # Project both trajectories.
        try:
            W2C = get_camera_transform_matrix(
                sim=sim, camera_name=cam_name,
                camera_height=int(image_size), camera_width=int(image_size),
            )
            gt_px = project_points_from_world_to_camera(
                points=gt_xyz, world_to_camera_transform=W2C,
                camera_height=int(image_size), camera_width=int(image_size))
            recon_px = project_points_from_world_to_camera(
                points=recon_xyz, world_to_camera_transform=W2C,
                camera_height=int(image_size), camera_width=int(image_size))
            # robosuite returns (row, col). After the flipud above, row -> H - 1 - row.
            gt_uv    = np.stack([gt_px[:, 1],    image_size - 1 - gt_px[:, 0]], axis=1)
            recon_uv = np.stack([recon_px[:, 1], image_size - 1 - recon_px[:, 0]], axis=1)
        except Exception as e:                                                    # pragma: no cover
            ax.text(0.5, 0.5, f"{cam_name}\nproj failed:\n{e!s}",
                    ha='center', va='center', transform=ax.transAxes, fontsize=8)
            ax.imshow(cam_img); ax.set_axis_off(); continue

        ax.imshow(cam_img)
        ax.plot(gt_uv[:, 0], gt_uv[:, 1], '-', color='tab:green', lw=1.0, alpha=0.8, label='GT')
        ax.plot(recon_uv[:, 0], recon_uv[:, 1], '-', color='tab:orange', lw=1.0, alpha=0.8, label='Recon')
        gt_closed = gt_grip > 0.5
        rc_closed = recon_grip > 0.5
        if gt_closed.any():
            ax.scatter(gt_uv[gt_closed, 0], gt_uv[gt_closed, 1],
                       s=18, c='tab:green', edgecolors='black', linewidths=0.5, alpha=0.9)
        if rc_closed.any():
            ax.scatter(recon_uv[rc_closed, 0], recon_uv[rc_closed, 1],
                       s=18, c='tab:orange', edgecolors='black', linewidths=0.5, alpha=0.9)
        ax.set_title(cam_name, fontsize=9)
        ax.set_axis_off()
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    img = _figure_to_uint8(fig)
    plt.close(fig)
    return img


# --- top-level entry --------------------------------------------------------

def visualize_pretrained_lstm_3d(
    model,
    val_dataset,
    normalizer,
    *,
    device: str = 'cuda',
    n_episodes: int = 2,
    hdf5_path: Optional[str] = None,
    cameras: Sequence[str] = ('agentview', 'frontview', 'sideview', 'birdview'),
    image_size: int = 256,
    use_robosuite_render: bool = True,
    epoch: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """End-to-end qualitative eval. Returns a dict of named uint8 images for
    the workspace to log.

    Args
    ----
    model            : ``CAMPMemoryImage3D`` in eval mode (callers may
                       already have set this — we re-assert it).
    val_dataset      : a ``MemoryManipMemoryPretrainDataset`` (the val split).
    normalizer       : the dataset's fitted LinearNormalizer (action + obs).
    n_episodes       : how many val episodes to render (small — each is heavy).
    hdf5_path        : path to the training hdf5, used only to recover the
                       env_args for the robosuite render. If None, falls back to
                       ``val_dataset.hdf5_path``.
    cameras          : robosuite cameras to render. The training camera (e.g.
                       'agentview' or 'peg_focus_view') is added implicitly if
                       it's not in this list.
    image_size       : H=W for the robosuite render.
    use_robosuite_render : if False, skip the multi-camera projection entirely
                           and only return matplotlib-3D plots.

    Returns
    -------
    images : dict ``name -> (H, W, 3) uint8``. Keys are
        ``ep{i}_3d``                       : matplotlib 3D, always present.
        ``ep{i}_robosuite``                : multi-camera projection, when
                                             ``use_robosuite_render`` and the
                                             env builds successfully.
    """
    images: Dict[str, np.ndarray] = {}

    # ------------ pick episodes -----------------------------------------
    n = min(int(n_episodes), len(val_dataset))
    if n <= 0:
        return images
    ep_idxs = list(range(n))

    # Recover training-view camera so it's always included (best-effort).
    training_cam = None
    if hasattr(val_dataset, 'rgb_keys') and val_dataset.rgb_keys:
        first = val_dataset.rgb_keys[0]
        training_cam = first[:-len('_image')] if first.endswith('_image') else first
    cam_list = list(cameras)
    if training_cam is not None and training_cam not in cam_list:
        cam_list = [training_cam] + cam_list

    # ------------ try to build the robosuite render env once ------------
    render_env = None
    if use_robosuite_render:
        hpath = hdf5_path or getattr(val_dataset, 'hdf5_path', None)
        env_args = _read_env_args(hpath) if hpath else None
        if env_args is not None:
            try:
                render_env = _build_render_env(
                    env_args['env_name'], env_args.get('env_kwargs', {}),
                    cameras=cam_list, image_size=image_size)
            except Exception as e:
                warnings.warn(f"[memory_pretrain_viz] robosuite render disabled: {e!r}")
                render_env = None

    # ------------ per-episode -------------------------------------------
    title_prefix = f"epoch {epoch}" if epoch is not None else ""
    for i, ep_idx in enumerate(ep_idxs):
        sample = val_dataset[ep_idx]
        try:
            res = _gather_episode_predictions(model, sample, normalizer, device)
        except Exception as e:                                                    # pragma: no cover
            warnings.warn(f"[memory_pretrain_viz] forward failed on ep {ep_idx}: {e!r}")
            continue

        title = f"{title_prefix} ep{i} (T={len(res['gt_xyz'])})".strip()
        images[f'ep{i}_3d'] = render_matplotlib_3d(
            res['gt_xyz'], res['recon_xyz'], res['gt_grip'], res['recon_grip'],
            title=title)
        if render_env is not None:
            try:
                img = render_robosuite_overlay(
                    env=render_env, cameras=cam_list,
                    gt_xyz=res['gt_xyz'], recon_xyz=res['recon_xyz'],
                    gt_grip=res['gt_grip'], recon_grip=res['recon_grip'],
                    image_size=image_size, title=title)
                if img is not None:
                    images[f'ep{i}_robosuite'] = img
            except Exception as e:                                                # pragma: no cover
                warnings.warn(f"[memory_pretrain_viz] robosuite overlay failed on ep {ep_idx}: {e!r}")

    # ------------ best-effort teardown ----------------------------------
    if render_env is not None:
        try:
            render_env.close()
        except Exception:                                                         # pragma: no cover
            pass
    return images
