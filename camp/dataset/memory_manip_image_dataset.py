"""
Vanilla-DP image dataset for 3D robosuite/robomimic-style tasks
(UncoverBlock, FruitSwap, InsertPeg, ButtonLightbulb, LegoStacking, …).

This is a thin variant of the upstream
``diffusion_policy.dataset.robomimic_replay_image_dataset.RobomimicReplayImageDataset``
adapted to the hdf5s produced by ``memory_manip_bench`` teleop:

  1. **Reads ``actions_abs``** (the verified absolute action ``[goal_pos(3),
     goal_rotvec_axisangle(3), gripper(1)]``) by default, not the delta
     ``actions`` — so with ``abs_action=True`` + ``rotation_rep='rotation_6d'``
     you get the standard 10-dim action ``[goal_pos(3), rot6d(6), gripper(1)]``
     (same convention as the upstream ``*_image_abs.yaml`` configs).
  2. **Demo names may be 1-indexed** (``demo_1 … demo_N``) — the upstream code
     hard-codes ``demo_0 … demo_{N-1}``; here we just sort whatever keys exist.
  3. **RGB obs are resized** to the size declared in ``shape_meta`` (the
     upstream asserts the hdf5 size already matches). So you can keep the 256×256
     frames in the hdf5 and train at 96×96 (default) by declaring ``[3,96,96]``;
     declare ``[3,256,256]`` to use the native resolution (no resize).
  4. ``max_demos`` — cap the number of demos (handy for quick debug runs;
     disables the on-disk cache when set so a debug cache can't leak into a full
     run).

Everything else (``get_normalizer`` — incl. ``robomimic_abs_action_only_*``
for the action, range/identity for ``*pos``/``*quat``/``*qpos``, image-range for
rgb — ``get_validation_dataset``, ``__getitem__``, the JPEG2000-compressed zarr
ReplayBuffer, ``use_cache``) is inherited unchanged from the upstream class.
"""
import copy
import os
import shutil
import multiprocessing
import concurrent.futures

import numpy as np
import h5py
import zarr
from tqdm import tqdm
from filelock import FileLock

from diffusion_policy.dataset.robomimic_replay_image_dataset import (
    RobomimicReplayImageDataset, _convert_actions, register_codecs)
from diffusion_policy.codecs.imagecodecs_numcodecs import Jpeg2k
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler, get_val_mask
from diffusion_policy.model.common.rotation_transformer import RotationTransformer
from diffusion_policy.dataset.base_dataset import BaseImageDataset

register_codecs()


def _sorted_demo_names(data_group):
    names = list(data_group.keys())
    def _key(n):
        tail = n.rsplit('_', 1)[-1]
        return (0, int(tail)) if tail.isdigit() else (1, n)
    return sorted(names, key=_key)


def _resize_frame(frame, h, w):
    if frame.shape[0] == h and frame.shape[1] == w:
        return frame
    import cv2
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)


def _convert_actions_3d(raw_actions: np.ndarray, abs_action: bool,
                        rotation_transformer) -> np.ndarray:
    """Like upstream ``_convert_actions`` but supports the no-rotation case.

    When ``rotation_transformer is None`` and ``abs_action=True`` we drop the
    3-dim rotation channel entirely and emit ``[goal_pos(3), gripper(1)]`` (dim 4)
    — matching the LSTM-side ``rot_repr='none'`` action layout. The env wrapper
    must then re-inject a default 3-dim axis-angle at rollout time to form the
    7-dim absolute command robosuite needs (see MemoryManipImageWrapper)."""
    if not abs_action:
        return raw_actions
    is_dual_arm = (raw_actions.shape[-1] == 14)
    if is_dual_arm:
        raw_actions = raw_actions.reshape(-1, 2, 7)
    pos     = raw_actions[..., :3]
    rot     = raw_actions[..., 3:6]
    gripper = raw_actions[..., 6:]
    if rotation_transformer is None:
        out = np.concatenate([pos, gripper], axis=-1).astype(np.float32)
    else:
        rot = rotation_transformer.forward(rot)
        out = np.concatenate([pos, rot, gripper], axis=-1).astype(np.float32)
    if is_dual_arm:
        out = out.reshape(-1, out.shape[-1] * 2)
    return out


def _convert_robomimic3d_to_replay(store, shape_meta, dataset_path, abs_action,
                                   rotation_transformer, action_key='actions_abs',
                                   max_demos=None, n_workers=None, max_inflight_tasks=None):
    """Adapted copy of the upstream ``_convert_robomimic_to_replay``: arbitrary
    demo-name ordering, reads ``action_key``, resizes rgb obs to the declared
    shape_meta size."""
    if n_workers is None:
        n_workers = multiprocessing.cpu_count()
    if max_inflight_tasks is None:
        max_inflight_tasks = n_workers * 5

    rgb_keys, lowdim_keys = [], []
    obs_shape_meta = shape_meta['obs']
    for key, attr in obs_shape_meta.items():
        (rgb_keys if attr.get('type', 'low_dim') == 'rgb' else lowdim_keys).append(key)

    root = zarr.group(store)
    data_group = root.require_group('data', overwrite=True)
    meta_group = root.require_group('meta', overwrite=True)

    with h5py.File(dataset_path, 'r') as file:
        demos_grp = file['data']
        demo_names = _sorted_demo_names(demos_grp)
        if max_demos is not None:
            demo_names = demo_names[:int(max_demos)]
        if action_key not in demos_grp[demo_names[0]]:
            if 'actions' in demos_grp[demo_names[0]]:
                print(f"[MemoryManipImageDataset] WARNING: '{action_key}' not in "
                      f"{os.path.basename(dataset_path)}; falling back to 'actions' "
                      "(NOTE: that is the *delta* action — set action_key/abs_action accordingly).")
                action_key = 'actions'
            else:
                raise KeyError(f"neither '{action_key}' nor 'actions' found in {dataset_path}")

        # episode lengths from the action array
        episode_ends, prev = [], 0
        for dn in demo_names:
            n_i = int(demos_grp[dn][action_key].shape[0])
            prev += n_i
            episode_ends.append(prev)
        n_steps = episode_ends[-1]
        episode_starts = [0] + episode_ends[:-1]
        _ = meta_group.array('episode_ends', episode_ends, dtype=np.int64, compressor=None, overwrite=True)

        # ---- low-dim data + action ----
        for key in tqdm(lowdim_keys + ['action'], desc="Loading lowdim data"):
            this_data = []
            for di, dn in enumerate(demo_names):
                demo = demos_grp[dn]
                if key == 'action':
                    a = np.asarray(demo[action_key][:], dtype=np.float32)
                else:
                    a = np.asarray(demo['obs'][key][:], dtype=np.float32)
                # clip to the action length (obs/action may differ by 1 in some dumps)
                a = a[:int(demos_grp[dn][action_key].shape[0])]
                this_data.append(a)
            this_data = np.concatenate(this_data, axis=0)
            if key == 'action':
                this_data = _convert_actions_3d(raw_actions=this_data, abs_action=abs_action,
                                                rotation_transformer=rotation_transformer)
                assert this_data.shape == (n_steps,) + tuple(shape_meta['action']['shape']), \
                    f"action shape {this_data.shape} != expected {(n_steps,) + tuple(shape_meta['action']['shape'])} " \
                    f"— check abs_action/rotation_rep vs shape_meta.action.shape " \
                    f"(rotation_6d -> 10, quaternion -> 8, none -> 4)."
            else:
                assert this_data.shape == (n_steps,) + tuple(shape_meta['obs'][key]['shape']), \
                    f"obs '{key}' shape {this_data.shape} != expected {(n_steps,) + tuple(shape_meta['obs'][key]['shape'])}"
            _ = data_group.array(name=key, data=this_data, shape=this_data.shape,
                                 chunks=this_data.shape, compressor=None, dtype=this_data.dtype)

        # ---- rgb data (JPEG2000-compressed zarr; resized to declared shape) ----
        def img_copy(zarr_arr, zarr_idx, hdf5_arr, hdf5_idx, h, w):
            try:
                frame = np.asarray(hdf5_arr[hdf5_idx])
                zarr_arr[zarr_idx] = _resize_frame(frame, h, w)
                _ = zarr_arr[zarr_idx]  # confirm decodable
                return True
            except Exception:
                return False

        with tqdm(total=n_steps * len(rgb_keys), desc="Loading image data", mininterval=1.0) as pbar:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = set()
                for key in rgb_keys:
                    c, h, w = tuple(shape_meta['obs'][key]['shape'])
                    img_arr = data_group.require_dataset(
                        name=key, shape=(n_steps, h, w, c), chunks=(1, h, w, c),
                        compressor=Jpeg2k(level=50), dtype=np.uint8)
                    for ei, dn in enumerate(demo_names):
                        hdf5_arr = demos_grp[dn]['obs'][key]
                        L = int(demos_grp[dn][action_key].shape[0])
                        for hi in range(L):
                            if len(futures) >= max_inflight_tasks:
                                done, futures = concurrent.futures.wait(
                                    futures, return_when=concurrent.futures.FIRST_COMPLETED)
                                for f in done:
                                    if not f.result():
                                        raise RuntimeError('Failed to encode image!')
                                pbar.update(len(done))
                            futures.add(executor.submit(
                                img_copy, img_arr, episode_starts[ei] + hi, hdf5_arr, hi, h, w))
                done, futures = concurrent.futures.wait(futures)
                for f in done:
                    if not f.result():
                        raise RuntimeError('Failed to encode image!')
                pbar.update(len(done))

    return ReplayBuffer(root)


class MemoryManipImageDataset(RobomimicReplayImageDataset, BaseImageDataset):
    # NOTE: inherits the upstream RobomimicReplayImageDataset implementation but
    # also subclasses camp's BaseImageDataset so the
    # memory-DP workspaces' `isinstance(dataset, BaseImageDataset)` check passes.
    def __init__(self,
            shape_meta: dict,
            dataset_path: str,
            horizon=1,
            pad_before=0,
            pad_after=0,
            n_obs_steps=None,
            abs_action=True,
            rotation_rep='rotation_6d',
            action_key='actions_abs',
            use_legacy_normalizer=False,
            use_cache=False,
            max_demos=None,
            seed=42,
            val_ratio=0.0,
        ):
        # rotation_rep='none' (or null in yaml -> Python None) is a special
        # value: keep only [pos(3), grip(1)] in the trained action (4-dim).
        # The env wrapper re-injects a default axis-angle orientation at
        # rollout time so the raw env still gets 7-dim. Accept both Python
        # None and the case-insensitive string 'none' to be friendly to yaml
        # writers who use either spelling.
        if rotation_rep is None or str(rotation_rep).lower() == 'none':
            rotation_transformer = None
        else:
            rotation_transformer = RotationTransformer(from_rep='axis_angle', to_rep=rotation_rep)

        # one cache file per (action_key, declared rgb size) so different choices don't collide
        rgb_hw = None
        for k, a in shape_meta['obs'].items():
            if a.get('type', 'low_dim') == 'rgb':
                rgb_hw = tuple(a['shape'][1:]); break
        cache_tag = f".dp3d_{action_key}_{rgb_hw[0]}x{rgb_hw[1]}" if rgb_hw else f".dp3d_{action_key}"

        replay_buffer = None
        use_cache = bool(use_cache) and (max_demos is None)
        if use_cache:
            cache_zarr_path = dataset_path + cache_tag + '.zarr.zip'
            with FileLock(cache_zarr_path + '.lock'):
                if not os.path.exists(cache_zarr_path):
                    try:
                        print(f"[MemoryManipImageDataset] building cache {cache_zarr_path} ...")
                        replay_buffer = _convert_robomimic3d_to_replay(
                            store=zarr.MemoryStore(), shape_meta=shape_meta, dataset_path=dataset_path,
                            abs_action=abs_action, rotation_transformer=rotation_transformer,
                            action_key=action_key, max_demos=max_demos)
                        with zarr.ZipStore(cache_zarr_path) as zs:
                            replay_buffer.save_to_store(store=zs)
                    except Exception as e:
                        if os.path.exists(cache_zarr_path):
                            shutil.rmtree(cache_zarr_path, ignore_errors=True)
                        raise e
                else:
                    print(f"[MemoryManipImageDataset] loading cached ReplayBuffer {cache_zarr_path}")
                    with zarr.ZipStore(cache_zarr_path, mode='r') as zs:
                        replay_buffer = ReplayBuffer.copy_from_store(src_store=zs, store=zarr.MemoryStore())
        else:
            replay_buffer = _convert_robomimic3d_to_replay(
                store=zarr.MemoryStore(), shape_meta=shape_meta, dataset_path=dataset_path,
                abs_action=abs_action, rotation_transformer=rotation_transformer,
                action_key=action_key, max_demos=max_demos)

        rgb_keys, lowdim_keys = [], []
        for key, attr in shape_meta['obs'].items():
            (rgb_keys if attr.get('type', 'low_dim') == 'rgb' else lowdim_keys).append(key)

        key_first_k = {}
        if n_obs_steps is not None:
            for key in rgb_keys + lowdim_keys:
                key_first_k[key] = n_obs_steps

        val_mask = get_val_mask(n_episodes=replay_buffer.n_episodes, val_ratio=val_ratio, seed=seed)
        train_mask = ~val_mask
        sampler = SequenceSampler(
            replay_buffer=replay_buffer, sequence_length=horizon,
            pad_before=pad_before, pad_after=pad_after,
            episode_mask=train_mask, key_first_k=key_first_k)

        self.replay_buffer = replay_buffer
        self.sampler = sampler
        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.abs_action = abs_action
        self.n_obs_steps = n_obs_steps
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.use_legacy_normalizer = use_legacy_normalizer
        self.action_key = action_key
