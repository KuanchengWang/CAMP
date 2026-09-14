"""
Generalizable vision-LSTM dataset for 3D robosuite/robomimic-style tasks
— works for UncoverBlock, FruitSwap, InsertPeg, ButtonLightbulb, FindSoda,
OpenDoors, LegoStacking, … any task whose demos are stored as a
robomimic-style hdf5 with the same structure.

Reads the hdf5 directly (no zarr conversion). Each demo group
``<hdf5_group>/<demo>`` must contain:
  * ``obs/<key>`` for every key in ``obs_shape_meta`` — RGB keys (``type=='rgb'``)
    are 4-D uint8 ``(T, H0, W0, 3)`` frames (resized to the declared H×W; an
    alert is printed if H0×W0 differs) and low_dim keys are ``(T, Dk)`` float
    arrays;
  * ``<abs_action_key>`` — a ``(T, 7)`` *absolute* action
    ``[goal_pos(3), goal_rotvec_axisangle(3), gripper(1)]`` (the verified
    ``actions_abs`` field; run the delta→absolute converter first if your hdf5
    only has the delta ``actions``).

Returns *full episodes* of ``{<obs key>: (T', ...), 'action': (T', D)}`` where
``action`` is the absolute action with the orientation channel set by
``rot_repr`` and the gripper kept as the raw ±1 command:
    'none'  -> [goal_pos(3),            gripper(1)]   (D=4)
    'quat'  -> [goal_pos(3), quat(4),   gripper(1)]   (D=8)  — sign-canonicalised
                                                              xyzw quaternion
                                                              (continuous along
                                                              the trajectory)
    'rot6d' -> [goal_pos(3), rot6d(6),  gripper(1)]   (D=10) — Zhou-et-al. 6-D
Use :func:`collate_fn_lstm_obs_dict` as the DataLoader collate fn.

The vanilla-DP robomimic image observation — and the default obs set here — is
two cameras (``agentview_image``, ``robot0_eye_in_hand_image``) plus the low-dim
proprio ``robot0_eef_pos(3)`` / ``robot0_eef_quat(4)`` / ``robot0_gripper_qpos(2)``;
all of ``image_{uncover,fruitswap,insertpeg,buttonlightbulb}.hdf5`` carry these
under ``obs/`` plus ``actions_abs``.

Recommended ``past_chunk_H`` (p95 episode length, ``action_step_subsample=1`` —
divide by N for subsample N): see :data:`ROBOMIMIC_3D_TASK_HINTS`.

Notes
-----
* h5py.File handles are not picklable, so the file is opened lazily per
  DataLoader worker on first ``__getitem__``.
* Robomimic-converted hdf5s embed MuJoCo model XMLs that may need a newer MuJoCo
  than the repo pins, but that only affects ``reset_from_xml_string`` — reading
  the obs/action arrays via h5py is unaffected.
"""
import copy
import os
from typing import Dict, List, Optional

import numpy as np
import torch

from diffusion_policy.common.sampler import get_val_mask, downsample_mask
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.common.normalize_util import get_image_range_normalizer


# Default obs set = the vanilla-DP robomimic image observation
# (two cameras + eef pose + gripper finger positions).
DEFAULT_OBS_SHAPE_META: Dict[str, dict] = {
    'agentview_image':          {'shape': [3, 96, 96], 'type': 'rgb'},
    'robot0_eye_in_hand_image': {'shape': [3, 96, 96], 'type': 'rgb'},
    'robot0_eef_pos':           {'shape': [3], 'type': 'low_dim'},
    'robot0_eef_quat':          {'shape': [4], 'type': 'low_dim'},
    'robot0_gripper_qpos':      {'shape': [2], 'type': 'low_dim'},
}

# Suggested past_chunk_H per task (p95 episode length over 100 demos,
# action_step_subsample=1; round up / divide by N for subsample N).
ROBOMIMIC_3D_TASK_HINTS: Dict[str, Dict[str, int]] = {
    'uncover':         {'past_chunk_H': 704},   # p95≈687, max 1021
    'fruitswap':       {'past_chunk_H': 736},   # p95≈709, max 909
    'insertpeg':       {'past_chunk_H': 768},   # p95≈750, max 946
    'buttonlightbulb': {'past_chunk_H': 384},   # p95≈353, max 408
}

ROT_REPRS = ('none', 'quat', 'rot6d')
_ROT_WIDTH = {'none': 0, 'quat': 4, 'rot6d': 6}


def rot_repr_action_dim(rot_repr: str, gripper_dim: int = 1) -> int:
    """Total action width for a given orientation representation: 3 (goal_pos)
    + orientation channel + gripper_dim."""
    if rot_repr not in ROT_REPRS:
        raise ValueError(f"rot_repr must be one of {ROT_REPRS}, got {rot_repr!r}")
    return 3 + _ROT_WIDTH[rot_repr] + int(gripper_dim)


def split_obs_keys(obs_shape_meta: Dict[str, dict]):
    """Return (rgb_keys, lowdim_keys) preserving insertion order."""
    rgb, low = [], []
    for k, v in obs_shape_meta.items():
        (rgb if v.get('type', 'low_dim') == 'rgb' else low).append(k)
    return rgb, low


def _canonicalize_quat_traj(quat_xyzw: np.ndarray) -> np.ndarray:
    """Make a (T, 4) xyzw quaternion trajectory sign-continuous (no antipodal
    flips between consecutive steps) with a deterministic global sign (w[0] >= 0)."""
    q = np.array(quat_xyzw, dtype=np.float64, copy=True)
    for t in range(1, len(q)):
        if float(np.dot(q[t], q[t - 1])) < 0.0:
            q[t] = -q[t]
    if len(q) and q[0, 3] < 0.0:   # xyzw -> index 3 is w
        q = -q
    return q.astype(np.float32)


def _orientation_from_rotvec(rotvec: np.ndarray, rot_repr: str) -> np.ndarray:
    """(T, 3) absolute axis-angle -> (T, W) orientation channel (W = 0 / 4 / 6)."""
    rotvec = np.asarray(rotvec, dtype=np.float64)
    if rot_repr == 'none':
        return np.zeros((len(rotvec), 0), dtype=np.float32)
    if rot_repr == 'quat':
        from scipy.spatial.transform import Rotation
        q = Rotation.from_rotvec(rotvec).as_quat()        # (T, 4) xyzw
        return _canonicalize_quat_traj(q)
    if rot_repr == 'rot6d':
        from diffusion_policy.model.common.rotation_transformer import RotationTransformer
        tf = RotationTransformer(from_rep='axis_angle', to_rep='rotation_6d')
        return np.asarray(tf.forward(rotvec.astype(np.float32)), dtype=np.float32)
    raise ValueError(f"rot_repr must be one of {ROT_REPRS}, got {rot_repr!r}")


def _resize_frames(frames: np.ndarray, h: int, w: int) -> np.ndarray:
    """(T, H0, W0, 3) uint8 -> (T, h, w, 3) uint8, area-interpolated."""
    if frames.shape[1] == h and frames.shape[2] == w:
        return frames
    import cv2
    return np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames], axis=0)


def _decode_demo_names(arr) -> List[str]:
    out = []
    for x in np.asarray(arr).reshape(-1):
        out.append(x.decode() if isinstance(x, (bytes, bytearray, np.bytes_)) else str(x))
    return out


class MemoryManipMemoryPretrainDataset(BaseImageDataset):
    """Full-episode vision-LSTM dataset over a robomimic-style 3D-task hdf5.

    Args:
        hdf5_path:             path to the robomimic-style hdf5.
        obs_shape_meta:        ``{key: {'shape': [...], 'type': 'rgb'|'low_dim'}}``
                               for the observation; defaults to
                               :data:`DEFAULT_OBS_SHAPE_META` (the vanilla-DP set).
                               RGB keys are loaded from ``obs/<key>`` and resized
                               to their declared H×W; low_dim keys from ``obs/<key>``.
        hdf5_group:            top-level group holding the demos (default 'data').
        episode_keys:          optional list of demo names to restrict to (e.g.
                               ['demo_1', 'demo_2', ...]); None = all demos in
                               ``hdf5_group``.
        split_source:          'seed' (default) -> reproducible random episode-
                               level split using ``seed``/``val_ratio``; or
                               'hdf5_mask' -> use the hdf5's own
                               ``mask/train`` & ``mask/valid`` (demo-name) arrays.
        seed, val_ratio:       used when ``split_source == 'seed'``.
        max_train_episodes:    optional cap on the number of train episodes.
        action_step_subsample: take every s-th step (>=1) to match DP's
                               ``n_action_steps``. Absolute actions stay valid
                               under subsampling (each is an independent goal).
        rot_repr:              orientation channel of the action — 'none' / 'quat'
                               / 'rot6d' (see module docstring). Default 'none'.
        gripper_dim:           number of trailing gripper dims (default 1; only
                               used to report ``action_dim``).
        abs_action_key:        hdf5 dataset name holding the absolute action
                               ``[pos(3), rotvec(3), grip(1)]``. Default 'actions_abs'.
    """

    def __init__(
        self,
        hdf5_path: str,
        obs_shape_meta: Optional[Dict[str, dict]] = None,
        hdf5_group: str = 'data',
        episode_keys: Optional[List[str]] = None,
        split_source: str = 'seed',
        seed: int = 42,
        val_ratio: float = 0.0,
        max_train_episodes: Optional[int] = None,
        action_step_subsample: int = 1,
        rot_repr: str = 'none',
        gripper_dim: int = 1,
        abs_action_key: str = 'actions_abs',
    ):
        super().__init__()
        import h5py

        if rot_repr not in ROT_REPRS:
            raise ValueError(f"rot_repr must be one of {ROT_REPRS}, got {rot_repr!r}")
        if split_source not in ('seed', 'hdf5_mask'):
            raise ValueError(f"split_source must be 'seed' or 'hdf5_mask', got {split_source!r}")
        self.hdf5_path = str(hdf5_path)
        self.hdf5_group = hdf5_group
        self.obs_shape_meta = copy.deepcopy(obs_shape_meta) if obs_shape_meta else copy.deepcopy(DEFAULT_OBS_SHAPE_META)
        self.rgb_keys, self.lowdim_keys = split_obs_keys(self.obs_shape_meta)
        self.rot_repr = rot_repr
        self.gripper_dim = int(gripper_dim)
        self.action_dim = rot_repr_action_dim(rot_repr, self.gripper_dim)
        self.abs_action_key = abs_action_key
        self.action_step_subsample = int(action_step_subsample)
        self._file = None  # opened lazily per worker

        with h5py.File(self.hdf5_path, 'r') as f:
            g = f[self.hdf5_group]
            all_demos = sorted(g.keys(), key=lambda k: int(k.split('_')[-1]) if k.split('_')[-1].isdigit() else 0)
            if episode_keys is not None:
                missing = [d for d in episode_keys if d not in all_demos]
                if missing:
                    raise KeyError(f"episode_keys not found in {self.hdf5_path}: {missing[:5]}")
                self.demo_names = [d for d in all_demos if d in set(episode_keys)]
            else:
                self.demo_names = all_demos
            n_episodes = len(self.demo_names)
            if n_episodes == 0:
                raise ValueError(f"no demos found under '{self.hdf5_group}/' in {self.hdf5_path}")
            d0 = g[self.demo_names[0]]
            for k in self.rgb_keys + self.lowdim_keys:
                if k not in d0['obs']:
                    raise KeyError(f"obs key '{k}' not found in {self.hdf5_path} (have: {list(d0['obs'].keys())})")
            if self.abs_action_key not in d0:
                raise KeyError(
                    f"'{self.abs_action_key}' not found in demos of {self.hdf5_path}. "
                    "Run the delta->absolute converter first.")
            # resize alert
            for k in self.rgb_keys:
                cfg_h, cfg_w = int(self.obs_shape_meta[k]['shape'][1]), int(self.obs_shape_meta[k]['shape'][2])
                raw_h, raw_w = int(d0['obs'][k].shape[1]), int(d0['obs'][k].shape[2])
                if (raw_h, raw_w) != (cfg_h, cfg_w):
                    print(
                        f"[MemoryManipMemoryPretrainDataset] NOTE: obs '{k}' in {os.path.basename(self.hdf5_path)} "
                        f"is stored at {raw_h}x{raw_w} but the config requests {cfg_h}x{cfg_w} — "
                        f"resizing every frame automatically (cv2.INTER_AREA). "
                        f"Camera intrinsics scale by {cfg_h}/{raw_h}={cfg_h / raw_h:.4f} if you project actions onto the resized frame."
                    )
            # train/val split
            if split_source == 'hdf5_mask':
                if 'mask' not in f or 'train' not in f['mask'] or 'valid' not in f['mask']:
                    raise KeyError(f"split_source='hdf5_mask' but {self.hdf5_path} has no mask/train + mask/valid")
                train_set = set(_decode_demo_names(f['mask']['train'][...])) & set(self.demo_names)
                val_set = set(_decode_demo_names(f['mask']['valid'][...])) & set(self.demo_names)
                train_mask = np.array([d in train_set for d in self.demo_names], dtype=bool)
                val_mask = np.array([d in val_set for d in self.demo_names], dtype=bool)
            else:
                val_mask = get_val_mask(n_episodes=n_episodes, val_ratio=val_ratio, seed=seed)
                train_mask = ~val_mask

        if split_source != 'hdf5_mask':
            train_mask = downsample_mask(mask=train_mask, max_n=max_train_episodes, seed=seed)
        elif max_train_episodes is not None:
            train_mask = downsample_mask(mask=train_mask, max_n=max_train_episodes, seed=seed)

        self.train_mask = train_mask
        self.val_mask = val_mask
        self.episode_indices = np.where(train_mask)[0]
        self._normalizer_cache = None

    # ------------------------------------------------------------------
    def _f(self):
        if self._file is None:
            import h5py
            self._file = h5py.File(self.hdf5_path, 'r')
        return self._file

    def _load_episode(self, episode_idx: int) -> Dict[str, np.ndarray]:
        """Load (and subsample) one episode: {<obs key>: (T', ...), 'action': (T', D)}.
        Subsampling happens before the orientation conversion so the quaternion
        sign-canonicalisation is done on the trajectory the model actually sees."""
        g = self._f()[self.hdf5_group][self.demo_names[episode_idx]]
        obs_arrays: Dict[str, np.ndarray] = {}
        lengths = []
        for k in self.rgb_keys:
            H, W = self.obs_shape_meta[k]['shape'][1:3]
            frames = _resize_frames(np.asarray(g['obs'][k][...]), H, W)        # (T, H, W, 3) uint8
            obs_arrays[k] = np.moveaxis(frames, -1, 1).astype(np.float32) / 255.0  # (T, 3, H, W) in [0,1]
            lengths.append(len(obs_arrays[k]))
        for k in self.lowdim_keys:
            obs_arrays[k] = np.asarray(g['obs'][k][...], dtype=np.float32)     # (T, Dk)
            lengths.append(len(obs_arrays[k]))
        abs_act = np.asarray(g[self.abs_action_key][...], dtype=np.float32)    # (T, 7)
        assert abs_act.shape[-1] == 7, \
            f"expected '{self.abs_action_key}' of width 7 (pos3+rotvec3+grip1), got {abs_act.shape}"
        lengths.append(len(abs_act))

        n = int(min(lengths))
        for k in obs_arrays:
            obs_arrays[k] = obs_arrays[k][:n]
        abs_act = abs_act[:n]
        s = self.action_step_subsample
        if s > 1:
            for k in obs_arrays:
                obs_arrays[k] = obs_arrays[k][s - 1::s]
            abs_act = abs_act[s - 1::s]

        goal_pos = abs_act[:, 0:3]
        orient = _orientation_from_rotvec(abs_act[:, 3:6], self.rot_repr)      # (T', 0|4|6)
        gripper = abs_act[:, 6:7]
        action = np.concatenate([goal_pos, orient, gripper], axis=-1).astype(np.float32)  # (T', action_dim)
        assert action.shape[-1] == self.action_dim, (action.shape, self.action_dim)

        out = dict(obs_arrays)
        out['action'] = action
        return out

    # ------------------------------------------------------------------
    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.episode_indices = np.where(self.val_mask)[0]
        val_set.train_mask = self.val_mask
        val_set.val_mask = self.train_mask
        val_set._file = None
        val_set._normalizer_cache = None
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        """Normalizer aligned with DP: action + each low_dim obs key -> limits;
        each rgb obs key -> [0,1] range normalizer. Fits on train episodes (cached)."""
        if self._normalizer_cache is None:
            acc: Dict[str, List[np.ndarray]] = {'action': []}
            for k in self.lowdim_keys:
                acc[k] = []
            for episode_idx in self.episode_indices:
                ep = self._load_episode(int(episode_idx))
                acc['action'].append(ep['action'])
                for k in self.lowdim_keys:
                    acc[k].append(ep[k])
            self._normalizer_cache = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
        normalizer = LinearNormalizer()
        normalizer.fit(data=self._normalizer_cache, last_n_dims=1, mode=mode, **kwargs)
        for k in self.rgb_keys:
            normalizer[k] = get_image_range_normalizer()
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        acts = [self._load_episode(int(i))['action'] for i in self.episode_indices]
        return torch.from_numpy(np.concatenate(acts, axis=0))

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.episode_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep = self._load_episode(int(self.episode_indices[idx]))
        return {k: torch.from_numpy(v) for k, v in ep.items()}

    # h5py handles don't pickle — drop them when the dataset is sent to workers.
    def __getstate__(self):
        state = self.__dict__.copy()
        state['_file'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._file = None


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------

def collate_fn_lstm_obs_dict(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Pad a list of full-episode samples (each a dict of (T, ...) tensors,
    including 'action') to the longest episode in the batch.

    Returns the same keys, each shaped (B, T_max, ...), plus
        mask    : (B, T_max) bool
        lengths : (B,) long
    """
    B = len(batch)
    keys = list(batch[0].keys())
    lengths = torch.tensor([s[keys[0]].shape[0] for s in batch], dtype=torch.long)
    T_max = int(lengths.max())
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        rest = batch[0][k].shape[1:]
        dtype = batch[0][k].dtype
        buf = torch.zeros(B, T_max, *rest, dtype=dtype)
        for i, s in enumerate(batch):
            T = s[k].shape[0]
            buf[i, :T] = s[k]
        out[k] = buf
    mask = torch.zeros(B, T_max, dtype=torch.bool)
    for i, L in enumerate(lengths):
        mask[i, :L] = True
    out['mask'] = mask
    out['lengths'] = lengths
    return out


# Back-compat alias (some callers import this name).
collate_fn_lstm_image = collate_fn_lstm_obs_dict
