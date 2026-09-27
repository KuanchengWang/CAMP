"""Stage-1 memory pretraining dataset for RMBench (joint-space actions).

Same full-episode loader as :class:`MemoryManipMemoryPretrainDataset`, but the
action is a raw absolute joint vector (RMBench: 14 dims = left arm 6 + left
gripper + right arm 6 + right gripper) rather than ``[pos, rotvec, gripper]``.
Every dimension is treated as a continuous channel reconstructed by the DCT
past head (``pos_dim`` = action width, ``gripper_dim`` = 0); ``rot_repr`` must
be ``'none'``.

Reads the hdf5 written by ``scripts/rmbench/convert_rmbench.py``.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from camp.dataset.memory_manip_memory_pretrain_dataset import (
    MemoryManipMemoryPretrainDataset,
    _resize_frames,
)


class RMBenchMemoryPretrainDataset(MemoryManipMemoryPretrainDataset):
    def __init__(
        self,
        hdf5_path: str,
        obs_shape_meta: Optional[Dict[str, dict]] = None,
        pos_dim: int = 14,
        action_key: str = "actions_abs",
        rot_repr: str = "none",
        gripper_dim: int = 0,
        abs_action_key: Optional[str] = None,
        **kwargs,
    ):
        if rot_repr != "none":
            raise ValueError("RMBench actions are joint vectors; rot_repr must be 'none'")
        if gripper_dim != 0:
            raise ValueError("RMBench grippers are continuous joint values; use gripper_dim=0")
        super().__init__(hdf5_path, obs_shape_meta=obs_shape_meta, rot_repr="none", gripper_dim=0,
                         abs_action_key=abs_action_key or action_key, **kwargs)
        self.pos_dim = int(pos_dim)
        self.action_dim = self.pos_dim           # every dim is continuous

    def _load_episode(self, episode_idx: int) -> Dict[str, np.ndarray]:
        g = self._f()[self.hdf5_group][self.demo_names[episode_idx]]
        obs_arrays: Dict[str, np.ndarray] = {}
        lengths: List[int] = []
        for k in self.rgb_keys:
            H, W = self.obs_shape_meta[k]["shape"][1:3]
            frames = _resize_frames(np.asarray(g["obs"][k][...]), H, W)
            obs_arrays[k] = np.moveaxis(frames, -1, 1).astype(np.float32) / 255.0
            lengths.append(len(obs_arrays[k]))
        for k in self.lowdim_keys:
            obs_arrays[k] = np.asarray(g["obs"][k][...], dtype=np.float32)
            lengths.append(len(obs_arrays[k]))
        action = np.asarray(g[self.abs_action_key][...], dtype=np.float32)[:, : self.pos_dim]
        assert action.shape[-1] == self.pos_dim, (action.shape, self.pos_dim)
        lengths.append(len(action))
        n = int(min(lengths))
        for k in obs_arrays:
            obs_arrays[k] = obs_arrays[k][:n]
        action = action[:n]
        s = self.action_step_subsample
        if s > 1:
            for k in obs_arrays:
                obs_arrays[k] = obs_arrays[k][s - 1::s]
            action = action[s - 1::s]
        out = dict(obs_arrays)
        out["action"] = action
        return out
