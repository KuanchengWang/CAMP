"""LSTM pretraining dataset for harrywang01/Memory-T-Bench (HuggingFace).


    data/action                (N, 2)            float32
    data/img                   (N, 96, 96, 3)    uint8
    data/state                 (N, 2)            float32   (already agent_pos)
    data/language_instruction  (N,)              str
    meta/episode_ends          (E,)              int64

Classes
-------
MemoryTMemoryPretrainDataset
    Single-task full-episode dataset. Returns one episode per ``__getitem__``
    so the trainer can run BPTT through the LSTM. Pair with
    ``collate_fn_lstm_image`` in the DataLoader.

"""
import copy
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import zarr

from diffusion_policy.common.normalize_util import get_image_range_normalizer
from diffusion_policy.common.sampler import (
    downsample_mask,
    get_val_mask,
)
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer


# ---------------------------------------------------------------------------
# HF filename for each Memory-T-Bench task
# ---------------------------------------------------------------------------
_TASK_HF_FILES: Dict[str, str] = {
    "multi_goals":   "multi-goals/data.zarr.zip",
    "find_track":  "find-track/data.zarr.zip",
    "swap_shuffle": "swap-shuffle/data.zarr.zip",
    "swap_direct":  "swap-direct/data.zarr.zip",
}


def _open_zarr(zarr_path: str) -> zarr.hierarchy.Group:
    if zarr_path.endswith(".zarr.zip") or zarr_path.endswith(".zip"):
        store = zarr.ZipStore(zarr_path, mode="r")
    else:
        store = zarr.DirectoryStore(zarr_path)
    return zarr.open(store, mode="r")


def _resolve_zarr_path(
    zarr_path: Optional[str],
    hf_repo_id: Optional[str],
    hf_filename: Optional[str],
) -> str:
    if zarr_path is not None:
        return str(zarr_path)
    if hf_repo_id is None or hf_filename is None:
        raise ValueError("Provide zarr_path or both hf_repo_id + hf_filename")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(
        repo_id=hf_repo_id,
        filename=hf_filename,
        repo_type="dataset",
    )


# ===========================================================================
# Single-task LSTM pretraining dataset
# ===========================================================================

class MemoryTMemoryPretrainDataset(BaseImageDataset):
    """Full-episode dataset for LSTM pretraining on a single Memory-T-Bench task.

    ``__len__`` is the number of training episodes. ``__getitem__`` returns
    ``{image, agent_pos, action}`` for one full (optionally subsampled) episode.
    Pair with ``collate_fn_lstm_image`` in your DataLoader.

    Parameters
    ----------
    zarr_path:
        Local ``*.zarr.zip`` / ``*.zarr`` path. Mutually exclusive with
        ``hf_repo_id`` + ``hf_filename``.
    hf_repo_id, hf_filename:
        HuggingFace dataset repo + filename inside it; downloaded on first use.
    seed, val_ratio, max_train_episodes:
        Standard split / downsample knobs.
    action_step_subsample:
        Stride applied to the episode tensors (image, agent_pos, action). The
        LAST step of each window is kept so the kept timesteps line up with DP
        decision points (obs seen AFTER executing the chunk).
    """

    def __init__(
        self,
        zarr_path: Optional[str] = None,
        seed: int = 42,
        val_ratio: float = 0.0,
        max_train_episodes: Optional[int] = None,
        action_step_subsample: int = 1,
        hf_repo_id: Optional[str] = None,
        hf_filename: Optional[str] = None,
    ):
        super().__init__()

        # EAGERLY load arrays into memory — zarr.ZipStore is not safe across
        # DataLoader workers (forked workers share the ZipFile handle and
        # concurrent reads corrupt the decompression stream → BadZipFile).
        # This matches ReplayBuffer.copy_from_path() in the old per-task
        # datasets and makes per-worker slicing fork-safe.
        zarr_path = _resolve_zarr_path(zarr_path, hf_repo_id, hf_filename)
        if zarr_path.endswith(".zarr.zip") or zarr_path.endswith(".zip"):
            store = zarr.ZipStore(zarr_path, mode="r")
        else:
            store = zarr.DirectoryStore(zarr_path)
        try:
            root = zarr.open(store, mode="r")
            self._img    = np.asarray(root["data/img"])     # (N, H, W, 3) uint8
            self._state  = np.asarray(root["data/state"])[:, :2]  # agent_pos = first two state columns
            self._action = np.asarray(root["data/action"])  # (N, 2) float32
            episode_ends: np.ndarray = (
                root["meta/episode_ends"][:].astype(np.int64))
        finally:
            if hasattr(store, "close"):
                store.close()

        n_episodes = len(episode_ends)

        val_mask = get_val_mask(
            n_episodes=n_episodes, val_ratio=val_ratio, seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask, max_n=max_train_episodes, seed=seed)

        self.episode_ends = episode_ends
        self.train_mask = train_mask
        self.val_mask = val_mask
        self.episode_indices = np.where(train_mask)[0]
        self.action_step_subsample = int(action_step_subsample)

        # Pre-compute per-episode (start, end) for fast slicing
        starts = np.zeros(n_episodes, dtype=np.int64)
        starts[1:] = episode_ends[:-1]
        self._episode_starts = starts

    # --------------------------------------------------------------- public --
    def get_validation_dataset(self) -> "MemoryTMemoryPretrainDataset":
        val_set = copy.copy(self)
        val_set.episode_indices = np.where(self.val_mask)[0]
        val_set.train_mask = self.val_mask
        val_set.val_mask = self.train_mask
        return val_set

    def get_normalizer(self, mode: str = "limits", **kwargs) -> LinearNormalizer:
        data = {
            "action":    self._action[:].astype(np.float32),
            "agent_pos": self._state[:].astype(np.float32),
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        normalizer["image"] = get_image_range_normalizer()
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self._action[:].astype(np.float32))

    def __len__(self) -> int:
        return len(self.episode_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        episode_idx = int(self.episode_indices[idx])
        start = int(self._episode_starts[episode_idx])
        end = int(self.episode_ends[episode_idx])

        # (T, H, W, 3) uint8 → (T, 3, H, W) float32 in [0, 1]
        image = (
            np.moveaxis(self._img[start:end], -1, 1).astype(np.float32) / 255.0
        )
        agent_pos = self._state[start:end].astype(np.float32)
        action = self._action[start:end].astype(np.float32)

        s = self.action_step_subsample
        if s > 1:
            image = image[s - 1::s]
            agent_pos = agent_pos[s - 1::s]
            action = action[s - 1::s]

        return {
            "image":     torch.from_numpy(image),
            "agent_pos": torch.from_numpy(agent_pos),
            "action":    torch.from_numpy(action),
        }


# ===========================================================================
# Collate function (variable-length episodes → padded batch)
# ===========================================================================

def collate_fn_lstm_image(
    batch: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Pad variable-length vision episodes into a uniform batch.

    Returns
    -------
    image:     (B, T_max, 3, 96, 96) float32
    agent_pos: (B, T_max, 2)         float32
    action:    (B, T_max, 2)         float32
    mask:      (B, T_max)            bool   — True where data is real
    lengths:   (B,)                  long   — actual episode length per sample
    """
    max_length = max(s["image"].shape[0] for s in batch)
    B = len(batch)

    img_shape = batch[0]["image"].shape[1:]            # (3, H, W)
    agent_dim = batch[0]["agent_pos"].shape[1]
    action_dim = batch[0]["action"].shape[1]

    image_pad = torch.zeros(B, max_length, *img_shape, dtype=torch.float32)
    agent_pad = torch.zeros(B, max_length, agent_dim, dtype=torch.float32)
    action_pad = torch.zeros(B, max_length, action_dim, dtype=torch.float32)
    mask = torch.zeros(B, max_length, dtype=torch.bool)
    lengths = torch.zeros(B, dtype=torch.long)

    for i, s in enumerate(batch):
        T = s["image"].shape[0]
        lengths[i] = T
        image_pad[i, :T] = s["image"]
        agent_pad[i, :T] = s["agent_pos"]
        action_pad[i, :T] = s["action"]
        mask[i, :T] = True

    return {
        "image":     image_pad,
        "agent_pos": agent_pad,
        "action":    action_pad,
        "mask":      mask,
        "lengths":   lengths,
    }
