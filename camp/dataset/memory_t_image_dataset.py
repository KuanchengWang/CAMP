"""Dataset adaptors for harrywang01/Memory-T-Bench (HuggingFace).

Each task ships as a single ``data.zarr.zip`` with the layout::

    data/action                (N, 2)           float32
    data/img                   (N, 96, 96, 3)   uint8
    data/state                 (N, 2)            float32
    data/language_instruction  (N,)              str
    meta/episode_ends          (E,)              int64

Classes
-------
MemoryTImageDataset
    Single-task dataset. Accepts a local ``*.zarr.zip`` / ``*.zarr`` path or
    auto-downloads from HuggingFace via ``hf_repo_id`` + ``hf_filename``.

"""
import copy
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import zarr

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.normalize_util import get_image_range_normalizer
from diffusion_policy.common.sampler import (
    create_indices,
    get_val_mask,
    downsample_mask,
)
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer


class MemoryTImageDataset(BaseImageDataset):
    def __init__(
        self,
        zarr_path: Optional[str] = None,
        horizon: int = 1,
        pad_before: int = 0,
        pad_after: int = 0,
        seed: int = 42,
        val_ratio: float = 0.0,
        max_train_episodes: Optional[int] = None,
        hf_repo_id: Optional[str] = None,
        hf_filename: Optional[str] = None,
        include_task: bool = True,
    ):
        super().__init__()
        # When ``False`` (vanilla DP path) the per-step language instruction
        # is dropped so the workspace's ``dict_apply(... .to(device))`` call
        # does not see a list of strings. Keep ``True`` for pi05.
        self.include_task = bool(include_task)

        # ---- resolve data path --------------------------------------------------
        if zarr_path is None:
            if hf_repo_id is None or hf_filename is None:
                raise ValueError(
                    "Provide zarr_path or both hf_repo_id + hf_filename"
                )
            from huggingface_hub import hf_hub_download
            zarr_path = hf_hub_download(
                repo_id=hf_repo_id,
                filename=hf_filename,
                repo_type="dataset",
            )

        zarr_path = str(zarr_path)

        # ---- open zarr store and EAGERLY load arrays into memory ---------------
        # Critical: zarr.ZipStore is NOT safe across DataLoader workers — workers
        # inherit the same ZipFile handle on fork and concurrent reads corrupt
        # the decompression stream (BadZipFile). Loading into numpy at
        # construction time matches what ReplayBuffer.copy_from_path() does in
        # the old per-task datasets and makes all subsequent slicing fork-safe.
        if zarr_path.endswith(".zarr.zip") or zarr_path.endswith(".zip"):
            store = zarr.ZipStore(zarr_path, mode="r")
        else:
            store = zarr.DirectoryStore(zarr_path)
        try:
            root = zarr.open(store, mode="r")
            self._img    = np.asarray(root["data/img"])     # (N, H, W, 3) uint8
            self._state  = np.asarray(root["data/state"])[:, :2]  # agent_pos = first two state columns
            self._action = np.asarray(root["data/action"])  # (N, 2) float32
            # The HF release stores a per-step language instruction; demos
            # collected with scripts/memory_t_bench/collect_*.py do not have one.
            if "language_instruction" in root["data"]:
                self._instructions: List[str] = (
                    root["data/language_instruction"][:].tolist())
            else:
                self._instructions = [""] * int(self._action.shape[0])
            episode_ends: np.ndarray = (
                root["meta/episode_ends"][:].astype(np.int64))
        finally:
            # Don't hold a file descriptor that workers would inherit.
            if hasattr(store, "close"):
                store.close()

        n_episodes = len(episode_ends)

        # ---- train / val split --------------------------------------------------
        val_mask   = get_val_mask(n_episodes=n_episodes, val_ratio=val_ratio, seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(mask=train_mask, max_n=max_train_episodes, seed=seed)

        indices = create_indices(
            episode_ends=episode_ends,
            sequence_length=horizon,
            episode_mask=train_mask,
            pad_before=pad_before,
            pad_after=pad_after,
        )

        self.episode_ends = episode_ends
        self.train_mask   = train_mask
        self.indices      = indices   # (M, 4): [buf_start, buf_end, samp_start, samp_end]
        self.horizon      = horizon
        self.pad_before   = pad_before
        self.pad_after    = pad_after

    # ----------------------------------------------------------------- sampling --
    def _make_sample(self, indices_row: np.ndarray) -> Dict:
        buf_start, buf_end, samp_start, samp_end = (int(x) for x in indices_row)
        T = self.horizon

        # allocate padded buffers
        img_buf   = np.zeros((T, 96, 96, 3), dtype=np.uint8)
        state_buf = np.zeros((T, 2),          dtype=np.float32)
        act_buf   = np.zeros((T, 2),          dtype=np.float32)

        img_v   = self._img  [buf_start:buf_end].astype(np.uint8)
        state_v = self._state[buf_start:buf_end].astype(np.float32)
        act_v   = self._action[buf_start:buf_end].astype(np.float32)

        # pad before: repeat first valid frame
        if samp_start > 0:
            img_buf  [:samp_start] = img_v  [0]
            state_buf[:samp_start] = state_v[0]
            act_buf  [:samp_start] = act_v  [0]

        img_buf  [samp_start:samp_end] = img_v
        state_buf[samp_start:samp_end] = state_v
        act_buf  [samp_start:samp_end] = act_v

        # pad after: repeat last valid frame
        if samp_end < T:
            img_buf  [samp_end:] = img_v  [-1]
            state_buf[samp_end:] = state_v[-1]
            act_buf  [samp_end:] = act_v  [-1]

        # instruction from the last valid observation step
        instr = self._instructions[buf_end - 1]

        return {"img": img_buf, "state": state_buf, "action": act_buf, "task": instr}

    # ------------------------------------------------------------------- public --
    def get_validation_dataset(self) -> "MemoryTImageDataset":
        val_set = copy.copy(self)
        val_mask = ~self.train_mask
        val_set.indices = create_indices(
            episode_ends=self.episode_ends,
            sequence_length=self.horizon,
            episode_mask=val_mask,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
        )
        val_set.train_mask = val_mask
        return val_set

    def get_normalizer(self, mode: str = "limits", **kwargs) -> LinearNormalizer:
        data = {
            "action":    self._action[:].astype(np.float32),
            "agent_pos": self._state [:].astype(np.float32),
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        normalizer["image"] = get_image_range_normalizer()
        return normalizer

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self._make_sample(self.indices[idx])
        task   = sample.pop("task")

        # (T, H, W, 3) uint8 → (T, 3, H, W) float32 in [0, 1]
        img = np.moveaxis(sample["img"], -1, 1).astype(np.float32) / 255.0

        out = {
            "obs": {
                "image":     torch.from_numpy(img),
                "agent_pos": torch.from_numpy(sample["state"]),
            },
            "action": torch.from_numpy(sample["action"]),
        }
        if self.include_task:
            out["task"] = task
        return out


# ---------------------------------------------------------------------------
# HF filename for each Memory-T-Bench task. The harrywang01/Memory-T-Bench HF
# dataset repo stores each task as ``<task>/data.zarr.zip`` (verified via
# ``HfApi().list_repo_files``).
# ---------------------------------------------------------------------------
_TASK_HF_FILES = {
    "multi_goals":   "multi-goals/data.zarr.zip",
    "find_track":  "find-track/data.zarr.zip",
    "swap_shuffle": "swap-shuffle/data.zarr.zip",
    "swap_direct":  "swap-direct/data.zarr.zip",
}
