"""LSTM+DP joint-training dataset for harrywang01/Memory-T-Bench (HuggingFace).

Replaces ``camp_memory_image_chunked_latent_dataset.py`` (frozen LSTM)
and ``camp_memory_image_finetune_dataset.py`` (finetunable LSTM) with
a single class that mirrors the HF-based access pattern of
``MemoryTImageDataset``.

Operating modes
---------------
``mode='frozen'`` — the LSTM stays frozen forever.
    Per-step hidden states are pre-computed from the pretrained LSTM and
    cached on CPU. ``__getitem__`` returns a DP-compatible chunk plus the
    matching ``lstm_hidden`` slice. Consumed by
    ``CAMPImagePolicy``.

``mode='finetune'`` — the LSTM core is finetuned with DP losses live.
    Only the **frozen visual encoder** is run at dataset-build time; per-episode
    obs features (and LSTM-normalized actions) are cached on CPU. The policy
    runs the LSTM core forward live during training using the cached features.
    ``__getitem__`` returns a DP-compatible chunk plus the full episode's
    ``episode_obs_features`` / ``episode_action_norm`` / ``chunk_start_idx`` /
    ``episode_len``. Consumed by
    ``CAMPImageFinetunePolicy`` — and the
    ``finetune_image_collate_fn`` static method must be wired into the
    DataLoader to handle variable-length episode tensors.

Memory layout (HF zarr, all 5 tasks share this schema)::

    data/action                (N, 2)            float32
    data/img                   (N, 96, 96, 3)    uint8
    data/state                 (N, 2)            float32   (already agent_pos)
    data/language_instruction  (N,)              str
    meta/episode_ends          (E,)              int64
"""
import copy
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import zarr

from diffusion_policy.common.normalize_util import get_image_range_normalizer
from diffusion_policy.common.sampler import (
    create_indices,
    downsample_mask,
    get_val_mask,
)
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer


# ---------------------------------------------------------------------------
# Same task table as the pretraining dataset — kept in sync
# ---------------------------------------------------------------------------
_TASK_HF_FILES: Dict[str, str] = {
    "multi_goals":   "multi-goals/data.zarr.zip",
    "find_track":  "find-track/data.zarr.zip",
    "swap_shuffle": "swap-shuffle/data.zarr.zip",
    "swap_direct":  "swap-direct/data.zarr.zip",
}


def _open_zarr(zarr_path: str):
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


def _load_torch(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# ===========================================================================
# Collate — only needed for mode='finetune' (variable-length episode features)
# ===========================================================================

def finetune_image_collate_fn(
    batch: List[Dict],
) -> Dict[str, torch.Tensor]:
    """Pad ``episode_obs_features`` / ``episode_action_norm`` to max length.

    Fixed-shape chunk tensors (obs, action) are stacked directly. Variable-
    length per-episode tensors are zero-padded.
    """
    B = len(batch)

    obs_images = torch.stack([b["obs"]["image"] for b in batch])
    obs_agent_pos = torch.stack([b["obs"]["agent_pos"] for b in batch])
    actions = torch.stack([b["action"] for b in batch])
    chunk_start_idx = torch.tensor(
        [b["chunk_start_idx"] for b in batch], dtype=torch.long)
    episode_len = torch.tensor(
        [b["episode_len"] for b in batch], dtype=torch.long)

    max_len = int(episode_len.max().item())
    feat_dim = batch[0]["episode_obs_features"].shape[-1]
    action_dim = batch[0]["episode_action_norm"].shape[-1]

    episode_obs_features = torch.zeros(
        B, max_len, feat_dim,
        dtype=batch[0]["episode_obs_features"].dtype)
    episode_action_norm = torch.zeros(
        B, max_len, action_dim,
        dtype=batch[0]["episode_action_norm"].dtype)

    for i, b in enumerate(batch):
        L = b["episode_obs_features"].shape[0]
        episode_obs_features[i, :L] = b["episode_obs_features"]
        episode_action_norm[i, :L] = b["episode_action_norm"]

    return {
        "obs": {
            "image":     obs_images,        # (B, H, 3, 96, 96)
            "agent_pos": obs_agent_pos,     # (B, H, 2)
        },
        "action":               actions,                    # (B, H, 2)
        "episode_obs_features": episode_obs_features,       # (B, T_max, feat_dim)
        "episode_action_norm":  episode_action_norm,        # (B, T_max, 2)
        "chunk_start_idx":      chunk_start_idx,            # (B,)
        "episode_len":          episode_len,                # (B,)
    }


# ===========================================================================
# Single-task LSTM+DP dataset
# ===========================================================================

class MemoryTCAMPImageDataset(BaseImageDataset):
    """Chunked DP dataset that pre-uses a pretrained vision LSTM.

    See module docstring for the two operating modes.

    Parameters
    ----------
    zarr_path | (hf_repo_id + hf_filename):
        Single-task data source — same convention as
        ``MemoryTImageDataset``.
    horizon, pad_before, pad_after:
        Chunk geometry consumed by ``create_indices``.
    seed, val_ratio, max_train_episodes:
        Standard split / downsample knobs.
    lstm_checkpoint_path:
        Pretrained ``CAMPMemoryImage`` checkpoint (.pt).
    lstm_normalizer_path:
        LSTM normalizer .pt file. Defaults to
        ``<checkpoint_dir>/normalizer.pt``.
    mode:
        ``'frozen'`` → cache hidden states; ``'finetune'`` → cache obs features.
    action_step_subsample:
        For ``mode='frozen'``: stride for the LSTM forward pass (default 4).
        For ``mode='finetune'``: read from the checkpoint args by default; pass
        a value here only to override.
    lstm_latent_type:
        Only ``'hidden'`` is supported (matches existing policies).
    device:
        Device used for the one-time pre-encoding pass.
    """

    SUPPORTED_MODES = ("frozen", "finetune")

    def __init__(
        self,
        zarr_path: Optional[str] = None,
        horizon: int = 8,
        pad_before: int = 0,
        pad_after: int = 3,
        seed: int = 42,
        val_ratio: float = 0.02,
        max_train_episodes: Optional[int] = None,
        lstm_checkpoint_path: Optional[str] = None,
        lstm_normalizer_path: Optional[str] = None,
        mode: str = "frozen",
        action_step_subsample: Optional[int] = None,
        lstm_latent_type: str = "hidden",
        device: str = "cuda:0",
        hf_repo_id: Optional[str] = None,
        hf_filename: Optional[str] = None,
    ):
        super().__init__()

        if mode not in self.SUPPORTED_MODES:
            raise ValueError(
                f"mode must be one of {self.SUPPORTED_MODES}, got {mode!r}")
        if lstm_checkpoint_path is None:
            raise ValueError("lstm_checkpoint_path is required")
        if lstm_latent_type != "hidden":
            raise ValueError(
                f"Unsupported lstm_latent_type={lstm_latent_type!r}; "
                "only 'hidden' is supported.")

        # ---- Open zarr and EAGERLY load arrays into memory --------------
        # zarr.ZipStore is not safe across DataLoader workers (forked workers
        # share the same ZipFile handle and concurrent reads corrupt the
        # decompression stream → BadZipFile). Loading into numpy at construction
        # time matches what ReplayBuffer.copy_from_path() does in the old
        # per-task datasets and makes all subsequent slicing fork-safe.
        zarr_path = _resolve_zarr_path(zarr_path, hf_repo_id, hf_filename)
        if zarr_path.endswith(".zarr.zip") or zarr_path.endswith(".zip"):
            store = zarr.ZipStore(zarr_path, mode="r")
        else:
            store = zarr.DirectoryStore(zarr_path)
        try:
            root = zarr.open(store, mode="r")
            self._img    = np.asarray(root["data/img"])
            self._state  = np.asarray(root["data/state"])[:, :2]  # agent_pos = first two state columns
            self._action = np.asarray(root["data/action"])
            episode_ends: np.ndarray = (
                root["meta/episode_ends"][:].astype(np.int64))
        finally:
            if hasattr(store, "close"):
                store.close()

        n_episodes = len(episode_ends)

        # ---- Train / val split -----------------------------------------
        val_mask = get_val_mask(
            n_episodes=n_episodes, val_ratio=val_ratio, seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask, max_n=max_train_episodes, seed=seed)

        self.episode_ends = episode_ends
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.mode = mode
        self._lstm_latent_type = lstm_latent_type

        # Only finetune mode emits variable-length episode tensors that need
        # padding; the frozen-mode chunks are fixed-shape and use the default
        # PyTorch collate. ``self.collate_fn = None`` causes
        # ``getattr(ds, "collate_fn", None)`` in the workspace to fall back to
        # the default collate.
        self.collate_fn = (
            finetune_image_collate_fn if mode == "finetune" else None)

        # Episode start offsets for fast lookup
        ep_starts = np.zeros(n_episodes, dtype=np.int64)
        ep_starts[1:] = episode_ends[:-1]
        self._episode_starts = ep_starts

        # Per-step → episode index mapping (analogous to ReplayBuffer.get_episode_idxs)
        self._episode_idxs = self._build_episode_idxs(episode_ends)

        # ---- Load pretrained vision LSTM -------------------------------
        from camp.model.memory.camp_memory_image import (
            CAMPMemoryImage,
        )

        ckpt_path = Path(lstm_checkpoint_path)
        assert ckpt_path.exists(), f"Checkpoint not found: {ckpt_path}"
        print(f"Loading pretrained CAMPMemoryImage from: {ckpt_path}")

        ckpt = _load_torch(ckpt_path)
        ckpt_args = ckpt.get("args", {})

        shape_meta = ckpt.get("shape_meta", {
            "obs": {
                "image":     {"shape": [3, 96, 96], "type": "rgb"},
                "agent_pos": {"shape": [2],          "type": "low_dim"},
            },
            "action": {"shape": [2]},
        })
        crop_shape = tuple(ckpt_args.get("crop_shape", [76, 76]))
        past_chunk_H = ckpt_args.get(
            "past_chunk_H", ckpt_args.get("chunk_H", 16))

        # Resolve action_step_subsample. The frozen pre-compute path needs to
        # match exactly the stride the LSTM was trained at, so we default to
        # the checkpoint value. Caller can override to keep parity with the
        # previous frozen-only dataset that hardwired 4.
        ckpt_subsample = int(ckpt_args.get("action_step_subsample", 1))
        if action_step_subsample is None:
            self.action_step_subsample = ckpt_subsample
        else:
            self.action_step_subsample = int(action_step_subsample)

        lstm_model = CAMPMemoryImage(
            shape_meta=shape_meta,
            action_dim=int(ckpt_args.get("action_dim", 2)),
            hidden_size=int(ckpt_args.get("hidden_size", 256)),
            num_layers=int(ckpt_args.get("num_layers", 2)),
            dropout=float(ckpt_args.get("dropout", 0.1)),
            chunk_H=int(ckpt_args.get("chunk_H", 16)),
            use_obs_head=False,
            use_future_head=bool(ckpt_args.get("use_future_head", True)),
            num_future_modes=int(ckpt_args.get("num_future_modes", 1)),
            future_abstraction=ckpt_args.get("future_abstraction", "raw"),
            future_n_bases=int(ckpt_args.get("future_n_bases", 32)),
            use_past_head=bool(ckpt_args.get("use_past_head", True)),
            past_chunk_H=past_chunk_H,
            past_abstraction=ckpt_args.get("past_abstraction", "raw"),
            past_n_bases=int(ckpt_args.get("past_n_bases", 32)),
            use_vq=bool(ckpt_args.get("use_vq", False)),
            vq_n_codes=int(ckpt_args.get("vq_n_codes", 512)),
            vq_commitment_weight=float(
                ckpt_args.get("vq_commitment_weight", 0.25)),
            crop_shape=crop_shape,
            obs_encoder_group_norm=bool(
                ckpt_args.get("obs_encoder_group_norm", True)),
            eval_fixed_crop=True,
            # In finetune mode the encoder is the only thing we run here; we
            # always freeze it for the pre-compute pass regardless.
            freeze_encoder=(mode == "finetune"),
        )
        lstm_model.load_state_dict(ckpt["model_state"])
        lstm_model.eval()
        for p in lstm_model.parameters():
            p.requires_grad_(False)

        inner = lstm_model.lstm
        self.lstm_hidden_size = int(inner.hidden_size)
        self.lstm_latent_dim = self.lstm_hidden_size  # alias for back-compat
        self.obs_feature_dim = int(lstm_model.obs_feature_dim)
        print(
            f"  hidden_size={self.lstm_hidden_size}, "
            f"obs_feature_dim={self.obs_feature_dim}, "
            f"action_step_subsample={self.action_step_subsample}, "
            f"mode={mode}"
        )

        # ---- LSTM normalizer -------------------------------------------
        norm_path = (
            Path(lstm_normalizer_path) if lstm_normalizer_path
            else ckpt_path.parent / "normalizer.pt"
        )
        if not norm_path.exists():
            raise FileNotFoundError(
                f"LSTM normalizer not found at {norm_path}. "
                "Provide lstm_normalizer_path explicitly.")
        lstm_normalizer = _load_torch(norm_path)
        print(f"  Loaded LSTM normalizer from: {norm_path}")
        self._lstm_normalizer = lstm_normalizer

        # ---- Move encoder to device & pre-compute ----------------------
        dev = (
            torch.device(device)
            if torch.cuda.is_available() and "cuda" in device
            else torch.device("cpu")
        )
        lstm_model = lstm_model.to(dev)
        print(f"  Moved LSTM to {dev}")

        # Caches keyed by absolute episode index (i.e. into the zarr).
        # Frozen: hidden_states_cache[ep] = (T_raw, hidden_size)
        # Finetune: obs_feature_cache[ep] = (T_sub, obs_feat_dim)
        #           action_norm_cache[ep] = (T_sub, action_dim)
        self.hidden_states_cache: Dict[int, torch.Tensor] = {}
        self._obs_feature_cache: Dict[int, torch.Tensor] = {}
        self._action_norm_cache: Dict[int, torch.Tensor] = {}

        print(
            f"Pre-computing {'hidden states' if mode == 'frozen' else 'obs features'} "
            f"for {n_episodes} episodes..."
        )
        if mode == "frozen":
            self._precompute_hidden_states(lstm_model, lstm_normalizer, dev)
        else:
            self._precompute_obs_features(lstm_model, lstm_normalizer, dev)

        del lstm_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("Released LSTM model from memory")

        # ---- Chunk indices (raw resolution) ----------------------------
        self.indices = create_indices(
            episode_ends=episode_ends,
            sequence_length=horizon,
            episode_mask=train_mask,
            pad_before=pad_before,
            pad_after=pad_after,
        )

    # ------------------------------------------------------------------
    # Builders
    # ------------------------------------------------------------------

    @staticmethod
    def _build_episode_idxs(episode_ends: np.ndarray) -> np.ndarray:
        """Return (N_total,) int64 array mapping buffer step → episode idx."""
        n_total = int(episode_ends[-1])
        result = np.zeros(n_total, dtype=np.int64)
        prev = 0
        for ep_i, end in enumerate(episode_ends.tolist()):
            result[prev:end] = ep_i
            prev = end
        return result

    @staticmethod
    def _normalize_seq(normalizer, x: torch.Tensor, key: str, device):
        B, T, D = x.shape
        flat = x.reshape(B * T, D).unsqueeze(1)
        norm = normalizer[key].to(device)
        out = norm.normalize(flat)
        return out.squeeze(1).reshape(B, T, D)

    def _episode_arrays(self, ep_idx: int):
        start = int(self._episode_starts[ep_idx])
        end = int(self.episode_ends[ep_idx])
        image_raw = (
            np.moveaxis(self._img[start:end], -1, 1).astype(np.float32) / 255.0
        )
        agent_pos_raw = self._state[start:end].astype(np.float32)
        action_raw = self._action[start:end].astype(np.float32)
        return image_raw, agent_pos_raw, action_raw

    # ------------------------------------------------------------------
    # Pre-compute: frozen mode → hidden states (un-subsampled to raw rate)
    # ------------------------------------------------------------------

    def _precompute_hidden_states(self, lstm_model, normalizer, device):
        lstm_model.eval()
        n_total = len(self.episode_ends)
        s = self.action_step_subsample

        for ep_idx in range(n_total):
            image_raw, agent_pos_raw, action_raw = self._episode_arrays(ep_idx)
            T_raw = len(image_raw)

            # Subsample so the LSTM sees the same temporal grid as during pretraining
            if s > 1:
                image_sub = image_raw[s - 1::s]
                agent_pos_sub = agent_pos_raw[s - 1::s]
                action_sub = action_raw[s - 1::s]
            else:
                image_sub = image_raw
                agent_pos_sub = agent_pos_raw
                action_sub = action_raw
            T_sub = len(image_sub)

            image_t = torch.from_numpy(image_sub).unsqueeze(0).to(device)
            agent_t = torch.from_numpy(agent_pos_sub).unsqueeze(0).to(device)
            action_t = torch.from_numpy(action_sub).unsqueeze(0).to(device)

            agent_norm = self._normalize_seq(normalizer, agent_t, "agent_pos", device)
            action_norm = self._normalize_seq(normalizer, action_t, "action", device)

            lengths = torch.tensor([T_sub])
            with torch.no_grad():
                lstm_output, _ = lstm_model.extract_hidden_states(
                    image_t, agent_norm, action_norm, lengths=lengths,
                )
                h_sub = lstm_output.squeeze(0).cpu()  # (T_sub, hidden)

            # Un-subsample: each h_sub[i] populates raw indices [i*s, i*s+s).
            # The trailing window (raw_end > T_raw) is naturally clipped.
            if s > 1:
                h_raw = torch.zeros(T_raw, h_sub.shape[-1], dtype=h_sub.dtype)
                for i in range(T_sub):
                    raw_start = i * s
                    raw_end = min(raw_start + s, T_raw)
                    h_raw[raw_start:raw_end] = h_sub[i]
            else:
                h_raw = h_sub

            self.hidden_states_cache[ep_idx] = h_raw

            if (ep_idx + 1) % 20 == 0:
                print(f"  Processed {ep_idx + 1}/{n_total} episodes")

        print(f"Finished pre-computing hidden states for {n_total} episodes")

    # ------------------------------------------------------------------
    # Pre-compute: finetune mode → obs features at the LSTM's temporal grid
    # ------------------------------------------------------------------

    def _precompute_obs_features(self, lstm_model, normalizer, device):
        lstm_model.eval()
        n_total = len(self.episode_ends)
        s = self.action_step_subsample

        for ep_idx in range(n_total):
            image_raw, agent_pos_raw, action_raw = self._episode_arrays(ep_idx)

            # Match the temporal grid the LSTM expects. The previous finetune
            # dataset used ``[::s]`` (first step of each window) — keep that.
            if s > 1:
                image_sub = image_raw[::s]
                agent_pos_sub = agent_pos_raw[::s]
                action_sub = action_raw[::s]
            else:
                image_sub = image_raw
                agent_pos_sub = agent_pos_raw
                action_sub = action_raw

            image_t = torch.from_numpy(image_sub).unsqueeze(0).to(device)
            agent_t = torch.from_numpy(agent_pos_sub).unsqueeze(0).to(device)
            action_t = torch.from_numpy(action_sub).unsqueeze(0).to(device)

            agent_norm = self._normalize_seq(normalizer, agent_t, "agent_pos", device)
            action_norm = self._normalize_seq(normalizer, action_t, "action", device)

            with torch.no_grad():
                obs_features = lstm_model.encode_obs(image_t, agent_norm)

            self._obs_feature_cache[ep_idx] = obs_features.squeeze(0).cpu()
            self._action_norm_cache[ep_idx] = action_norm.squeeze(0).cpu()

            if (ep_idx + 1) % 20 == 0:
                print(f"  Encoded {ep_idx + 1}/{n_total} episodes")

        print(f"Finished pre-encoding {n_total} episodes")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_validation_dataset(self) -> "MemoryTCAMPImageDataset":
        val_mask = ~self.train_mask
        val_set = copy.copy(self)
        val_set.train_mask = val_mask
        val_set.indices = create_indices(
            episode_ends=self.episode_ends,
            sequence_length=self.horizon,
            episode_mask=val_mask,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
        )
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
        return len(self.indices)

    # ------------------------------------------------------------------
    # __getitem__ helpers
    # ------------------------------------------------------------------

    def _build_chunk(self, indices_row: np.ndarray):
        """Sample a (horizon,) chunk of (image, agent_pos, action), padded."""
        buf_start, buf_end, samp_start, samp_end = (int(x) for x in indices_row)
        T = self.horizon

        image_full = (
            np.moveaxis(self._img[buf_start:buf_end], -1, 1).astype(np.float32)
            / 255.0
        )
        state_full = self._state[buf_start:buf_end].astype(np.float32)
        action_full = self._action[buf_start:buf_end].astype(np.float32)

        image_buf = np.zeros((T,) + image_full.shape[1:], dtype=image_full.dtype)
        state_buf = np.zeros((T,) + state_full.shape[1:], dtype=state_full.dtype)
        act_buf = np.zeros((T,) + action_full.shape[1:], dtype=action_full.dtype)

        if samp_start > 0:
            image_buf[:samp_start] = image_full[0]
            state_buf[:samp_start] = state_full[0]
            act_buf[:samp_start] = action_full[0]
        image_buf[samp_start:samp_end] = image_full
        state_buf[samp_start:samp_end] = state_full
        act_buf[samp_start:samp_end] = action_full
        if samp_end < T:
            image_buf[samp_end:] = image_full[-1]
            state_buf[samp_end:] = state_full[-1]
            act_buf[samp_end:] = action_full[-1]

        return image_buf, state_buf, act_buf, buf_start, buf_end, samp_start, samp_end

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        (image_buf, state_buf, act_buf,
         buf_start, buf_end, samp_start, samp_end) = self._build_chunk(self.indices[idx])

        chunk = {
            "obs": {
                "image":     torch.from_numpy(image_buf),    # (H, 3, 96, 96)
                "agent_pos": torch.from_numpy(state_buf),    # (H, 2)
            },
            "action": torch.from_numpy(act_buf),             # (H, 2)
        }

        ep_idx = int(self._episode_idxs[buf_start])
        ep_start = int(self._episode_starts[ep_idx])

        if self.mode == "frozen":
            local_start = buf_start - ep_start
            local_end = buf_end - ep_start  # exclusive

            h_ep = self.hidden_states_cache[ep_idx]  # (T_ep, hidden)
            h_buf = h_ep[local_start:local_end]

            # Replicate the (sample_start, sample_end) padding of SequenceSampler
            if samp_start > 0:
                pad_front = h_buf[:1].expand(samp_start, -1)
                h_seq = torch.cat([pad_front, h_buf], dim=0)
            else:
                h_seq = h_buf
            total_len = self.horizon
            if h_seq.shape[0] < total_len:
                n_pad = total_len - h_seq.shape[0]
                pad_back = h_seq[-1:].expand(n_pad, -1)
                h_seq = torch.cat([h_seq, pad_back], dim=0)

            chunk["lstm_hidden"] = h_seq                     # (H, hidden_size)
            return chunk

        # finetune mode
        chunk_start_idx = (buf_start - ep_start) // self.action_step_subsample
        ep_obs_feat = self._obs_feature_cache[ep_idx]        # (T_sub, feat)
        ep_act_norm = self._action_norm_cache[ep_idx]        # (T_sub, 2)

        chunk.update({
            "episode_obs_features": ep_obs_feat,
            "episode_action_norm":  ep_act_norm,
            "chunk_start_idx":      chunk_start_idx,
            "episode_len":          int(ep_obs_feat.shape[0]),
        })
        return chunk
