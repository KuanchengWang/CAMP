"""
Dataset for **finetunable** vision-LSTM (3D variant, ``CAMPMemoryImage3D``)
+ Diffusion Policy training on a robomimic-style hdf5
(UncoverBlock / FruitSwap / InsertPeg / ButtonLightbulb / LegoStacking / ...).

3D analogue of ``camp_memory_image_finetune_dataset.py`` (PushT). Key
specialisations:

  * **Reads the hdf5 directly** (via the parent ``MemoryManipImageDataset``)
    for the DP chunk side: rgb+lowdim obs per the DP shape_meta, the 10-dim
    rot6d absolute action.
  * **LSTM has its OWN shape_meta** (saved in the LSTM checkpoint) — typically a
    *subset* of the DP shape_meta (e.g. single camera ``agentview_image`` +
    ``robot0_eef_pos/eef_quat/gripper_qpos``). The dataset reads only those keys
    from the replay buffer when pre-encoding.
  * **LSTM rot_repr-aware action conversion**: the LSTM trains on an action of
    width ``3 + W + gripper_dim`` where W∈{0,4,6} for ``rot_repr ∈ {none, quat,
    rot6d}``; the DP trains on the 10-dim rot6d form. The pre-encoder converts
    the DP rot6d action to the LSTM's rot_repr and normalises with the LSTM's
    normalizer before caching. (``quat`` uses sign-canonicalisation along the
    trajectory, matching ``MemoryManipMemoryPretrainDataset``.)
  * **Subsampling**: the LSTM's ``action_step_subsample`` is read from the
    checkpoint args and applied when pre-encoding (so the LSTM core sees the
    same temporal resolution it was trained on). ``chunk_start_idx`` returned to
    ``__getitem__`` is in the LSTM-subsampled timestep space.

Each training sample provides::

    obs:                    {<DP rgb keys>: (To, 3, H, W), <DP lowdim keys>: (To, D)}
    action:                 (horizon, 10)             — DP chunk (rot6d abs)
    episode_obs_features:   (T_sub, obs_feature_dim)   — pre-encoded LSTM features
    episode_action_norm:    (T_sub, lstm_action_dim)   — LSTM-normalised rot_repr action
    chunk_start_idx:        int                        — episode-rel idx in LSTM-subsampled space
    episode_len:            int                        — len of the LSTM-subsampled episode

Use :func:`MemoryManipCAMPFinetuneDataset.collate_fn` as the DataLoader
collate fn (it pads the variable-length episode tensors).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from diffusion_policy.model.common.rotation_transformer import RotationTransformer

from diffusion_policy.dataset.base_dataset import BaseImageDataset
from camp.dataset.memory_manip_image_dataset import (
    MemoryManipImageDataset,
)
from camp.dataset.memory_manip_memory_pretrain_dataset import (
    ROT_REPRS, rot_repr_action_dim, _canonicalize_quat_traj,
)


def _load_torch(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _build_lstm_from_ckpt(ckpt: dict, *, freeze_encoder: bool = True):
    """Construct ``CAMPMemoryImage3D`` from the saved ``args`` + ``shape_meta``
    in a pretraining checkpoint and load its weights. The model is returned in
    eval mode with all parameters frozen by default (the caller can selectively
    unfreeze the LSTM core afterwards).
    """
    from camp.model.memory.camp_memory_image_3d import (
        CAMPMemoryImage3D,
    )

    args = ckpt.get("args", {})
    lstm_shape_meta = ckpt["shape_meta"]
    rot_repr = str(args.get("rot_repr", "none"))
    gripper_dim = int(args.get("gripper_dim", 1))
    action_dim = int(lstm_shape_meta.get("action", {}).get(
        "shape", [rot_repr_action_dim(rot_repr, gripper_dim)])[0])

    model = CAMPMemoryImage3D(
        shape_meta=lstm_shape_meta,
        action_dim=action_dim,
        gripper_dim=gripper_dim,
        hidden_size=int(args.get("hidden_size", 256)),
        num_layers=int(args.get("num_layers", 2)),
        dropout=float(args.get("dropout", 0.1)),
        past_chunk_H=int(args.get("past_chunk_H", 600)),
        past_n_bases=int(args.get("past_n_bases", 64)),
        past_abstraction=str(args.get("past_abstraction", "dct")),
        use_gripper_past_head=bool(args.get("use_gripper_past_head", True)),
        gripper_past_n_bases=args.get("gripper_past_n_bases", None),
        gripper_past_abstraction=str(args.get("gripper_past_abstraction", "dct")),
        use_future_head=bool(args.get("use_future_head", False)),
        chunk_H=int(args.get("chunk_H", 16)),
        future_abstraction=str(args.get("future_abstraction", "raw")),
        future_n_bases=int(args.get("future_n_bases", 32)),
        num_future_modes=int(args.get("num_future_modes", 1)),
        use_vq=bool(args.get("use_vq", False)),
        vq_n_codes=int(args.get("vq_n_codes", 512)),
        vq_commitment_weight=float(args.get("vq_commitment_weight", 0.25)),
        crop_shape=tuple(args.get("crop_shape", (76, 76))) if args.get("crop_shape") else None,
        obs_encoder_group_norm=bool(args.get("obs_encoder_group_norm", True)),
        eval_fixed_crop=True,
        freeze_encoder=freeze_encoder,
        num_kp=int(args.get("num_kp", 32)),
    )
    model.load_state_dict(ckpt["model_state"])
    return model


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MemoryManipCAMPFinetuneDataset(MemoryManipImageDataset, BaseImageDataset):
    """Finetune dataset for the 3D vision-LSTM + Diffusion Policy stitch.

    Inherits the replay-buffer / sampler / normalizer machinery from
    :class:`MemoryManipImageDataset` (so the DP-side
    ``__getitem__`` chunks, ``get_normalizer``, ``get_validation_dataset`` all
    work unchanged); adds the pre-encoded LSTM feature/action episode caches and
    a custom collate fn.

    Parameters mirror :class:`MemoryManipImageDataset` (DP side); LSTM
    side: ``lstm_checkpoint_path`` (required), ``lstm_normalizer_path``
    (default ``<ckpt_dir>/normalizer.pt``), ``device`` (where to run the
    one-time pre-encoder; CPU works but is slow).
    """

    def __init__(
        self,
        shape_meta: dict,                       # DP shape_meta (multi-cam + multi-lowdim, 10-dim action)
        dataset_path: str,
        lstm_checkpoint_path: str,
        lstm_normalizer_path: Optional[str] = None,
        horizon: int = 16,
        pad_before: int = 1,
        pad_after: int = 7,
        n_obs_steps: Optional[int] = None,
        abs_action: bool = True,
        rotation_rep: str = "rotation_6d",
        action_key: str = "actions_abs",
        use_legacy_normalizer: bool = False,
        use_cache: bool = False,
        max_demos: Optional[int] = None,
        seed: int = 42,
        val_ratio: float = 0.0,
        device: str = "cuda:0",
        dp_pos_slice: Tuple[int, int] = (0, 3),
        dp_gripper_index: Optional[int] = -1,
    ):
        # Same knobs as CAMPImage3DFinetunePolicy: when the memory was pretrained
        # with rot_repr='none', its continuous channel is DP action[dp_pos_slice]
        # (first pos_dim columns) and its gripper channel is DP action[dp_gripper_index]
        # (None -> synthetic zero / no gripper). Lets a memory trained on e.g. the full
        # 14-D RMBench joint vector pair with a DP that predicts that same vector.
        self.dp_pos_slice = (int(dp_pos_slice[0]), int(dp_pos_slice[1]))
        self.dp_gripper_index = None if dp_gripper_index is None else int(dp_gripper_index)
        # ---- 1. DP-side: build the replay buffer + sampler --------------
        # (MemoryManipImageDataset handles use_cache, the abs+rot6d action
        # conversion, the 256->H resize, etc.)
        super().__init__(
            shape_meta=shape_meta,
            dataset_path=dataset_path,
            horizon=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            n_obs_steps=n_obs_steps,
            abs_action=abs_action,
            rotation_rep=rotation_rep,
            action_key=action_key,
            use_legacy_normalizer=use_legacy_normalizer,
            use_cache=use_cache,
            max_demos=max_demos,
            seed=seed,
            val_ratio=val_ratio,
        )

        # ---- 2. Load the pretrained 3D LSTM ckpt + normalizer -----------
        ckpt_path = Path(lstm_checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"LSTM checkpoint not found: {ckpt_path}")
        print(f"[MemoryManipCAMPFinetuneDataset] loading LSTM ckpt: {ckpt_path}")
        ckpt = _load_torch(ckpt_path)
        ckpt_args = ckpt.get("args", {})
        self.lstm_rot_repr = str(ckpt_args.get("rot_repr", "none"))
        if self.lstm_rot_repr not in ROT_REPRS:
            raise ValueError(f"LSTM ckpt rot_repr={self.lstm_rot_repr!r} not in {ROT_REPRS}")
        self.lstm_gripper_dim = int(ckpt_args.get("gripper_dim", 1))
        self.lstm_hidden_size = int(ckpt_args.get("hidden_size", 256))
        self.action_step_subsample = int(ckpt_args.get("action_step_subsample", 1))
        self.lstm_shape_meta = ckpt["shape_meta"]
        self.lstm_pos_dim = int(ckpt_args.get("pos_dim", 3))
        self.lstm_action_dim = (self.lstm_pos_dim
                                + (rot_repr_action_dim(self.lstm_rot_repr, 0) - 3)
                                + self.lstm_gripper_dim)

        # Resolve DP-side rot_repr from action_dim (single-arm pomdp:
        # 4 -> 'none', 8 -> 'quat', 10 -> 'rot6d'). Supported pairings:
        #   * dp == lstm     -> _convert_dp_action_to_lstm is a pass-through
        #   * lstm == 'none' -> drop rotation cols, keep [pos(3), grip]
        # Other cross-rotation pairings aren't implemented.
        _DP_ROT_REPR_BY_DIM = {4: "none", 8: "quat", 10: "rot6d"}
        dp_action_dim = int(shape_meta["action"]["shape"][0])
        dp_rot_repr = _DP_ROT_REPR_BY_DIM.get(dp_action_dim)
        if dp_rot_repr is None and self.lstm_rot_repr != "none":
            raise ValueError(
                f"DP action_dim={dp_action_dim} doesn't correspond to a known "
                f"single-arm rot_repr (valid: {sorted(_DP_ROT_REPR_BY_DIM)}); only a "
                f"memory pretrained with rot_repr='none' can pair with it.")
        if self.lstm_rot_repr == "none":
            pos_width = self.dp_pos_slice[1] - self.dp_pos_slice[0]
            if not (0 <= self.dp_pos_slice[0] and self.dp_pos_slice[1] <= dp_action_dim and pos_width >= self.lstm_pos_dim):
                raise ValueError(f"dp_pos_slice={self.dp_pos_slice} must lie inside the DP action "
                                 f"(dim {dp_action_dim}) and cover >= pos_dim={self.lstm_pos_dim} columns")
        if dp_rot_repr != self.lstm_rot_repr and self.lstm_rot_repr != "none":
            raise ValueError(
                f"Unsupported DP/LSTM rot_repr pairing: DP={dp_rot_repr!r} "
                f"(action_dim={dp_action_dim}) vs LSTM={self.lstm_rot_repr!r}. "
                f"Only equal rot_repr or LSTM='none' is implemented.")
        if self.lstm_gripper_dim != 1 and dp_rot_repr != self.lstm_rot_repr and self.lstm_rot_repr != "none":
            raise ValueError(
                f"DP/LSTM rot_repr conversion assumes single-dim gripper "
                f"(lstm_gripper_dim=1), got {self.lstm_gripper_dim}.")
        self.dp_rot_repr = dp_rot_repr
        # Sanity-check: LSTM obs keys must be a subset of DP obs keys (the runner
        # only renders the DP cameras at rollout, so any LSTM-only key would be
        # unreachable). It's fine for the LSTM obs to be a strict subset.
        lstm_obs_keys = set(self.lstm_shape_meta["obs"].keys())
        dp_obs_keys = set(shape_meta["obs"].keys())
        missing = lstm_obs_keys - dp_obs_keys
        if missing:
            raise ValueError(
                f"LSTM obs keys {sorted(missing)} are NOT in the DP shape_meta. "
                f"DP obs keys: {sorted(dp_obs_keys)}. Either retrain the LSTM with "
                f"a subset of DP obs keys, or add the missing key(s) to the DP shape_meta.")

        lstm_model = _build_lstm_from_ckpt(ckpt, freeze_encoder=True)
        lstm_model.eval()
        for p in lstm_model.parameters():
            p.requires_grad_(False)
        self.obs_feature_dim = lstm_model.obs_feature_dim
        print(
            f"  rot_repr={self.lstm_rot_repr!r}  gripper_dim={self.lstm_gripper_dim}  "
            f"hidden_size={self.lstm_hidden_size}  action_step_subsample={self.action_step_subsample}\n"
            f"  obs_feature_dim={self.obs_feature_dim}  lstm_action_dim={self.lstm_action_dim}\n"
            f"  LSTM obs keys: {sorted(lstm_obs_keys)}"
        )

        norm_path = (Path(lstm_normalizer_path)
                     if lstm_normalizer_path else ckpt_path.parent / "normalizer.pt")
        if not norm_path.exists():
            raise FileNotFoundError(
                f"LSTM normalizer not found at {norm_path}. "
                f"Provide lstm_normalizer_path explicitly.")
        lstm_normalizer = _load_torch(norm_path)
        print(f"  loaded LSTM normalizer from: {norm_path}")
        self._lstm_normalizer = lstm_normalizer

        # ---- 3. Pre-encode every episode (frozen encoder, no grads) -----
        dev = (torch.device(device)
               if torch.cuda.is_available() and "cuda" in device
               else torch.device("cpu"))
        lstm_model = lstm_model.to(dev)
        # Move only the keys we actually normalise to the device so the in-place
        # normalize() calls don't pull cached tensors back to CPU.
        for k in list(self.lstm_shape_meta["obs"].keys()) + ["action"]:
            if k in lstm_normalizer.params_dict:
                lstm_normalizer[k].to(dev)
        print(f"  moved LSTM encoder + normalizer to {dev}")

        self._obs_feature_cache: Dict[int, torch.Tensor] = {}
        self._action_norm_cache: Dict[int, torch.Tensor] = {}
        self._precompute_episode_features(lstm_model, lstm_normalizer, dev)

        del lstm_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"  finished pre-encoding {self.replay_buffer.n_episodes} episodes "
            f"(~{sum(t.numel() for t in self._obs_feature_cache.values()) * 4 / 1e6:.1f} MB obs feats, "
            f"~{sum(t.numel() for t in self._action_norm_cache.values()) * 4 / 1e6:.1f} MB actions)")

        # Episode index lookup tables for __getitem__
        ends = np.asarray(self.replay_buffer.episode_ends[:], dtype=np.int64)
        self._episode_starts = np.zeros(len(ends), dtype=np.int64)
        self._episode_starts[1:] = ends[:-1]
        self._episode_idxs = self.replay_buffer.get_episode_idxs()

    # ------------------------------------------------------------------
    # Pre-computation helpers
    # ------------------------------------------------------------------

    def _convert_dp_action_to_lstm(self, action_dp: np.ndarray) -> np.ndarray:
        """Convert a DP-side action (T, dp_action_dim) to the LSTM layout
        (T, lstm_action_dim). See ``_load_lstm_checkpoint`` for the supported
        rot_repr pairings.

        Layouts (single-arm, gripper_dim=1):
          * 'none'  : [pos(3),           grip(1)]   width 4
          * 'quat'  : [pos(3), quat(4),  grip(1)]   width 8
          * 'rot6d' : [pos(3), rot6d(6), grip(1)]   width 10
        """
        a = action_dp.astype(np.float32, copy=True)
        if self.dp_rot_repr == self.lstm_rot_repr and self.lstm_pos_dim == 3 and self.lstm_gripper_dim == 1:
            return a
        # lstm == 'none': [DP[dp_pos_slice][:pos_dim], gripper(lstm_gripper_dim)] — mirrors
        # CAMPImage3DFinetunePolicy._dp_action_to_lstm_action.
        s0 = self.dp_pos_slice[0]
        pos = a[..., s0:s0 + self.lstm_pos_dim]
        if self.lstm_gripper_dim == 0:
            return np.ascontiguousarray(pos)
        if self.dp_gripper_index is None:
            grip = np.zeros((*a.shape[:-1], self.lstm_gripper_dim), dtype=np.float32)
        else:
            grip = np.repeat(a[..., self.dp_gripper_index:self.dp_gripper_index + 1]
                             if self.dp_gripper_index >= 0 else a[..., self.dp_gripper_index:][..., :1],
                             self.lstm_gripper_dim, axis=-1)
        return np.concatenate([pos, grip], axis=-1)

    @staticmethod
    def _normalize_seq(normalizer, x: torch.Tensor, key: str, dev) -> torch.Tensor:
        """Normalise (B, T, D) along D using normalizer[key]."""
        B, T, D = x.shape
        flat = x.reshape(B * T, D).unsqueeze(1)
        out = normalizer[key].to(dev).normalize(flat)
        return out.squeeze(1).reshape(B, T, D)

    def _precompute_episode_features(self, lstm_model, normalizer, dev):
        """For each episode in the replay buffer: subsample by
        ``action_step_subsample``, encode obs through the frozen LSTM encoder,
        convert + normalise the action per the LSTM's rot_repr; cache both on
        CPU (keyed by episode index)."""
        lstm_rgb = list(lstm_model.rgb_keys)
        lstm_low = list(lstm_model.lowdim_keys)
        s = self.action_step_subsample
        n_ep = self.replay_buffer.n_episodes

        for ep_idx in range(n_ep):
            ep = self.replay_buffer.get_episode(ep_idx, copy=False)
            # Build the LSTM obs dict at the SUBSAMPLED rate (rgb in [0,1],
            # lowdim normalised). RGB in the replay buffer is uint8 HWC.
            lstm_obs: Dict[str, torch.Tensor] = {}
            for k in lstm_rgb:
                rgb = np.asarray(ep[k])
                rgb = rgb[s - 1::s] if s > 1 else rgb               # (T', H, W, C) uint8
                Hm, Wm = self.lstm_shape_meta["obs"][k]["shape"][1:3]
                if rgb.shape[1:3] != (Hm, Wm):                      # DP may use a larger frame than the memory
                    import cv2
                    rgb = np.stack([cv2.resize(f, (Wm, Hm), interpolation=cv2.INTER_AREA) for f in rgb])
                rgb = np.moveaxis(rgb, -1, 1).astype(np.float32) / 255.0
                lstm_obs[k] = torch.from_numpy(rgb).unsqueeze(0).to(dev)  # (1, T', C, H, W)
            for k in lstm_low:
                low = np.asarray(ep[k], dtype=np.float32)
                low = low[s - 1::s] if s > 1 else low               # (T', D)
                low_t = torch.from_numpy(low).unsqueeze(0).to(dev)   # (1, T', D)
                lstm_obs[k] = self._normalize_seq(normalizer, low_t, k, dev)

            # Action: convert DP rot6d -> LSTM rot_repr, then LSTM-normalise.
            action_dp = np.asarray(ep["action"], dtype=np.float32)   # (T, 10)
            action_dp = action_dp[s - 1::s] if s > 1 else action_dp  # (T', 10)
            action_lstm = self._convert_dp_action_to_lstm(action_dp) # (T', lstm_action_dim)
            action_t = torch.from_numpy(action_lstm).unsqueeze(0).to(dev)
            action_norm = self._normalize_seq(normalizer, action_t, "action", dev)

            with torch.no_grad():
                feats = lstm_model.encode_obs(lstm_obs)              # (1, T', obs_feat_dim)

            self._obs_feature_cache[ep_idx] = feats.squeeze(0).cpu()
            self._action_norm_cache[ep_idx] = action_norm.squeeze(0).cpu()

            if (ep_idx + 1) % 20 == 0 or ep_idx == n_ep - 1:
                print(f"    encoded {ep_idx + 1}/{n_ep} episodes")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    # ``get_normalizer`` / ``get_all_actions`` / ``get_validation_dataset``
    # are inherited from MemoryManipImageDataset. ``get_validation_dataset``
    # uses ``copy.copy(self)`` (shallow), so it shares the LSTM caches +
    # normalizer + episode-index tables with the train set — exactly what we want.

    def __len__(self) -> int:
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict:
        # DP chunk (rgb -> float32 CHW [0,1], lowdim float32, action 10-dim)
        chunk = super().__getitem__(idx)

        # Find episode for this chunk + start index (in LSTM-subsampled space)
        buffer_start = int(self.sampler.indices[idx][0])
        ep_idx = int(self._episode_idxs[buffer_start])
        ep_start = int(self._episode_starts[ep_idx])
        chunk_start_idx = (buffer_start - ep_start) // self.action_step_subsample

        ep_feat = self._obs_feature_cache[ep_idx]                    # (T_sub, obs_feat_dim)
        ep_act = self._action_norm_cache[ep_idx]                     # (T_sub, lstm_action_dim)
        episode_len = int(ep_feat.shape[0])
        chunk_start_idx = min(chunk_start_idx, episode_len - 1)

        return {
            "obs": chunk["obs"],
            "action": chunk["action"],
            "episode_obs_features": ep_feat,
            "episode_action_norm": ep_act,
            "chunk_start_idx": chunk_start_idx,
            "episode_len": episode_len,
        }

    # ------------------------------------------------------------------
    # Collate
    # ------------------------------------------------------------------

    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Collate variable-length episode caches alongside fixed-size DP chunks.

        The DP ``obs`` dict (a fixed number of obs steps per chunk) and the DP
        ``action`` chunk are simply stacked. ``episode_obs_features`` and
        ``episode_action_norm`` are zero-padded to ``max(episode_len)`` within
        the mini-batch (their valid prefixes are handled downstream via
        ``episode_len`` + pack_padded_sequence inside the inner LSTM).
        """
        B = len(batch)

        # Fixed-size DP chunk obs (dict of (To, ...) tensors) + action
        obs_keys = list(batch[0]["obs"].keys())
        out_obs = {k: torch.stack([b["obs"][k] for b in batch]) for k in obs_keys}
        out_action = torch.stack([b["action"] for b in batch])

        chunk_start = torch.tensor([b["chunk_start_idx"] for b in batch], dtype=torch.long)
        episode_len = torch.tensor([b["episode_len"] for b in batch], dtype=torch.long)
        T_max = int(episode_len.max().item())

        feat_dim = batch[0]["episode_obs_features"].shape[-1]
        act_dim = batch[0]["episode_action_norm"].shape[-1]
        feat_dtype = batch[0]["episode_obs_features"].dtype
        act_dtype = batch[0]["episode_action_norm"].dtype

        ep_feat = torch.zeros(B, T_max, feat_dim, dtype=feat_dtype)
        ep_act = torch.zeros(B, T_max, act_dim, dtype=act_dtype)
        for i, b in enumerate(batch):
            L = b["episode_obs_features"].shape[0]
            ep_feat[i, :L] = b["episode_obs_features"]
            ep_act[i, :L] = b["episode_action_norm"]

        return {
            "obs": out_obs,
            "action": out_action,
            "episode_obs_features": ep_feat,
            "episode_action_norm": ep_act,
            "chunk_start_idx": chunk_start,
            "episode_len": episode_len,
        }
