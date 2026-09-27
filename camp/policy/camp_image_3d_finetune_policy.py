"""
Diffusion Policy (vision-based) conditioned on obs + hidden states from a
**finetunable** pretrained ``CAMPMemoryImage3D`` — the 3D-workspace
counterpart of
``diffusion_unet_hybrid_image_policy_with_camp_memory_finetune.py``
(PushT).

What changes vs the PushT variant
---------------------------------
* The shape_meta has **multiple rgb + multiple low_dim** obs keys (matches the
  vanilla DP robomimic image policy) — both the DP and the LSTM consume an
  obs *dict* (not a fixed ``image + agent_pos`` pair). The LSTM has its own
  shape_meta (loaded from the checkpoint), which can be a *subset* of the DP
  shape_meta (e.g. one camera vs. two).
* The action is 10-dim ``[goal_pos(3), rot6d(6), gripper(1)]`` (abs + rot6d).
  The LSTM may have been pretrained with a different ``rot_repr`` (``'none'`` /
  ``'quat'`` / ``'rot6d'``); the policy converts the DP action to the LSTM's
  rot_repr before feeding it to the LSTM core.
* The inner ``CAMPMemory``'s "obs slot" is ``[encoder_features,
  gripper_cmd]`` (the gripper command is concatenated onto the obs side, mirror
  of how :class:`CAMPMemoryImage3D.forward` builds it); the "action
  slot" is the *continuous* part of the LSTM action (``[goal_pos(3), <W>]``).

What stays the same
-------------------
* All optional conditioning features — VQ on the hidden state, optional
  hidden_projection / hidden_attention_gate / obs_projection, the DCT
  action-chunk loss with the same dual-backward routing semantics — are kept,
  identical to the PushT variant (the ``VectorQuantizer`` and
  ``HiddenStateAttentionGate`` modules are *imported* from there so the code
  is shared).
* Finetune schedule helpers (freeze/unfreeze LSTM core or DP, separate-LR
  parameter groups) are identical. The LSTM visual encoder is always frozen.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.common.robomimic_config_util import get_robomimic_config
from diffusion_policy.common.pytorch_util import dict_apply, replace_submodules
from diffusion_policy.model.common.rotation_transformer import RotationTransformer
from camp.model.memory.camp_memory_image_3d import CAMPMemoryImage3D
from camp.model.memory.camp_memory import build_dct_basis, dct_forward
from camp.dataset.memory_manip_memory_pretrain_dataset import (
    ROT_REPRS, rot_repr_action_dim,
)
# Re-use the PushT variant's modules to keep the conditioning stack identical.
from camp.policy.camp_image_finetune_policy import (
    VectorQuantizer, HiddenStateAttentionGate,
)
from robomimic.algo import algo_factory
import robomimic.utils.obs_utils as ObsUtils
import robomimic.models.base_nets as rmbn
import diffusion_policy.model.vision.crop_randomizer as dmvc


def _load_torch(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# ======================================================================
# Main policy class
# ======================================================================

class CAMPImage3DFinetunePolicy(BaseImagePolicy):
    """Vision-based DP conditioned on a finetunable 3D-LSTM's hidden state."""

    def __init__(
        self,
        shape_meta: dict,                            # DP shape_meta
        noise_scheduler: DDPMScheduler,
        horizon,
        n_action_steps,
        n_obs_steps,
        num_inference_steps=None,
        obs_as_global_cond=True,
        crop_shape=(76, 76),
        num_kp=32,
        diffusion_step_embed_dim=128,
        down_dims=(512, 1024, 2048),
        kernel_size=5,
        n_groups=8,
        cond_predict_scale=True,
        obs_encoder_group_norm=True,
        eval_fixed_crop=True,
        # ---- LSTM checkpoint ----
        lstm_checkpoint_path: Optional[str] = None,
        lstm_hidden_size: int = 64,           # info-only; the actual value is taken from the ckpt
        # Hidden projection
        use_hidden_projection: bool = True,
        projection_output_dim: Optional[int] = None,
        projection_num_layers: int = 2,
        # VQ
        use_vq: bool = False,
        vq_num_embeddings: int = 128,
        vq_commitment_weight: float = 0.25,
        vq_loss_weight: float = 1.0,
        vq_init_scale: Optional[float] = None,
        # Attention gate
        use_attention_gate: bool = False,
        attention_gate_reduction: int = 4,
        attention_gate_mode: str = "self",
        # Obs feature projection
        use_obs_projection: bool = False,
        obs_projection_output_dim: Optional[int] = None,
        obs_projection_num_layers: int = 2,
        # Finetuning options
        lstm_lr_scale: float = 0.1,
        freeze_lstm_epochs: int = 0,
        # Intermediate obs feeding (rollout only)
        feed_intermediate_obs_to_lstm: bool = False,
        # LSTM latent type (currently only 'hidden' is supported)
        lstm_latent_type: str = "hidden",
        # DCT action-chunk loss
        use_dct_loss: bool = False,
        dct_loss_weight: float = 1.0,
        dct_loss_on_dp: bool = False,
        dct_n_bases: Optional[int] = None,
        # ---- DP action-format knobs (NEW — for real-world DP formats that
        # don't fit the sim _DP_ROT_REPR_BY_DIM dict). Defaults match the sim
        # behavior: pos in cols 0:3, gripper in the last col.
        # Set `dp_gripper_index=None` when the DP action has NO gripper (e.g.
        # real-world `[pos(3), quat_wxyz(4)]` 7-dim) → the LSTM input's gripper
        # channel is synthesised as zero, matching the pretrain dataset's
        # synthetic-gripper convention.
        dp_pos_slice: Tuple[int, int] = (0, 3),
        dp_gripper_index: Optional[int] = -1,
        # scheduler kwargs
        **kwargs,
    ):
        super().__init__()
        assert obs_as_global_cond, "Only obs_as_global_cond=True is supported."

        # ================================================================
        # 1.  DP obs_encoder (multi-rgb + multi-low_dim, same robomimic factory
        #     as the vanilla hybrid policy)
        # ================================================================
        action_shape = shape_meta["action"]["shape"]
        assert len(action_shape) == 1
        action_dim = action_shape[0]                  # DP action dim (4 | 8 | 10)
        obs_shape_meta = shape_meta["obs"]

        # Infer the DP-side rot_repr from action_dim (single-arm pomdp tasks):
        #   4 -> 'none' (xyz+grip), 8 -> 'quat' (xyz+quat+grip), 10 -> 'rot6d'.
        # When set, LSTM-DP stitch will fast-path same-rot_repr pass-through.
        # For real-world DP layouts not in this dict (e.g. 7-dim
        # `[pos(3), quat_wxyz(4)]` with no gripper), dp_rot_repr is set to None
        # and the only supported LSTM is rot_repr='none' (the slice-based
        # conversion in `_dp_action_to_lstm_action` handles this generally).
        _DP_ROT_REPR_BY_DIM = {4: "none", 8: "quat", 10: "rot6d"}
        self.dp_rot_repr = _DP_ROT_REPR_BY_DIM.get(action_dim)  # None ok
        self.dp_action_dim = action_dim
        # Store the DP action-format knobs (used by `_dp_action_to_lstm_action`
        # to slice pos / gripper out of the DP chunk when LSTM rot_repr='none').
        # Validate the slice fits inside the DP action width.
        if not (0 <= dp_pos_slice[0] < dp_pos_slice[1] <= action_dim):
            raise ValueError(
                f"dp_pos_slice {dp_pos_slice} out of range for "
                f"DP action_dim={action_dim}")
        self.dp_pos_slice = (int(dp_pos_slice[0]), int(dp_pos_slice[1]))
        # Normalise dp_gripper_index: support negative indexing (e.g. -1 = last col).
        if dp_gripper_index is None:
            self.dp_gripper_index = None
        else:
            idx = int(dp_gripper_index)
            if idx < 0:
                idx += action_dim
            if not (0 <= idx < action_dim):
                raise ValueError(
                    f"dp_gripper_index {dp_gripper_index} out of range for "
                    f"DP action_dim={action_dim}")
            self.dp_gripper_index = idx

        obs_config = {"low_dim": [], "rgb": [], "depth": [], "scan": []}
        obs_key_shapes = dict()
        for key, attr in obs_shape_meta.items():
            shape = attr["shape"]
            obs_key_shapes[key] = list(shape)
            type_ = attr.get("type", "low_dim")
            if type_ == "rgb":
                obs_config["rgb"].append(key)
            elif type_ == "low_dim":
                obs_config["low_dim"].append(key)
            else:
                raise RuntimeError(f"Unsupported obs type: {type_}")

        config = get_robomimic_config(
            algo_name="bc_rnn", hdf5_type="image",
            task_name="square", dataset_type="ph")
        with config.unlocked():
            config.observation.modalities.obs = obs_config
            config.observation.encoder.rgb.core_kwargs.pool_kwargs.num_kp = num_kp
            if crop_shape is None:
                for key, modality in config.observation.encoder.items():
                    if modality.obs_randomizer_class == "CropRandomizer":
                        modality["obs_randomizer_class"] = None
            else:
                ch, cw = crop_shape
                for key, modality in config.observation.encoder.items():
                    if modality.obs_randomizer_class == "CropRandomizer":
                        modality.obs_randomizer_kwargs.crop_height = ch
                        modality.obs_randomizer_kwargs.crop_width = cw

        ObsUtils.initialize_obs_utils_with_config(config)
        policy_algo = algo_factory(
            algo_name=config.algo_name, config=config,
            obs_key_shapes=obs_key_shapes, ac_dim=action_dim, device="cpu")
        obs_encoder = policy_algo.nets["policy"].nets["encoder"].nets["obs"]

        if obs_encoder_group_norm:
            replace_submodules(
                root_module=obs_encoder,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(
                    num_groups=x.num_features // 16,
                    num_channels=x.num_features))
        if eval_fixed_crop:
            replace_submodules(
                root_module=obs_encoder,
                predicate=lambda x: isinstance(x, rmbn.CropRandomizer),
                func=lambda x: dmvc.CropRandomizer(
                    input_shape=x.input_shape,
                    crop_height=x.crop_height,
                    crop_width=x.crop_width,
                    num_crops=x.num_crops,
                    pos_enc=x.pos_enc))

        obs_feature_dim = obs_encoder.output_shape()[0]

        # Optional obs feature projection
        self.obs_projection: Optional[nn.Sequential] = None
        if use_obs_projection and obs_projection_output_dim is not None:
            layers = []
            in_dim = obs_feature_dim
            for _ in range(obs_projection_num_layers - 1):
                mid_dim = max(obs_projection_output_dim,
                              (in_dim + obs_projection_output_dim) // 2)
                layers.extend([nn.Linear(in_dim, mid_dim), nn.ReLU()])
                in_dim = mid_dim
            layers.append(nn.Linear(in_dim, obs_projection_output_dim))
            self.obs_projection = nn.Sequential(*layers)
            projected_obs_feature_dim = obs_projection_output_dim
            print(f"Obs projection: {obs_feature_dim} → {obs_projection_output_dim} "
                  f"({obs_projection_num_layers} layers)")
        else:
            projected_obs_feature_dim = obs_feature_dim

        # ================================================================
        # 2.  Pretrained 3D LSTM (TRAINABLE core, FROZEN encoder)
        # ================================================================
        self._lstm_latent_type = lstm_latent_type
        self.lstm_hidden_size = lstm_hidden_size
        self.use_hidden_projection = use_hidden_projection
        self.projection_output_dim = projection_output_dim
        self.use_vq = use_vq
        self.vq_loss_weight = vq_loss_weight
        self.lstm_lr_scale = lstm_lr_scale
        self.freeze_lstm_epochs = freeze_lstm_epochs

        # Defaults (rewritten by _load_lstm_checkpoint when a ckpt is supplied)
        self.lstm_rot_repr = "none"
        self.lstm_gripper_dim = 1
        self.lstm_pos_dim = 3                # NEW — read from ckpt args.pos_dim
        self.lstm_action_dim = rot_repr_action_dim(self.lstm_rot_repr, self.lstm_gripper_dim)
        self.lstm_continuous_action_dim = self.lstm_action_dim - self.lstm_gripper_dim
        self.lstm_action_step_subsample = 1
        self.lstm_rgb_keys: list = []
        self.lstm_lowdim_keys: list = []

        self.lstm_model: Optional[CAMPMemoryImage3D] = None
        # Empty placeholder — populated by ``set_lstm_normalizer`` (which uses
        # load_state_dict so the existing nn.Module is mutated, not replaced).
        # Initialising as a Module — not None — keeps the state_dict shape
        # stable across save/resume cycles (otherwise resume from a ckpt that
        # contains ``_lstm_normalizer.params_dict.*`` keys raises 'unexpected
        # key(s) in state_dict' against a freshly-constructed policy).
        self._lstm_normalizer: LinearNormalizer = LinearNormalizer()
        if lstm_checkpoint_path is not None:
            self._load_lstm_checkpoint(lstm_checkpoint_path, shape_meta)

        # Optional hidden projection
        self.hidden_projection: Optional[nn.Sequential] = None
        if use_hidden_projection and projection_output_dim is not None:
            layers = []
            in_dim = self.lstm_hidden_size
            for _ in range(projection_num_layers - 1):
                mid_dim = max(projection_output_dim,
                              (in_dim + projection_output_dim) // 2)
                layers.extend([nn.Linear(in_dim, mid_dim), nn.ReLU()])
                in_dim = mid_dim
            layers.append(nn.Linear(in_dim, projection_output_dim))
            self.hidden_projection = nn.Sequential(*layers)
            print(f"Hidden projection: {self.lstm_hidden_size} → {projection_output_dim} "
                  f"({projection_num_layers} layers)")

        # Optional VQ on the hidden state
        self.hidden_vq: Optional[VectorQuantizer] = None
        if use_vq:
            self.hidden_vq = VectorQuantizer(
                num_embeddings=vq_num_embeddings,
                embedding_dim=self.lstm_hidden_size,
                commitment_weight=vq_commitment_weight,
                init_scale=vq_init_scale)
            print(f"VQ: {vq_num_embeddings} codes, dim={self.lstm_hidden_size}")

        # Optional attention gate
        self.hidden_attention_gate: Optional[HiddenStateAttentionGate] = None
        if use_attention_gate:
            gate_obs_dim = (
                projected_obs_feature_dim
                if attention_gate_mode == "obs_conditioned" else 0)
            self.hidden_attention_gate = HiddenStateAttentionGate(
                hidden_dim=self.lstm_hidden_size,
                obs_dim=gate_obs_dim,
                reduction=attention_gate_reduction,
                mode=attention_gate_mode)
            print(f"Attention gate: mode={attention_gate_mode!r}, "
                  f"hidden_dim={self.lstm_hidden_size}, reduction={attention_gate_reduction}")

        if use_hidden_projection and projection_output_dim is not None:
            hidden_feature_dim = projection_output_dim
        else:
            hidden_feature_dim = self.lstm_hidden_size

        # ================================================================
        # 3.  Diffusion U-Net
        # ================================================================
        global_cond_dim = (projected_obs_feature_dim + hidden_feature_dim) * n_obs_steps

        model = ConditionalUnet1D(
            input_dim=action_dim,
            local_cond_dim=None,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale)

        self.obs_encoder = obs_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False)
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.projected_obs_feature_dim = projected_obs_feature_dim
        self.hidden_feature_dim = hidden_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self._feed_intermediate_obs = feed_intermediate_obs_to_lstm
        self._intermediates_updated = False
        self._last_decision_obs = None
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

        # Stateful rollout buffers
        self._lstm_hidden = None
        self._prev_action = None

        # DCT loss configuration
        self.use_dct_loss = bool(use_dct_loss)
        self.dct_loss_weight = float(dct_loss_weight)
        self.dct_loss_on_dp = bool(dct_loss_on_dp)
        if self.use_dct_loss:
            n_bases = int(dct_n_bases) if dct_n_bases is not None else int(horizon)
            assert 1 <= n_bases <= horizon, (
                f"dct_n_bases={n_bases} must be in [1, horizon={horizon}]")
            self.dct_n_bases = n_bases
            basis = build_dct_basis(N=int(horizon), K=n_bases)
            self.register_buffer("_dct_basis", basis)
            print(f"DCT loss enabled: weight={self.dct_loss_weight}, "
                  f"on_dp={self.dct_loss_on_dp}, n_bases={n_bases}/{horizon}")
        else:
            self.dct_n_bases = None

        print(f"Diffusion params:  {sum(p.numel() for p in self.model.parameters()):,.0f}")
        print(f"Encoder params:    {sum(p.numel() for p in self.obs_encoder.parameters()):,.0f}")
        if self.lstm_model is not None:
            print(f"LSTM core params:  "
                  f"{sum(p.numel() for p in self.lstm_model.lstm.parameters()):,.0f} (trainable)")
            print(f"LSTM encoder params: "
                  f"{sum(p.numel() for p in self.lstm_model.obs_encoder.parameters()):,.0f} (frozen)")

    # ------------------------------------------------------------------
    # LSTM checkpoint loading
    # ------------------------------------------------------------------

    def _load_lstm_checkpoint(self, checkpoint_path: str, dp_shape_meta: dict):
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"LSTM checkpoint not found: {ckpt_path}")

        ckpt = _load_torch(ckpt_path)
        ckpt_args = ckpt.get("args", {})
        lstm_shape_meta = ckpt["shape_meta"]

        self.lstm_rot_repr = str(ckpt_args.get("rot_repr", "none"))
        if self.lstm_rot_repr not in ROT_REPRS:
            raise ValueError(f"LSTM rot_repr={self.lstm_rot_repr!r} not in {ROT_REPRS}")
        self.lstm_gripper_dim = int(ckpt_args.get("gripper_dim", 1))
        # NEW — pos_dim is the dataset's `pos_slice` width (default 3 = xyz).
        # For xy-mode pretrained LSTMs this is 2; the emitted lstm_action_dim
        # is then `pos_dim + _ROT_WIDTH[rot_repr] + gripper_dim`.
        self.lstm_pos_dim = int(ckpt_args.get("pos_dim", 3))
        if self.lstm_pos_dim < 1:
            raise ValueError(f"LSTM ckpt pos_dim={self.lstm_pos_dim} must be >= 1")
        self.lstm_action_dim = (
            self.lstm_pos_dim
            + (rot_repr_action_dim(self.lstm_rot_repr, 0) - 3)   # = _ROT_WIDTH[rot_repr]
            + self.lstm_gripper_dim
        )
        self.lstm_continuous_action_dim = self.lstm_action_dim - self.lstm_gripper_dim
        self.lstm_action_step_subsample = int(ckpt_args.get("action_step_subsample", 1))
        # How to interpret past_pred_grip at rollout-viz time:
        #   'bce' -> head outputs LOGITS (apply sigmoid for prob of closed)
        #   'mse' (default) -> head outputs a value in the normalised gripper space
        # Only meaningful when use_gripper_past_head=True (otherwise the head
        # doesn't exist and the recon is skipped).
        self.lstm_gripper_past_loss_type = str(ckpt_args.get("gripper_past_loss_type", "mse"))

        # Supported DP/LSTM rot_repr combinations:
        #   * equal (incl. equal-rot, equal-pos_dim) -> pass-through
        #   * LSTM == 'none' -> slice DP[..., dp_pos_slice][:pos_dim] for pos
        #                       + (synth zero | DP[dp_gripper_index]) for grip.
        #                       Works for ANY DP action format that has at
        #                       least `pos_dim` position columns up front; the
        #                       LSTM only reconstructs the xyz/xy+grip past
        #                       trajectory while DP still predicts the full
        #                       rot6d/quat action.
        # Other cross-rotation conversions (e.g. DP quat -> LSTM rot6d) are
        # not implemented; retrain one side to match if you need them.
        if self.lstm_rot_repr != "none":
            # Same-rot_repr fast path: require LSTM and DP to use the same
            # rotation rep AND same pos_dim (so pass-through is bit-equal).
            if self.lstm_rot_repr != self.dp_rot_repr:
                _dp_dim = int(dp_shape_meta["action"]["shape"][0])
                raise ValueError(
                    f"Unsupported DP/LSTM rot_repr pairing: DP={self.dp_rot_repr!r} "
                    f"(action_dim={_dp_dim}) vs LSTM={self.lstm_rot_repr!r}. "
                    f"Either retrain one side to match, or pretrain the LSTM "
                    f"with rot_repr='none' (which the policy can adapt from "
                    f"ANY DP action layout via dp_pos_slice + dp_gripper_index)."
                )
            if self.lstm_pos_dim != 3:
                raise ValueError(
                    f"Same-rot_repr DP/LSTM stitch requires LSTM pos_dim=3 "
                    f"(default), got pos_dim={self.lstm_pos_dim}. Either "
                    f"retrain the LSTM with pos_dim=3 or set rot_repr='none' "
                    f"so the slice-based conversion can drop the extra cols."
                )
            if self.lstm_gripper_dim != 1:
                raise ValueError(
                    f"DP/LSTM rot_repr pass-through assumes single-dim gripper "
                    f"(lstm_gripper_dim=1), got {self.lstm_gripper_dim}.")
        else:
            # LSTM rot_repr='none': slice-based conversion path.
            pos_width = self.dp_pos_slice[1] - self.dp_pos_slice[0]
            if pos_width < self.lstm_pos_dim:
                raise ValueError(
                    f"dp_pos_slice={self.dp_pos_slice} covers only {pos_width} "
                    f"columns; LSTM pos_dim={self.lstm_pos_dim} needs >= that many."
                )
        self.lstm_shape_meta = lstm_shape_meta
        self.lstm_rgb_keys = [k for k, v in lstm_shape_meta["obs"].items()
                              if v.get("type", "low_dim") == "rgb"]
        self.lstm_lowdim_keys = [k for k, v in lstm_shape_meta["obs"].items()
                                 if v.get("type", "low_dim") != "rgb"]
        # Per-key low_dim width the LSTM encoder was BUILT for. The LSTM may use
        # a TRUNCATED view of a DP obs key (e.g. robot_eef_pose declared [2] in
        # the LSTM ckpt but [7] in the DP shape_meta). At rollout the env hands
        # us the full DP-width vector, so we slice `[..., :width]` before
        # normalising/encoding to match what the LSTM saw at pretrain. No-op
        # when the DP and LSTM widths already agree.
        self.lstm_lowdim_dims = {
            k: int(lstm_shape_meta["obs"][k]["shape"][0]) for k in self.lstm_lowdim_keys
        }

        # LSTM obs keys must be a subset of DP obs keys (so the env runner
        # actually renders them at rollout).
        lstm_obs_keys = set(self.lstm_rgb_keys + self.lstm_lowdim_keys)
        dp_obs_keys = set(dp_shape_meta["obs"].keys())
        missing = lstm_obs_keys - dp_obs_keys
        if missing:
            raise ValueError(
                f"LSTM obs keys {sorted(missing)} are NOT in the DP shape_meta. "
                f"DP obs keys: {sorted(dp_obs_keys)}. Either retrain the LSTM with "
                f"a subset of DP obs keys, or add the missing key(s) to the DP shape_meta.")

        # Build + load LSTM model (encoder always frozen)
        action_dim = int(lstm_shape_meta.get("action", {}).get(
            "shape", [self.lstm_action_dim])[0])
        self.lstm_model = CAMPMemoryImage3D(
            shape_meta=lstm_shape_meta,
            action_dim=action_dim,
            gripper_dim=self.lstm_gripper_dim,
            hidden_size=int(ckpt_args.get("hidden_size", 256)),
            num_layers=int(ckpt_args.get("num_layers", 2)),
            dropout=float(ckpt_args.get("dropout", 0.1)),
            past_chunk_H=int(ckpt_args.get("past_chunk_H", 600)),
            past_n_bases=int(ckpt_args.get("past_n_bases", 64)),
            past_abstraction=str(ckpt_args.get("past_abstraction", "dct")),
            use_gripper_past_head=bool(ckpt_args.get("use_gripper_past_head", True)),
            gripper_past_n_bases=ckpt_args.get("gripper_past_n_bases", None),
            gripper_past_abstraction=str(ckpt_args.get("gripper_past_abstraction", "dct")),
            use_future_head=bool(ckpt_args.get("use_future_head", False)),
            chunk_H=int(ckpt_args.get("chunk_H", 16)),
            future_abstraction=str(ckpt_args.get("future_abstraction", "raw")),
            future_n_bases=int(ckpt_args.get("future_n_bases", 32)),
            num_future_modes=int(ckpt_args.get("num_future_modes", 1)),
            use_vq=bool(ckpt_args.get("use_vq", False)),
            vq_n_codes=int(ckpt_args.get("vq_n_codes", 512)),
            vq_commitment_weight=float(ckpt_args.get("vq_commitment_weight", 0.25)),
            crop_shape=tuple(ckpt_args.get("crop_shape", (76, 76))) if ckpt_args.get("crop_shape") else None,
            obs_encoder_group_norm=bool(ckpt_args.get("obs_encoder_group_norm", True)),
            eval_fixed_crop=True,
            freeze_encoder=True,
            num_kp=int(ckpt_args.get("num_kp", 32)),
        )
        self.lstm_model.load_state_dict(ckpt["model_state"])
        # Encoder always frozen, LSTM core trainable
        for p in self.lstm_model.obs_encoder.parameters():
            p.requires_grad_(False)
        for p in self.lstm_model.lstm.parameters():
            p.requires_grad_(True)

        inner_hidden = self.lstm_model.lstm.hidden_size
        if inner_hidden != self.lstm_hidden_size:
            warnings.warn(
                f"Config lstm_hidden_size={self.lstm_hidden_size} != "
                f"actual={inner_hidden}. Overwriting with actual.")
            self.lstm_hidden_size = inner_hidden

        # The LSTM normalizer is populated externally by set_lstm_normalizer
        # (the workspace pulls it from dataset._lstm_normalizer); the empty
        # placeholder created in __init__ is preserved here.

        print(f"Loaded CAMPMemoryImage3D from: {ckpt_path}")
        print(f"  hidden_size={inner_hidden}, obs_feature_dim={self.lstm_model.obs_feature_dim}, "
              f"rot_repr={self.lstm_rot_repr!r}, gripper_dim={self.lstm_gripper_dim}, "
              f"action_step_subsample={self.lstm_action_step_subsample}")
        print(f"  LSTM obs keys: {sorted(lstm_obs_keys)}")
        print("  LSTM core: TRAINABLE | LSTM encoder: FROZEN")

    # ------------------------------------------------------------------
    # DP rot6d action -> LSTM rot_repr action (helper used by rollout)
    # ------------------------------------------------------------------

    def _to_lstm_rgb_size(self, key: str, img: torch.Tensor) -> torch.Tensor:
        """Resize a (B, C, H, W) frame to the H×W the memory encoder was built for
        (no-op when the DP and memory frame sizes agree)."""
        Hm, Wm = [int(v) for v in self.lstm_shape_meta["obs"][key]["shape"][1:3]]
        if tuple(img.shape[-2:]) == (Hm, Wm):
            return img
        return torch.nn.functional.interpolate(img, size=(Hm, Wm), mode="area")

    def _dp_action_to_lstm_action(self, action_dp: torch.Tensor) -> torch.Tensor:
        """Convert a DP-side action to the LSTM's action layout.

        Two paths (enforced in `_load_lstm_checkpoint`):

          * dp == lstm (same rot_repr, pos_dim=3, gripper_dim=1)
              -> pass-through (clone)

          * lstm rot_repr == 'none' (general slice-based path)
              -> emits ``[pos[:pos_dim], grip]`` where
                   pos  = action_dp[..., dp_pos_slice[0] : dp_pos_slice[0]+pos_dim]
                   grip = action_dp[..., dp_gripper_index : dp_gripper_index+1]
                          (replicated to gripper_dim cols), OR a constant-zero
                          tensor of shape (..., gripper_dim) if dp_gripper_index
                          is None — matching the pretrain dataset's synthetic-
                          gripper convention.
                This covers BOTH sim ([pos(3), rot(?), grip(1)]) and real-world
                ([pos(3), quat_wxyz(4)] no-grip) DP layouts, as well as the
                xy-mode pretrained LSTM (pos_dim=2).
        """
        if (self.lstm_rot_repr == self.dp_rot_repr
                and self.lstm_pos_dim == 3
                and self.lstm_gripper_dim == 1):
            return action_dp.clone()
        # LSTM rot_repr == 'none' path.
        pos_start = self.dp_pos_slice[0]
        pos = action_dp[..., pos_start: pos_start + self.lstm_pos_dim]
        if self.dp_gripper_index is None:
            grip = torch.zeros(
                *action_dp.shape[:-1], self.lstm_gripper_dim,
                device=action_dp.device, dtype=action_dp.dtype,
            )
        else:
            g = action_dp[..., self.dp_gripper_index: self.dp_gripper_index + 1]
            if self.lstm_gripper_dim > 1:
                g = g.repeat_interleave(self.lstm_gripper_dim, dim=-1)
            grip = g
        return torch.cat([pos, grip], dim=-1)

    # ------------------------------------------------------------------
    # Freeze / unfreeze helpers
    # ------------------------------------------------------------------

    def _dp_parameters(self):
        yield from self.obs_encoder.parameters()
        yield from self.model.parameters()
        if self.obs_projection is not None:
            yield from self.obs_projection.parameters()
        if self.hidden_projection is not None:
            yield from self.hidden_projection.parameters()
        if self.hidden_vq is not None:
            yield from self.hidden_vq.parameters()
        if self.hidden_attention_gate is not None:
            yield from self.hidden_attention_gate.parameters()

    def _lstm_core_parameters(self):
        if self.lstm_model is not None:
            yield from self.lstm_model.lstm.parameters()
            # The separate gripper-past head (if any) lives on the LSTM side too
            # — include it so freeze_lstm() actually freezes everything in the
            # LSTM module that isn't the visual encoder.
            if self.lstm_model.gripper_past_head is not None:
                yield from self.lstm_model.gripper_past_head.parameters()

    def _lstm_pathway_parameters(self):
        """Params that get raw + α·dct in the post-warmup dual-backward path
        (when dct_loss_on_dp=False). LSTM core + DP-side hidden_vq +
        hidden_attention_gate + hidden_projection."""
        if self.lstm_model is not None:
            yield from self.lstm_model.lstm.parameters()
            if self.lstm_model.gripper_past_head is not None:
                yield from self.lstm_model.gripper_past_head.parameters()
        if self.hidden_vq is not None:
            yield from self.hidden_vq.parameters()
        if self.hidden_attention_gate is not None:
            yield from self.hidden_attention_gate.parameters()
        if self.hidden_projection is not None:
            yield from self.hidden_projection.parameters()

    def _dp_only_parameters(self):
        yield from self.obs_encoder.parameters()
        yield from self.model.parameters()
        if self.obs_projection is not None:
            yield from self.obs_projection.parameters()

    def freeze_lstm(self):
        for p in self._lstm_core_parameters():
            p.requires_grad_(False)

    def unfreeze_lstm(self):
        for p in self._lstm_core_parameters():
            p.requires_grad_(True)

    def freeze_dp(self):
        for p in self._dp_parameters():
            p.requires_grad_(False)

    def unfreeze_dp(self):
        for p in self._dp_parameters():
            p.requires_grad_(True)

    def get_parameter_groups(self, base_lr: float):
        lstm_lr = base_lr * self.lstm_lr_scale
        dp_params = [p for p in self._dp_parameters() if p.requires_grad]
        lstm_params = [p for p in self._lstm_core_parameters() if p.requires_grad]
        groups = []
        if dp_params:
            groups.append({"params": dp_params, "lr": base_lr})
        if lstm_params:
            groups.append({"params": lstm_params, "lr": lstm_lr})
        return groups

    # ------------------------------------------------------------------
    # Normalizer helpers
    # ------------------------------------------------------------------

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())
        try:
            device = next(self.parameters()).device
            self.normalizer.to(device)
        except StopIteration:
            pass

    def set_lstm_normalizer(self, normalizer: LinearNormalizer):
        """Set the normalizer used by the LSTM at rollout time. The workspace
        pulls it from ``dataset._lstm_normalizer`` (set during pre-encoding).

        We copy the params via ``load_state_dict`` (the LinearNormalizer's
        ``DictOfTensorMixin._load_from_state_dict`` rebuilds ``params_dict``
        on the fly) so the placeholder Module from ``__init__`` is mutated
        rather than replaced — keeping the policy's state_dict shape stable
        across save/resume cycles."""
        self._lstm_normalizer.load_state_dict(normalizer.state_dict())
        try:
            device = next(self.parameters()).device
            self._lstm_normalizer.to(device)
        except StopIteration:
            pass

    # ------------------------------------------------------------------
    # Episode reset (called at the start of each rollout)
    # ------------------------------------------------------------------

    def reset(self):
        self._lstm_hidden = None
        self._prev_action = None
        self._intermediates_updated = False
        self._last_decision_obs = None

    # ------------------------------------------------------------------
    # Past-reconstruction probe (for rollout-time visualization)
    # ------------------------------------------------------------------

    def extract_current_past_reconstruction(self):
        """Forward the LSTM's pretrained past heads on the *current* per-env
        hidden state and return the reconstructed past action trajectory in
        LSTM-normalised space. Cheap (just two MLPs + a DCT inverse), so safe
        to call at every rollout step.

        Returns
        -------
        past_pred_cont : torch.Tensor or None
            ``(B, past_chunk_H, continuous_action_dim)``. None when the hidden
            state hasn't been seeded yet (call after the first predict_action).
        past_pred_grip : torch.Tensor or None
            ``(B, past_chunk_H, gripper_dim)``. None when
            ``use_gripper_past_head=False`` on the pretrained LSTM.
            **Raw mode = logits** (apply sigmoid for prob-of-closed);
            **DCT/segment-pool mode = time-domain reconstruction.**
        """
        if self._lstm_hidden is None or self.lstm_model is None:
            return None, None
        # last-layer hidden state, (B, hidden_size)
        h_t = self._lstm_hidden[0][-1]

        inner = self.lstm_model.lstm
        from camp.model.memory.camp_memory import (
            _basis_n_coeffs, dct_inverse,
        )

        past_pred_cont = None
        if inner.use_past_head and inner.past_chunk_head is not None:
            with torch.no_grad():
                flat = inner.past_chunk_head(h_t)
            if inner.past_abstraction in ("dct", "segment_pool", "dft", "dwt"):
                n_coeffs = _basis_n_coeffs(inner.past_abstraction, inner.past_n_bases)
                coeffs = flat.view(-1, n_coeffs, inner.action_dim)
                past_pred_cont = dct_inverse(coeffs, inner._past_dct_basis)
            elif inner.past_abstraction == "raw":
                past_pred_cont = flat.view(-1, inner.past_chunk_H, inner.action_dim)
            # spatial_keypoint path is not supported for this probe — extremely rare
            # and would need keypoint-to-trajectory reconstruction here.

        past_pred_grip = None
        if (self.lstm_model.use_gripper_past_head
                and self.lstm_model.gripper_past_head is not None):
            with torch.no_grad():
                gflat = self.lstm_model.gripper_past_head(h_t)
            if self.lstm_model.gripper_past_abstraction in ("dct", "segment_pool"):
                gn = _basis_n_coeffs(self.lstm_model.gripper_past_abstraction,
                                     self.lstm_model.gripper_past_n_bases)
                gcoeffs = gflat.view(-1, gn, self.lstm_model.gripper_dim)
                past_pred_grip = dct_inverse(
                    gcoeffs, self.lstm_model._gripper_past_dct_basis)
            elif self.lstm_model.gripper_past_abstraction == "raw":
                past_pred_grip = gflat.view(
                    -1, self.lstm_model.past_chunk_H, self.lstm_model.gripper_dim)

        return past_pred_cont, past_pred_grip

    # ------------------------------------------------------------------
    # Diffusion sampling
    # ------------------------------------------------------------------

    def conditional_sample(
        self, condition_data, condition_mask,
        local_cond=None, global_cond=None, generator=None, **kwargs,
    ):
        model = self.model
        scheduler = self.noise_scheduler
        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator)
        scheduler.set_timesteps(self.num_inference_steps)
        for t in scheduler.timesteps:
            trajectory[condition_mask] = condition_data[condition_mask]
            model_output = model(
                trajectory, t, local_cond=local_cond, global_cond=global_cond)
            trajectory = scheduler.step(
                model_output, t, trajectory,
                generator=generator, **kwargs).prev_sample
        trajectory[condition_mask] = condition_data[condition_mask]
        return trajectory

    # ------------------------------------------------------------------
    # LSTM hidden — TRAINING (live forward over pre-encoded full episode)
    # ------------------------------------------------------------------

    def _extract_lstm_hidden_train(
        self,
        episode_obs_features: torch.Tensor,  # (B, T_max, obs_feature_dim)
        episode_action_norm: torch.Tensor,    # (B, T_max, lstm_action_dim) LSTM-normalised
        episode_len: torch.Tensor,            # (B,)
        chunk_start_idx: torch.Tensor,        # (B,)
    ) -> torch.Tensor:
        """Run the inner LSTM core live on pre-encoded episode features
        (with gradients through the recurrent weights), then gather the hidden
        state at ``chunk_start_idx`` per batch element."""
        assert self.lstm_model is not None
        B = episode_obs_features.shape[0]

        # The inner LSTM's "obs slot" is [features, gripper_cmd]; "action slot"
        # is the continuous part. The full LSTM action is stored as [cont, grip]
        # (see CAMPMemoryImage3D._split_action).
        Dc = self.lstm_continuous_action_dim
        cont = episode_action_norm[..., :Dc]
        grip = episode_action_norm[..., Dc:]
        lstm_obs_slot = torch.cat([episode_obs_features, grip], dim=-1)

        lstm_output, _ = self.lstm_model.lstm.extract_hidden_states(
            obs=lstm_obs_slot,
            actions=cont,
            lengths=episode_len,
            hidden_state=None,
        )  # (B, T_max, hidden_size)

        # Gather hidden state at chunk_start_idx (clamped to last valid step).
        max_idx = (episode_len - 1).unsqueeze(1)
        idx = chunk_start_idx.unsqueeze(1).clamp(max=max_idx).clamp(min=0)
        idx_exp = idx.unsqueeze(2).expand(B, 1, lstm_output.shape[2])
        hidden = torch.gather(lstm_output, 1, idx_exp).squeeze(1)
        return hidden

    # ------------------------------------------------------------------
    # LSTM hidden — ROLLOUT
    # ------------------------------------------------------------------

    def _build_lstm_obs_dict(self, raw_obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Build the LSTM obs dict ``{key: (B, 1, ...)}`` from the latest raw
        env obs ``{key: (B, ...)}`` — rgb in [0,1] is passed through; lowdim
        keys are LSTM-normalised."""
        assert self._lstm_normalizer is not None, (
            "Call set_lstm_normalizer() before rollout.")
        out: Dict[str, torch.Tensor] = {}
        for k in self.lstm_rgb_keys:
            out[k] = self._to_lstm_rgb_size(k, raw_obs_dict[k]).unsqueeze(1)   # (B, 1, C, H, W)
        for k in self.lstm_lowdim_keys:
            # Slice to the LSTM's declared width (DP obs may be wider — see
            # self.lstm_lowdim_dims). No-op when widths match.
            raw = raw_obs_dict[k][..., :self.lstm_lowdim_dims[k]].unsqueeze(1)  # (B, 1, D_lstm)
            out[k] = self._lstm_normalizer[k].normalize(raw)
        return out

    def _lstm_input_from_obs_action(
        self,
        lstm_obs_dict: Dict[str, torch.Tensor],
        prev_action_dp: torch.Tensor,                            # (B, 10) raw DP action
    ) -> torch.Tensor:
        """Compute the per-step input for the inner LSTM:
        ``[encoder_features, gripper_cmd, cont_action]`` (all LSTM-normalised
        where applicable)."""
        with torch.no_grad():
            features = self.lstm_model.encode_obs(lstm_obs_dict).squeeze(1)  # (B, obs_feat_dim)
        # Convert + normalise prev action
        prev_lstm = self._dp_action_to_lstm_action(prev_action_dp)            # (B, lstm_action_dim)
        prev_norm = self._lstm_normalizer["action"].normalize(
            prev_lstm.unsqueeze(1)).squeeze(1)
        Dc = self.lstm_continuous_action_dim
        cont = prev_norm[:, :Dc]
        grip = prev_norm[:, Dc:]
        return torch.cat([features, grip, cont], dim=-1).unsqueeze(1)         # (B, 1, input_dim)

    def _extract_lstm_hidden_rollout(self, raw_obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Step the inner LSTM once and return the (post-VQ/gate/projection-ready)
        hidden state. On the first call the LSTM is seeded with a zero input.
        When ``feed_intermediate_obs_to_lstm`` is on and the runner has already
        applied the intermediates, we just return the current hidden state."""
        assert self.lstm_model is not None
        assert self._lstm_normalizer is not None, "Call set_lstm_normalizer() before rollout."
        inner_lstm = self.lstm_model.lstm
        device = next(iter(raw_obs_dict.values())).device
        B = next(iter(raw_obs_dict.values())).shape[0]

        if next(self.lstm_model.parameters()).device != device:
            self.lstm_model = self.lstm_model.to(device)
        self.lstm_model.eval()

        if self._lstm_hidden is None:
            lstm_input = torch.zeros(B, 1, inner_lstm.input_dim, device=device)
            with torch.no_grad():
                lstm_out, (h_n, c_n) = inner_lstm.lstm(lstm_input, None)
                self._lstm_hidden = (h_n, c_n)
                hidden = lstm_out.squeeze(1)

        elif self._feed_intermediate_obs and self._intermediates_updated:
            hidden = self._lstm_hidden[0][-1]  # (B, hidden_size) — last layer
            self._intermediates_updated = False

        else:
            lstm_obs_dict = self._build_lstm_obs_dict(raw_obs_dict)
            lstm_input = self._lstm_input_from_obs_action(lstm_obs_dict, self._prev_action)
            with torch.no_grad():
                lstm_out, (h_n, c_n) = inner_lstm.lstm(lstm_input, self._lstm_hidden)
                self._lstm_hidden = (h_n, c_n)
                hidden = lstm_out.squeeze(1)

        return hidden

    # ------------------------------------------------------------------
    # Intermediate obs (called by the runner between DP decisions)
    # ------------------------------------------------------------------

    def update_lstm_with_intermediates(
        self,
        intermediate_obs_dict: Dict[str, torch.Tensor],   # {key: (B, n_action_steps, ...)} raw
        executed_actions: torch.Tensor,                    # (B, n_action_steps, 10) raw DP action
    ) -> None:
        """Step the LSTM at each SUB-STEP boundary of the just-executed chunk.

        A sub-step boundary is one LSTM step per ``s = action_step_subsample``
        raw control steps; within each chunk of ``n_action_steps`` raw actions
        the boundaries are at indices ``s-1, 2s-1, ..., n_action_steps-1``. At
        each boundary the LSTM input is the **same-step** pair
        ``(obs[T+i], action[T+i])`` — bit-identical to what the pretraining
        dataset emits at sub-step k via its symmetric ``[s-1::s]`` slice
        (i.e. ``(obs[s*(k+1)-1], action[s*(k+1)-1])``).

        For s=1 every i is a sub-step boundary, so this loops ``n_action_steps``
        times — same as the original per-raw-step behavior the s=1 pretrain
        path expects. For s>1 (e.g. s=4, n_action_steps=4) this loops exactly
        ONCE per chunk at ``i = s-1`` and feeds the pre-action obs at that
        boundary (= ``intermediate_obs[s-2]`` in the runner's POST-step buffer,
        which is the obs the env *had* at the moment of commanding the
        last action of the chunk).

        Conventions on the inputs:
          * ``intermediate_obs_dict[k]`` has shape ``(B, n_action_steps, ...)``
            and holds the env's POST-step obs after each of the executed
            actions, so ``intermediate_obs_dict[k][:, j]`` = obs after
            ``executed_actions[:, j]`` = obs[T + j + 1] (zero-indexed within
            the chunk; T is the time of the chunk's pre-decision).
          * ``self._last_decision_obs`` holds obs[T] = the pre-chunk decision
            obs (set by the immediately-preceding ``predict_action`` call).

        Therefore the pre-action obs of action ``i`` is:
            i == 0  -> ``self._last_decision_obs`` (= obs[T])
            i  > 0  -> ``intermediate_obs_dict[..., i - 1]`` (= obs[T + i])
        which is what the loop below picks. Pairing with
        ``executed_actions[..., i]`` (= action[T + i]) gives same-step
        ``(obs[T + i], action[T + i])`` — the invariant the pretrain matches.

        Requires ``feed_intermediate_obs_to_lstm=True``; the runner gates the
        call on that flag.
        """
        assert self.lstm_model is not None
        assert self._lstm_normalizer is not None
        assert self._last_decision_obs is not None, (
            "Call predict_action() before update_lstm_with_intermediates()")

        inner_lstm = self.lstm_model.lstm
        # Probe device from any key in the intermediate dict.
        any_im = next(iter(intermediate_obs_dict.values()))
        device = any_im.device
        n_steps = int(executed_actions.shape[1])
        s = int(self.lstm_action_step_subsample)
        # Indices within the chunk at which the LSTM steps (the LAST raw step
        # of each sub-chunk window). For s=1 → every i; for s>1 → s-1, 2s-1, ...
        sub_step_indices = list(range(s - 1, n_steps, s))
        if not sub_step_indices:
            # n_action_steps < s — no full sub-chunk completed this DP call.
            # Skip without setting _intermediates_updated so the next
            # predict_action falls through to the else branch as usual.
            return

        if next(self.lstm_model.parameters()).device != device:
            self.lstm_model = self.lstm_model.to(device)
        self.lstm_model.eval()

        with torch.no_grad():
            for i in sub_step_indices:
                # Pre-action obs at step i = obs[T+i]. See the docstring.
                obs_i: Dict[str, torch.Tensor] = {}
                for k in self.lstm_rgb_keys + self.lstm_lowdim_keys:
                    if i == 0:
                        obs_i[k] = self._last_decision_obs[k].unsqueeze(1)       # (B, 1, ...)
                    else:
                        obs_i[k] = intermediate_obs_dict[k][:, i - 1: i]         # (B, 1, ...)
                    if k in self.lstm_rgb_keys:
                        obs_i[k] = self._to_lstm_rgb_size(k, obs_i[k][:, 0]).unsqueeze(1)
                    if k in self.lstm_lowdim_keys:
                        # Slice to the LSTM's declared width before normalising
                        # (DP obs may be wider — see self.lstm_lowdim_dims).
                        obs_i[k] = self._lstm_normalizer[k].normalize(
                            obs_i[k][..., :self.lstm_lowdim_dims[k]])

                features = self.lstm_model.encode_obs(obs_i).squeeze(1)         # (B, obs_feat_dim)
                act_dp = executed_actions[:, i, :]                              # (B, 10)
                act_lstm = self._dp_action_to_lstm_action(act_dp)               # (B, lstm_action_dim)
                act_norm = self._lstm_normalizer["action"].normalize(
                    act_lstm.unsqueeze(1)).squeeze(1)
                Dc = self.lstm_continuous_action_dim
                cont = act_norm[:, :Dc]; grip = act_norm[:, Dc:]
                lstm_input = torch.cat([features, grip, cont], dim=-1).unsqueeze(1)
                _, (h_n, c_n) = inner_lstm.lstm(lstm_input, self._lstm_hidden)
                self._lstm_hidden = (h_n, c_n)

        self._intermediates_updated = True

    # ------------------------------------------------------------------
    # Predict action (inference / rollout)
    # ------------------------------------------------------------------

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """``obs_dict``: raw env obs from the runner — each value (B, To, ...)."""
        assert "past_action" not in obs_dict

        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        Da = self.action_dim
        To = self.n_obs_steps
        device = self.device
        dtype = self.dtype

        # Reset LSTM state if batch size changed
        if self._lstm_hidden is not None and self._lstm_hidden[0].size(1) != B:
            self.reset()

        # DP obs encoding
        this_nobs = dict_apply(
            nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)            # (B*To, obs_feat)
        nobs_features = nobs_features.reshape(B, To, -1)
        if self.obs_projection is not None:
            nobs_features = self.obs_projection(nobs_features)

        # LSTM hidden using RAW (un-DP-normalised) latest obs.
        raw_obs_latest = dict_apply(obs_dict, lambda x: x[:, -1, ...])
        # Restrict to LSTM obs keys (the runner provides all DP keys; LSTM only
        # consumes its own subset).
        raw_lstm_obs = {k: raw_obs_latest[k]
                        for k in self.lstm_rgb_keys + self.lstm_lowdim_keys}
        lstm_hidden = self._extract_lstm_hidden_rollout(raw_lstm_obs)

        if self._feed_intermediate_obs:
            self._last_decision_obs = dict_apply(raw_lstm_obs, lambda x: x.detach().clone())

        if self.hidden_vq is not None:
            lstm_hidden, _ = self.hidden_vq(lstm_hidden)
        if self.hidden_attention_gate is not None:
            if self.hidden_attention_gate.mode == "obs_conditioned":
                lstm_hidden = self.hidden_attention_gate(lstm_hidden, nobs_features[:, -1, :])
            else:
                lstm_hidden = self.hidden_attention_gate(lstm_hidden)
        if self.hidden_projection is not None:
            lstm_hidden = self.hidden_projection(lstm_hidden)

        lstm_features = lstm_hidden.unsqueeze(1).expand(B, To, -1)
        global_cond = torch.cat([nobs_features, lstm_features], dim=-1).reshape(B, -1)

        cond_data = torch.zeros((B, T, Da), device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        nsample = self.conditional_sample(
            cond_data, cond_mask, global_cond=global_cond, **self.kwargs)

        naction_pred = nsample[..., :Da]
        action_pred = self.normalizer["action"].unnormalize(naction_pred)
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:, start:end]
        self._prev_action = action[:, -1, :].detach()

        return {"action": action, "action_pred": action_pred}

    # ------------------------------------------------------------------
    # Training — compute loss
    # ------------------------------------------------------------------

    def compute_loss(self, batch):
        """Expected batch keys (from MemoryManipCAMPFinetuneDataset)::

            obs:                   dict[str, (B, H, *)] in DP shape_meta keys
            action:                (B, H, 10)            DP rot6d abs action
            episode_obs_features:  (B, T_max, obs_feature_dim)  pre-encoded
            episode_action_norm:   (B, T_max, lstm_action_dim)  LSTM-normalised
            chunk_start_idx:       (B,)
            episode_len:           (B,)

        Returns scalar (no DCT) or dict (DCT enabled), matching the PushT
        variant's contract that
        :meth:`TrainCAMPImageFinetuneWorkspace._compute_loss_and_backward`
        already understands.
        """
        assert "valid_mask" not in batch
        device = next(self.parameters()).device

        # LSTM core forward (with gradients) on pre-encoded episode features.
        lstm_hidden = self._extract_lstm_hidden_train(
            episode_obs_features=batch["episode_obs_features"],
            episode_action_norm=batch["episode_action_norm"],
            episode_len=batch["episode_len"],
            chunk_start_idx=batch["chunk_start_idx"],
        )

        # DP obs encoder + UNet forward.
        nobs = self.normalizer.normalize(batch["obs"])
        nactions = self.normalizer["action"].normalize(batch["action"])
        batch_size = nactions.shape[0]

        this_nobs = dict_apply(
            nobs,
            lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)
        nobs_features = nobs_features.reshape(batch_size, self.n_obs_steps, -1)
        if self.obs_projection is not None:
            nobs_features = self.obs_projection(nobs_features)

        lstm_feat = lstm_hidden.unsqueeze(1).expand(batch_size, self.n_obs_steps, -1)

        vq_loss = torch.tensor(0.0, device=device)
        if self.hidden_vq is not None:
            lstm_feat, vq_loss = self.hidden_vq(lstm_feat)
        if self.hidden_attention_gate is not None:
            if self.hidden_attention_gate.mode == "obs_conditioned":
                lstm_feat = self.hidden_attention_gate(lstm_feat, nobs_features)
            else:
                lstm_feat = self.hidden_attention_gate(lstm_feat)
        if self.hidden_projection is not None:
            lstm_feat = self.hidden_projection(lstm_feat)

        global_cond = torch.cat([nobs_features, lstm_feat], dim=-1).reshape(batch_size, -1)

        trajectory = nactions
        cond_data = trajectory
        condition_mask = self.mask_generator(trajectory.shape)

        noise = torch.randn(trajectory.shape, device=trajectory.device)
        bsz = trajectory.shape[0]
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (bsz,), device=trajectory.device,
        ).long()
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        loss_mask = ~condition_mask
        noisy_trajectory[condition_mask] = cond_data[condition_mask]

        pred = self.model(noisy_trajectory, timesteps, local_cond=None, global_cond=global_cond)

        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type: {pred_type}")

        loss = F.mse_loss(pred, target, reduction="none")
        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss_raw = loss.mean()
        if self.hidden_vq is not None:
            loss_raw = loss_raw + self.vq_loss_weight * vq_loss

        if not self.use_dct_loss:
            return loss_raw

        loss_dct = self._compute_dct_loss(
            pred=pred, noisy_trajectory=noisy_trajectory, timesteps=timesteps,
            trajectory=trajectory, loss_mask=loss_mask, pred_type=pred_type,
        )
        return {
            "loss_main": loss_raw,
            "loss_dct": self.dct_loss_weight * loss_dct,
            "loss_raw_value": loss_raw.detach(),
            "loss_dct_value": loss_dct.detach(),
            "vq_loss_value": (vq_loss.detach() if torch.is_tensor(vq_loss)
                              else torch.tensor(0.0, device=device)),
        }

    # ------------------------------------------------------------------
    # DCT loss helper (identical to the PushT variant)
    # ------------------------------------------------------------------

    def _compute_dct_loss(self, pred, noisy_trajectory, timesteps, trajectory, loss_mask, pred_type):
        if pred_type == "epsilon":
            alphas = self.noise_scheduler.alphas_cumprod.to(pred.device)
            alpha_prod_t = alphas[timesteps].view(-1, 1, 1)
            beta_prod_t = 1.0 - alpha_prod_t
            x_0_pred = (noisy_trajectory - beta_prod_t.sqrt() * pred) / alpha_prod_t.sqrt()
        elif pred_type == "sample":
            x_0_pred = pred
        else:
            raise ValueError(f"DCT loss does not support prediction_type={pred_type!r}")
        diff = (x_0_pred - trajectory) * loss_mask.type(pred.dtype)
        coeffs = dct_forward(diff, self._dct_basis)
        return (coeffs ** 2).mean()
