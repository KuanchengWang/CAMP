"""
Vision-based CAMPMemory for 3D-workspace (robosuite / MuJoCo) tasks.

This is the 3D counterpart of ``camp_memory_image.CAMPMemoryImage``.
The 2D PushT variant fed the inner LSTM ``[encoded_image_{t-1}, agent_pos_{t-1},
action_{t-1}]`` and asked a DCT past head to reconstruct the full past action
trajectory.  Three things change for 3D manipulation:

  1. The observation is the **same set the vanilla DP robomimic image policy
     uses** — typically two camera streams (``agentview_image``,
     ``robot0_eye_in_hand_image``) plus the low-dim proprio
     ``robot0_eef_pos(3)``, ``robot0_eef_quat(4)``, ``robot0_gripper_qpos(2)``
     — all consumed by the *same* robomimic CNN/identity encoder factory as DP,
     which builds a VisualCore per rgb key and an identity per low_dim key and
     concatenates everything into one ``obs_feature_dim`` vector.

  2. The action is no longer 2-D.  We reconstruct the **absolute** end-effector
     pose trajectory — ``[goal_pos(3), <orientation>]`` (the continuous dims;
     the orientation channel is whatever the dataset emits — 0 dims if rotation
     is dropped, 4 for a sign-canonicalised quaternion, or 6 for the Zhou-et-al.
     6-D rep; raw absolute axis-angle is never used because of the θ=π antipodal
     ambiguity) — plus the **gripper** command, modelled by its *own* DCT head.
     ``continuous_action_dim = action_dim - gripper_dim`` adapts automatically;
     this module does not care which orientation representation was chosen.

  3. The gripper command of the previous step is concatenated onto the inner
     LSTM's "obs" slot (so the LSTM can reproduce the gripper trajectory) — it
     is "the last action" fed back as input, same spirit as the 2D model.  At
     step t the LSTM sees ``[encoder(obs_{t-1}), gripper_cmd_{t-1},
     cont_action_{t-1}]``.

Heads on the LSTM hidden state h_t:
    inner CAMPMemory.past_chunk_head  ->  DCT coeffs of the past
                                                  ``continuous_action`` trajectory
    gripper_past_head (added here)             ->  DCT coeffs of the past
                                                  ``gripper`` trajectory
    inner CAMPMemory.future_chunk_head ->  (optional) future action chunk

The visual encoder is created with the same robomimic factory as the vanilla DP
image policy so the LSTM feature space is aligned with DP at rollout time.
"""
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from camp.model.memory.camp_memory import (
    CAMPMemory,
    compute_memory_loss,
    build_dct_basis,
    build_segment_pool_basis,
    dct_inverse,
    _basis_n_coeffs,
)
# Reuse the exact robomimic-encoder builder used by the 2D variant / vanilla DP.
from camp.model.memory.camp_memory_image import build_obs_encoder


def _split_obs_keys(shape_meta: dict):
    rgb, low = [], []
    for k, v in shape_meta['obs'].items():
        (rgb if v.get('type', 'low_dim') == 'rgb' else low).append(k)
    return rgb, low


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class CAMPMemoryImage3D(nn.Module):
    """Vision LSTM with a continuous absolute-pose past head + a separate
    gripper past head, for 3D-workspace tasks, using the vanilla-DP robomimic
    observation set.

    Args
    ----
    shape_meta : dict
        Same ``shape_meta`` as the vanilla DP task config — ``shape_meta['obs']``
        is a ``{key: {'shape': [...], 'type': 'rgb'|'low_dim'}}`` dict (multiple
        rgb and multiple low_dim keys are fine).  ``shape_meta['action']['shape']``
        is the *full* action dim (continuous_action_dim + gripper_dim).
    action_dim, gripper_dim :
        ``continuous_action_dim = action_dim - gripper_dim``.
    hidden_size, num_layers, dropout : LSTM hyper-parameters.
    past_chunk_H, past_n_bases, past_abstraction : continuous past head.
    use_gripper_past_head : if False (default True), the model does NOT
        reconstruct the past gripper open/close command — no gripper past head
        is built, ``forward`` returns ``past_pred_grip = None``, and the loss
        drops the gripper term.  The gripper command of the previous step is
        still fed to the LSTM (it's part of "the last action").
    gripper_past_n_bases, gripper_past_abstraction : separate gripper past head
        (defaults: ``gripper_past_n_bases = past_n_bases``, abstraction 'dct').
        Ignored when ``use_gripper_past_head`` is False.
    use_future_head, chunk_H, future_abstraction, future_n_bases,
    num_future_modes : optional future action-chunk head (off by default).
    use_vq, vq_n_codes, vq_commitment_weight : optional VQ bottleneck.
    crop_shape, obs_encoder_group_norm, eval_fixed_crop, freeze_encoder,
    num_kp : visual-encoder options (forwarded to ``build_obs_encoder``).
    """

    def __init__(
        self,
        shape_meta: dict,
        action_dim: int = 10,
        gripper_dim: int = 1,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        # past heads
        past_chunk_H: int = 600,
        past_n_bases: int = 64,
        past_abstraction: str = 'dct',
        use_gripper_past_head: bool = True,
        gripper_past_n_bases: Optional[int] = None,
        gripper_past_abstraction: str = 'dct',
        # future head (optional)
        use_future_head: bool = False,
        chunk_H: int = 16,
        future_abstraction: str = 'raw',
        future_n_bases: int = 32,
        num_future_modes: int = 1,
        # VQ (optional)
        use_vq: bool = False,
        vq_n_codes: int = 512,
        vq_commitment_weight: float = 0.25,
        # visual encoder
        crop_shape: Tuple[int, int] = (76, 76),
        obs_encoder_group_norm: bool = True,
        eval_fixed_crop: bool = True,
        freeze_encoder: bool = False,
        num_kp: int = 32,
    ):
        super().__init__()

        # gripper_dim=0 disables the synthetic gripper input/output entirely
        # (no gripper channel in the LSTM "obs" slot, no gripper head). Use
        # this for datasets that have no gripper signal AND when you also
        # don't want to feed a constant-zero placeholder. Requires
        # use_gripper_past_head=False — guarded below.
        assert gripper_dim >= 0, "gripper_dim must be >= 0"
        assert action_dim > gripper_dim, "action_dim must exceed gripper_dim (need at least one continuous-action dim)"
        if gripper_dim == 0:
            assert not use_gripper_past_head, (
                "gripper_dim=0 implies no gripper signal — set use_gripper_past_head=False."
            )
        self.action_dim = action_dim
        self.gripper_dim = gripper_dim
        self.continuous_action_dim = action_dim - gripper_dim
        self.shape_meta = shape_meta
        self.rgb_keys, self.lowdim_keys = _split_obs_keys(shape_meta)

        # ---- Visual encoder (same robomimic factory as vanilla DP) ---------
        self.obs_encoder, self.obs_feature_dim = build_obs_encoder(
            shape_meta=shape_meta,
            crop_shape=crop_shape,
            obs_encoder_group_norm=obs_encoder_group_norm,
            eval_fixed_crop=eval_fixed_crop,
            num_kp=num_kp,
        )
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.obs_encoder.parameters():
                p.requires_grad = False

        # The inner LSTM's "obs" slot carries [encoder_features, gripper_cmd].
        lstm_obs_dim = self.obs_feature_dim + self.gripper_dim

        # ---- Inner shared LSTM + continuous past head (+ optional future) --
        self.lstm = CAMPMemory(
            obs_dim=lstm_obs_dim,
            action_dim=self.continuous_action_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            chunk_H=chunk_H,
            use_obs_head=False,
            use_future_head=use_future_head,
            num_future_modes=num_future_modes,
            future_abstraction=future_abstraction,
            future_n_bases=future_n_bases,
            use_past_head=True,
            past_chunk_H=past_chunk_H,
            past_abstraction=past_abstraction,
            past_n_bases=past_n_bases,
            action_only=False,
            use_vq=use_vq,
            vq_n_codes=vq_n_codes,
            vq_commitment_weight=vq_commitment_weight,
        )

        # ---- Separate gripper past head (optional) -------------------------
        self.use_gripper_past_head = bool(use_gripper_past_head)
        self.gripper_past_abstraction = gripper_past_abstraction
        g_n_bases = int(gripper_past_n_bases) if gripper_past_n_bases is not None else int(past_n_bases)
        self.gripper_past_n_bases = g_n_bases
        if self.use_gripper_past_head:
            if gripper_past_abstraction in ('dct', 'segment_pool'):
                g_n_coeffs = _basis_n_coeffs(gripper_past_abstraction, g_n_bases)
                B_g = (build_dct_basis(self.lstm.past_chunk_H, g_n_bases)
                       if gripper_past_abstraction == 'dct'
                       else build_segment_pool_basis(self.lstm.past_chunk_H, g_n_bases))
                self.register_buffer('_gripper_past_dct_basis', B_g)
                gripper_out = g_n_coeffs * self.gripper_dim
            elif gripper_past_abstraction == 'raw':
                self._gripper_past_dct_basis = None  # type: ignore[assignment]
                gripper_out = self.lstm.past_chunk_H * self.gripper_dim
            else:
                raise ValueError(
                    f"gripper_past_abstraction={gripper_past_abstraction!r} not supported "
                    "(use 'dct', 'segment_pool', or 'raw').")
            g_h = max(hidden_size * 2, gripper_out * 4)
            g_mid = max(g_h // 2, gripper_out)
            self.gripper_past_head = nn.Sequential(
                nn.Linear(hidden_size, g_h),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(g_h, g_mid),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(g_mid, gripper_out),
            )
        else:
            self.gripper_past_head = None
            self._gripper_past_dct_basis = None  # type: ignore[assignment]

        # ---- Exposed properties --------------------------------------------
        self.hidden_size = hidden_size
        self.chunk_H = chunk_H
        self.use_obs_head = False
        self.use_future_head = use_future_head
        self.use_past_head = True
        self.past_chunk_H = self.lstm.past_chunk_H

    # ------------------------------------------------------------------
    def encode_obs(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode the obs dict through the robomimic encoder.

        Args:
            obs: dict with one entry per ``shape_meta['obs']`` key, each
                 (B, T, ...).  RGB keys are expected in [0, 1] (they get mapped
                 to [-1, 1] here, matching DP's encoder input convention);
                 low_dim keys are expected already normalised.
        Returns:
            features: (B, T, obs_feature_dim).
        """
        any_key = self.rgb_keys[0] if self.rgb_keys else self.lowdim_keys[0]
        B, T = obs[any_key].shape[:2]
        enc_in: Dict[str, torch.Tensor] = {}
        for k in self.rgb_keys:
            x = obs[k] * 2.0 - 1.0
            enc_in[k] = x.reshape(B * T, *x.shape[2:])
        for k in self.lowdim_keys:
            x = obs[k]
            enc_in[k] = x.reshape(B * T, *x.shape[2:])
        if self.freeze_encoder:
            with torch.no_grad():
                feats = self.obs_encoder(enc_in)
        else:
            feats = self.obs_encoder(enc_in)
        return feats.reshape(B, T, -1)

    # ------------------------------------------------------------------
    def _split_action(self, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return action[..., :self.continuous_action_dim], action[..., self.continuous_action_dim:]

    def _gripper_past_from_hidden(self, lstm_output: torch.Tensor):
        if not self.use_gripper_past_head:
            return None, None
        B, T = lstm_output.shape[:2]
        flat = self.gripper_past_head(lstm_output)
        if self.gripper_past_abstraction in ('dct', 'segment_pool'):
            n_coeffs = _basis_n_coeffs(self.gripper_past_abstraction, self.gripper_past_n_bases)
            coeffs = flat.view(B, T, n_coeffs, self.gripper_dim)
            return dct_inverse(coeffs, self._gripper_past_dct_basis), coeffs
        pred = flat.view(B, T, self.past_chunk_H, self.gripper_dim)
        return pred, pred

    # ------------------------------------------------------------------
    def forward(
        self,
        obs: Dict[str, torch.Tensor],
        action: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        hidden_state=None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Full forward pass.

        Args:
            obs:     dict of (B, T, ...) tensors (rgb in [0,1], low_dim normalised).
            action:  (B, T, action_dim) normalised — last ``gripper_dim`` dims are
                     the gripper command, the rest the continuous absolute-pose action.
            lengths: (B,) episode lengths (packed-sequence LSTM).
            hidden_state: optional initial (h, c).

        Returns dict: lstm_output, past_pred_cont, past_coeffs_cont,
        past_pred_grip, past_coeffs_grip, future_pred, future_coeffs,
        future_mode_logits, vq_loss, obs_pred(None), hidden.
        """
        action_cont, gripper = self._split_action(action)
        feats = self.encode_obs(obs)                              # (B, T, Df)
        lstm_obs = torch.cat([feats, gripper], dim=-1)            # (B, T, Df + Dg)

        (obs_pred, future_pred, past_pred_cont, hidden, lstm_output,
         vq_loss, past_coeffs_cont, future_mode_logits, future_coeffs) = self.lstm.forward(
            obs=lstm_obs, actions=action_cont, lengths=lengths, hidden_state=hidden_state)

        past_pred_grip, past_coeffs_grip = self._gripper_past_from_hidden(lstm_output)

        return {
            'lstm_output': lstm_output,
            'past_pred_cont': past_pred_cont,
            'past_coeffs_cont': past_coeffs_cont,
            'past_pred_grip': past_pred_grip,
            'past_coeffs_grip': past_coeffs_grip,
            'future_pred': future_pred,
            'future_coeffs': future_coeffs,
            'future_mode_logits': future_mode_logits,
            'vq_loss': vq_loss,
            'obs_pred': obs_pred,
            'hidden': hidden,
        }

    # ------------------------------------------------------------------
    def predict(self, obs, action, lengths=None, hidden_state=None):
        with torch.no_grad():
            return self.forward(obs, action, lengths=lengths, hidden_state=hidden_state)

    def extract_hidden_states(self, obs, action, lengths=None, hidden_state=None):
        """Per-step LSTM hidden states (for stitching into DP)."""
        action_cont, gripper = self._split_action(action)
        feats = self.encode_obs(obs)
        lstm_obs = torch.cat([feats, gripper], dim=-1)
        return self.lstm.extract_hidden_states(
            obs=lstm_obs, actions=action_cont, lengths=lengths, hidden_state=hidden_state)

    def reset(self):
        self.lstm.reset()


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def compute_memory_loss_3d(
    model_out: Dict[str, Optional[torch.Tensor]],
    *,
    mask: torch.Tensor,                       # (B, T) episode-validity mask
    past_target_cont: torch.Tensor,           # (B, T, past_chunk_H, Dc)
    past_mask: torch.Tensor,                  # (B, T, past_chunk_H)
    past_target_grip: Optional[torch.Tensor] = None,   # (B, T, past_chunk_H, Dg) — None if no gripper head
    future_target: Optional[torch.Tensor] = None,
    future_mask: Optional[torch.Tensor] = None,
    past_loss_weight: float = 1.0,
    gripper_past_loss_weight: float = 1.0,
    future_loss_weight: float = 1.0,
    l1_on_hidden_state: bool = False,
    l1_weight: float = 0.0,
    past_temporal_weight: str = 'uniform',
    past_temporal_alpha: float = 1.0,
    past_dct_basis: Optional[torch.Tensor] = None,
    past_dct_freq_decay: float = 0.0,
    past_consistency_weight: float = 0.0,
    past_consistency_n_steps=None,
    gripper_past_dct_basis: Optional[torch.Tensor] = None,
    gripper_past_dct_freq_decay: float = 0.0,
    gripper_past_temporal_weight: str = 'uniform',
    gripper_past_temporal_alpha: float = 1.0,
    gripper_past_loss_type: str = 'mse',
    gripper_past_consistency_weight: float = 0.0,
    gripper_past_consistency_n_steps: Optional[List[int]] = None,
    future_mode_cls_weight: float = 0.0,
    future_entropy_weight: float = 0.0,
    future_dct_basis: Optional[torch.Tensor] = None,
    future_dct_freq_decay: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Combined loss = continuous-pose past head (DCT) + gripper past head (DCT)
    + optional future head + L1-on-hidden + temporal-consistency (continuous).

    The continuous part reuses ``compute_memory_loss`` verbatim; the
    gripper part is a small masked MSE on its own DCT reconstruction (optionally
    in coefficient space when ``gripper_past_dct_freq_decay > 0``)."""
    device = mask.device
    mask_f = mask.float()

    cont = compute_memory_loss(
        obs_pred=None, obs_target=None, obs_mask=mask_f,
        future_pred=model_out.get('future_pred'),
        future_target=future_target,
        future_mask=future_mask,
        past_pred=model_out['past_pred_cont'],
        past_target=past_target_cont,
        past_mask=past_mask,
        lstm_output=model_out.get('lstm_output'),
        l1_on_hidden_state=l1_on_hidden_state,
        l1_weight=l1_weight,
        obs_loss_weight=0.0,
        future_loss_weight=future_loss_weight,
        past_loss_weight=past_loss_weight,
        past_temporal_weight=past_temporal_weight,
        past_temporal_alpha=past_temporal_alpha,
        past_dct_basis=past_dct_basis,
        past_dct_freq_decay=past_dct_freq_decay,
        past_pred_coeffs=model_out.get('past_coeffs_cont'),
        past_consistency_weight=past_consistency_weight,
        past_consistency_n_steps=past_consistency_n_steps,
        vq_loss=model_out.get('vq_loss'),
        future_mode_logits=model_out.get('future_mode_logits'),
        future_mode_cls_weight=future_mode_cls_weight,
        future_entropy_weight=future_entropy_weight,
        future_dct_basis=future_dct_basis,
        future_dct_freq_decay=future_dct_freq_decay,
        future_pred_coeffs=model_out.get('future_coeffs'),
    )

    grip_pred = model_out.get('past_pred_grip')                   # (B, T, pH, Dg) or None
    if grip_pred is None or past_target_grip is None:
        # No gripper past head (use_gripper_past_head=False).
        gripper_mse = torch.tensor(0.0, device=device)
    elif gripper_past_loss_type == 'bce':
        # Binary cross-entropy on a binary {-1, +1} -> {0, 1} target. Used when
        # `gripper_past_abstraction='raw'` and the gripper command is genuinely
        # binary (the typical robosuite case). `grip_pred` is interpreted as raw
        # logits; sigmoid is fused into the loss via BCEWithLogits.
        m_pos = past_mask.unsqueeze(-1).expand_as(grip_pred)
        bin_target = (past_target_grip > 0).float()
        bce = F.binary_cross_entropy_with_logits(grip_pred, bin_target, reduction='none') * m_pos
        gripper_mse = bce.sum() / (m_pos.sum() + 1e-8)
    else:
        grip_coeffs = model_out.get('past_coeffs_grip')
        m_pos = past_mask.unsqueeze(-1).expand_as(grip_pred)
        if (grip_coeffs is not None and grip_coeffs.dim() == 4
                and gripper_past_dct_basis is not None and gripper_past_dct_freq_decay > 0.0):
            from camp.model.memory.camp_memory import dct_forward
            basis = gripper_past_dct_basis.to(device)
            coeffs_target = dct_forward(past_target_grip * m_pos, basis)
            K = grip_coeffs.shape[2]
            k_idx = torch.arange(K, device=device, dtype=grip_pred.dtype)
            freq_w = torch.exp(-gripper_past_dct_freq_decay * k_idx / max(K - 1, 1))
            freq_w = freq_w * K / freq_w.sum()
            m_t = past_mask.any(dim=2).float().unsqueeze(-1).unsqueeze(-1)
            sq = (grip_coeffs - coeffs_target).pow(2) * freq_w.view(1, 1, K, 1)
            gripper_mse = (sq * m_t).sum() / (m_t.sum() * K * grip_pred.shape[-1] + 1e-8)
        else:
            sq = (grip_pred - past_target_grip).pow(2) * m_pos
            if gripper_past_temporal_weight != 'uniform':
                pH = grip_pred.shape[2]
                k = torch.arange(pH, device=device, dtype=grip_pred.dtype)
                if gripper_past_temporal_weight == 'linear':
                    w = 1.0 + gripper_past_temporal_alpha * k / max(pH - 1, 1)
                elif gripper_past_temporal_weight == 'exponential':
                    w = torch.exp(gripper_past_temporal_alpha * k / max(pH - 1, 1))
                else:
                    raise ValueError(f"Unknown gripper_past_temporal_weight: {gripper_past_temporal_weight!r}")
                sq = sq * w.view(1, 1, pH, 1)
            gripper_mse = sq.sum() / (m_pos.sum() + 1e-8)

    # Multi-step temporal consistency on the gripper head — mirrors the
    # continuous-head consistency (see compute_memory_loss): two
    # predictions made N steps apart at offsets (k, k+N) refer to the same
    # underlying past action a_{t-1-k}, so they must agree numerically. We
    # apply this directly on `grip_pred`, which is in:
    #   * raw {-1,+1}-target space when gripper_past_loss_type='mse'
    #   * raw logit space          when gripper_past_loss_type='bce'
    # In either case MSE on `grip_pred` pushes the two slots toward the same
    # value, which is what we want — no sigmoid needed.
    gripper_consistency = torch.tensor(0.0, device=device)
    if (grip_pred is not None
            and gripper_past_consistency_weight > 0.0
            and grip_pred.shape[1] > 1):
        pastH = grip_pred.shape[2]
        Dg = grip_pred.shape[3]
        T_seq = grip_pred.shape[1]
        n_steps_list = (gripper_past_consistency_n_steps
                        if gripper_past_consistency_n_steps
                        else (past_consistency_n_steps or [1]))
        n_terms = 0
        for N in n_steps_list:
            if N <= 0 or N >= pastH or N >= T_seq:
                continue
            pred_t  = grip_pred[:, :-N, :pastH - N, :]
            pred_tN = grip_pred[:, N:,  N:pastH,    :]
            if past_mask is not None and past_mask.dim() == 3:
                m_c = (past_mask[:, :-N, :pastH - N]
                       * past_mask[:, N:, N:pastH]).unsqueeze(-1)
            elif past_mask is not None:
                m_c = (past_mask[:, :-N]
                       * past_mask[:, N:]).unsqueeze(-1).unsqueeze(-1)
            else:
                m_c = torch.ones(pred_t.shape[:3] + (1,), device=device)
            sq_cons = (pred_t - pred_tN).pow(2) * m_c
            gripper_consistency = gripper_consistency + sq_cons.sum() / (m_c.sum() * Dg + 1e-8)
            n_terms += 1
        if n_terms > 1:
            gripper_consistency = gripper_consistency / n_terms

    total = (cont['loss']
             + gripper_past_loss_weight * gripper_mse
             + gripper_past_consistency_weight * gripper_consistency)
    if not total.requires_grad:
        total = total.requires_grad_()

    out = dict(cont)
    out['loss'] = total
    out['gripper_past_mse_loss'] = gripper_mse
    out['gripper_past_consistency_loss'] = gripper_consistency
    out['past_cont_mse_loss'] = cont['past_mse_loss']
    return out
