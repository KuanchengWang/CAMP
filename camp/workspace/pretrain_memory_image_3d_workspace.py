#!/usr/bin/env python3
"""
Pretraining loop for the 3D-workspace vision LSTM
(``CAMPMemoryImage3D``).

This is the 3D counterpart of ``pretrain_memory_image``.
Differences from the 2D loop:
  * the observation is the **vanilla-DP robomimic image obs set** — two camera
    streams + the low-dim proprio (``robot0_eef_pos``, ``robot0_eef_quat``,
    ``robot0_gripper_qpos``) — fed through the same robomimic encoder factory;
  * the model has TWO past heads — a DCT head over the continuous absolute-pose
    action ``[goal_pos(3), <orientation>]`` and a separate DCT head over the
    gripper command — so we build a past target for each and use
    :func:`compute_memory_loss_3d`;
  * ``shape_meta`` / ``rot_repr`` / ``gripper_dim`` / ``past_chunk_H`` come from
    the config; the action width is *derived* from ``rot_repr`` and
    ``shape_meta.action.shape`` is patched to match;
  * action-noise augmentation is applied to the continuous dims only (the
    gripper is a ±1 command — leave it clean).

The reusable bits of the 2D loop (logging, normalisation, the chunk-target
builders) are imported, not duplicated.

Entry points
------------
* hydra:   ``python train.py --config-name=pretrain_memory_image_3d memory_task=memory_manip_bench/uncover_blocks``
* CLI:     ``python -m camp.workspace.pretrain_memory_image_3d_workspace --config <yaml>``
"""
import argparse
import copy
import importlib
import os
import random
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
from pathlib import Path
from typing import Any, Dict, Optional


def _dataloader_worker_init(_worker_id: int) -> None:
    """Pin native thread pools inside each DataLoader worker.

    Why: imagecodecs (OpenJPEG / Jpeg2k / blosc) and OpenCV occasionally
    misbehave inside fork-based DataLoader workers — internal thread pools
    race with Python's GIL-released decode paths and either segfault or
    silently corrupt tensors via the shared-memory IPC path (the latter
    surfaced here as a 2^60 garbage value in `lengths`, then an IndexError
    inside build_past_chunk_targets). Pinning every native pool to one
    thread plus using forkserver (in the DataLoader kwargs) eliminates the
    race; per-batch cost is negligible because decode is already overlapped
    across N workers.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# --- reuse helpers from the 2D pretrain workspace ---------------------------
from camp.workspace.pretrain_memory_image_workspace import (
    _LogManager,
    _resolve_log_mode,
    _str2bool,                       # noqa: F401  (kept for CLI parity / callers)
    _normalize_batch,
    build_past_chunk_targets,
    build_future_chunk_targets,
)
from camp.dataset.memory_manip_memory_pretrain_dataset import (
    MemoryManipMemoryPretrainDataset,
    collate_fn_lstm_obs_dict,
    rot_repr_action_dim,
    DEFAULT_OBS_SHAPE_META,
)
from camp.model.memory.camp_memory_image_3d import (
    CAMPMemoryImage3D,
    compute_memory_loss_3d,
)


def _resolve_dataset_class(dotted_path: Optional[str]):
    from camp.common.legacy import remap_legacy_target
    dotted_path = remap_legacy_target(dotted_path)
    if not dotted_path:
        return MemoryManipMemoryPretrainDataset
    module_path, cls_name = dotted_path.rsplit('.', 1)
    return getattr(importlib.import_module(module_path), cls_name)


# ---------------------------------------------------------------------------
# Resume helpers
# ---------------------------------------------------------------------------
# Filename of the every-epoch "latest" checkpoint. Resume auto-discovers it.
_LATEST_CKPT_NAME = 'latest.pt'


def _capture_rng_state(loader_generator: Optional[torch.Generator] = None) -> Dict[str, Any]:
    """Snapshot every RNG that influences a training step, plus the
    DataLoader shuffle generator. Captured AFTER an epoch finishes so that
    restoring it on resume reproduces the next epoch's draws exactly.
    """
    state: Dict[str, Any] = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['torch_cuda'] = torch.cuda.get_rng_state_all()
    if loader_generator is not None:
        state['loader_generator'] = loader_generator.get_state()
    return state


def _restore_rng_state(state: Dict[str, Any], loader_generator: Optional[torch.Generator] = None) -> None:
    """Inverse of _capture_rng_state. Missing keys are tolerated for forward
    compatibility (e.g. an older checkpoint without a loader_generator).
    """
    if not state:
        return

    def _as_cpu_byte(t):
        # torch.set_rng_state / Generator.set_state / cuda.set_rng_state_all
        # all require a CPU torch.ByteTensor. When the checkpoint is loaded
        # with map_location=<cuda_device>, every tensor inside — including
        # these RNG states — lands on GPU as a cuda.ByteTensor. Coerce back.
        if isinstance(t, torch.Tensor):
            return t.cpu().to(torch.uint8)
        return t

    if 'python' in state:
        random.setstate(state['python'])
    if 'numpy' in state:
        np.random.set_state(state['numpy'])
    if 'torch' in state:
        torch.set_rng_state(_as_cpu_byte(state['torch']))
    if 'torch_cuda' in state and torch.cuda.is_available():
        try:
            cuda_state = state['torch_cuda']
            if isinstance(cuda_state, (list, tuple)):
                cuda_state = [_as_cpu_byte(s) for s in cuda_state]
            else:
                cuda_state = _as_cpu_byte(cuda_state)
            torch.cuda.set_rng_state_all(cuda_state)
        except Exception as e:
            print(f"[resume] warning: failed to restore CUDA RNG state ({e!r}); continuing.")
    if loader_generator is not None and 'loader_generator' in state:
        loader_generator.set_state(_as_cpu_byte(state['loader_generator']))


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    """Write to <path>.tmp then os.replace -> <path>. Guards against
    half-written checkpoints if training is killed mid-save."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _resolve_resume_path(args, output_dir: Path) -> Optional[Path]:
    """Decide which checkpoint to resume from. Priority:
      1. explicit `resume_path` arg (raises if it doesn't exist).
      2. legacy `resume_checkpoint` arg (raises if it doesn't exist).
      3. auto-discover `<output_dir>/latest.pt` when `resume` is truthy
         (the default). Returns None if absent — caller starts fresh.
    """
    explicit = getattr(args, 'resume_path', None) or getattr(args, 'resume_checkpoint', None)
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"resume_path={p} does not exist.")
        return p
    auto = bool(getattr(args, 'resume', True))
    if not auto:
        return None
    p = output_dir / _LATEST_CKPT_NAME
    return p if p.is_file() else None


def _build_checkpoint_payload(*, epoch, model, optimizer, scheduler, args,
                              shape_meta, best_val, best_epoch, val_loss,
                              val_metrics, rng_state, wandb_run_id) -> Dict[str, Any]:
    """Single source of truth for the checkpoint schema. Every save path
    (`best_model.pt`, `latest.pt`, the every-N epoch ckpt) writes this dict."""
    return {
        'epoch': int(epoch),
        'best_val': float(best_val),
        'best_epoch': int(best_epoch),
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict() if scheduler is not None else None,
        'val_loss': float(val_loss),
        'val_metrics': dict(val_metrics or {}),
        'args': {k: v for k, v in vars(args).items() if not k.startswith('_')},
        'shape_meta': shape_meta,
        'rng_state': rng_state,
        'wandb_run_id': wandb_run_id,
        'schema_version': 2,
    }


# ---------------------------------------------------------------------------
# One epoch (train or val)
# ---------------------------------------------------------------------------

def _build_nobs(model: CAMPMemoryImage3D, batch: Dict, normalizer, device) -> Dict[str, torch.Tensor]:
    """Build the encoder-input obs dict from a collated batch: rgb keys passed
    through in [0,1], low_dim keys normalised by their per-key normalizer."""
    nobs: Dict[str, torch.Tensor] = {}
    for k in model.rgb_keys:
        nobs[k] = batch[k].to(device)
    for k in model.lowdim_keys:
        nobs[k] = _normalize_batch(normalizer, batch[k].to(device), k)
    return nobs


def _run_epoch(
    model: CAMPMemoryImage3D,
    dataloader: DataLoader,
    normalizer: dict,
    device: str,
    epoch: int,
    *,
    train: bool,
    optimizer: Optional[torch.optim.Optimizer] = None,
    writer: SummaryWriter = None,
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
    gripper_past_consistency_n_steps=None,
    future_mode_cls_weight: float = 0.0,
    future_entropy_weight: float = 0.0,
    future_dct_basis: Optional[torch.Tensor] = None,
    future_dct_freq_decay: float = 0.0,
    action_noise_scale: float = 0.0,
    action_dropout_prob: float = 0.0,
    noise_warmup_ratio: float = 1.0,
) -> dict:
    model.train(mode=train)
    Dc = model.continuous_action_dim
    pastH = model.past_chunk_H
    totals = dict(loss=0.0, past_cont_mse=0.0, gripper_past_mse=0.0,
                  gripper_past_consistency=0.0, future_mse=0.0,
                  consistency_loss=0.0, l1_loss=0.0, vq_loss=0.0)
    n_batches = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    desc = f"Epoch {epoch} [{'Train' if train else 'Val'}]"
    with ctx:
        for batch_idx, batch in enumerate(tqdm(dataloader, desc=desc)):
            mask = batch['mask'].to(device).float()      # (B, T)
            lengths = batch['lengths']                   # CPU long
            nobs = _build_nobs(model, batch, normalizer, device)
            action_norm = _normalize_batch(normalizer, batch['action'].to(device), 'action')  # (B,T,action_dim)
            cont_norm, grip_norm = action_norm[..., :Dc], action_norm[..., Dc:]

            # --- continuous-dim noise augmentation (gripper left clean) ---
            if train and (action_noise_scale > 0.0 or action_dropout_prob > 0.0):
                _scale = action_noise_scale * noise_warmup_ratio
                _drop = action_dropout_prob * noise_warmup_ratio
                cont_noisy = cont_norm + (torch.randn_like(cont_norm) * _scale if _scale > 0.0 else 0.0)
                cont_input = cont_noisy
                if _drop > 0.0:
                    keep = (torch.rand(cont_norm.shape[0], cont_norm.shape[1], 1, device=device) >= _drop).float()
                    cont_input = cont_noisy * keep
                cont_for_target = cont_noisy
            else:
                cont_input = cont_for_target = cont_norm
            action_input = torch.cat([cont_input, grip_norm], dim=-1)

            # --- chunk targets ---
            # build_past_chunk_targets is the canary for a known shared-memory
            # race between cv2/imagecodecs/BLAS native threads and PyTorch's
            # forkserver DataLoader IPC (see _dataloader_worker_init's
            # docstring). When it triggers, the symptom is a ~2^60 garbage
            # index inside `gathered = action_norm_np[b, idx_clamped]` or one
            # of the masked writes that follow. Rate has been observed at
            # roughly once per hundreds of epochs even with thread pools
            # pinned to 1. Skip the offending batch and keep training instead
            # of crashing the run.
            lengths_np = lengths.numpy()
            try:
                ptc_np, pmask_np = build_past_chunk_targets(cont_for_target.detach().cpu().numpy(), lengths_np, pastH)
                past_target_grip = None
                if model.use_gripper_past_head:
                    ptg_np, _ = build_past_chunk_targets(grip_norm.detach().cpu().numpy(), lengths_np, pastH)
                future_target = future_mask_t = None
                if model.use_future_head:
                    fut_np, fut_mask_np = build_future_chunk_targets(
                        cont_norm.detach().cpu().numpy(), lengths_np, model.chunk_H)
            except (IndexError, RuntimeError) as _e:
                print(f"[epoch {epoch} batch {batch_idx}] skipping batch — "
                      f"shared-memory IPC race in build_*_chunk_targets: {_e!r}", flush=True)
                continue
            past_target_cont = torch.from_numpy(ptc_np).to(device)
            past_mask_t = torch.from_numpy(pmask_np).to(device)
            if model.use_gripper_past_head:
                past_target_grip = torch.from_numpy(ptg_np).to(device)
            if model.use_future_head:
                future_target = torch.from_numpy(fut_np).to(device)
                future_mask_t = torch.from_numpy(fut_mask_np).to(device)

            # --- forward + loss ---
            out = model(nobs, action_input, lengths=lengths)
            loss_dict = compute_memory_loss_3d(
                out, mask=mask,
                past_target_cont=past_target_cont, past_mask=past_mask_t, past_target_grip=past_target_grip,
                future_target=future_target, future_mask=future_mask_t,
                past_loss_weight=past_loss_weight, gripper_past_loss_weight=gripper_past_loss_weight,
                future_loss_weight=future_loss_weight,
                l1_on_hidden_state=l1_on_hidden_state, l1_weight=l1_weight,
                past_temporal_weight=past_temporal_weight, past_temporal_alpha=past_temporal_alpha,
                past_dct_basis=past_dct_basis, past_dct_freq_decay=past_dct_freq_decay,
                past_consistency_weight=past_consistency_weight, past_consistency_n_steps=past_consistency_n_steps,
                gripper_past_dct_basis=gripper_past_dct_basis, gripper_past_dct_freq_decay=gripper_past_dct_freq_decay,
                gripper_past_temporal_weight=gripper_past_temporal_weight,
                gripper_past_temporal_alpha=gripper_past_temporal_alpha,
                gripper_past_loss_type=gripper_past_loss_type,
                gripper_past_consistency_weight=gripper_past_consistency_weight,
                gripper_past_consistency_n_steps=gripper_past_consistency_n_steps,
                future_mode_cls_weight=future_mode_cls_weight, future_entropy_weight=future_entropy_weight,
                future_dct_basis=future_dct_basis, future_dct_freq_decay=future_dct_freq_decay,
            )
            loss = loss_dict['loss']
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            totals['loss'] += float(loss.item())
            totals['past_cont_mse'] += float(loss_dict['past_mse_loss'].item())
            totals['gripper_past_mse'] += float(loss_dict['gripper_past_mse_loss'].item())
            totals['gripper_past_consistency'] += float(loss_dict.get('gripper_past_consistency_loss', torch.tensor(0.0)).item())
            totals['future_mse'] += float(loss_dict['future_mse_loss'].item())
            totals['consistency_loss'] += float(loss_dict['consistency_loss'].item())
            totals['l1_loss'] += float(loss_dict['l1_loss'].item())
            totals['vq_loss'] += float(loss_dict['vq_loss'].item())
            n_batches += 1
            if train and writer is not None:
                gs = epoch * len(dataloader) + batch_idx
                writer.add_scalar('train/loss_step', float(loss.item()), gs)
                writer.add_scalar('train/past_cont_mse_step', float(loss_dict['past_mse_loss'].item()), gs)
                writer.add_scalar('train/gripper_past_mse_step', float(loss_dict['gripper_past_mse_loss'].item()), gs)
                writer.add_scalar('train/consistency_step', float(loss_dict['consistency_loss'].item()), gs)
                writer.add_scalar('train/l1_step', float(loss_dict['l1_loss'].item()), gs)
    return {k: v / max(n_batches, 1) for k, v in totals.items()}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

_DEFAULT_SHAPE_META = {
    'obs': copy.deepcopy(DEFAULT_OBS_SHAPE_META),   # vanilla-DP robomimic obs set
    'action': {'shape': [4]},                       # placeholder; overridden by rot_repr
}


def run_memory_pretrain_image_3d(args: argparse.Namespace):
    """Run 3D image-LSTM pretraining from a populated argparse.Namespace
    (also used by the hydra workspace below)."""
    # Seed every RNG up-front for reproducible model init / split / first-epoch
    # data order. On resume, we re-seed the same way here (so model construction
    # is identical) then overwrite all RNGs with the checkpoint's snapshot
    # below, just before the training loop starts.
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = args.device if torch.cuda.is_available() else 'cpu'

    shape_meta = copy.deepcopy(getattr(args, 'shape_meta', None) or _DEFAULT_SHAPE_META)
    gripper_dim = int(getattr(args, 'gripper_dim', 1))
    rot_repr = str(getattr(args, 'rot_repr', 'none'))
    # `pos_dim` controls the position-channel width — 3 by default (xyz);
    # set to 2 for the xy-only reconstruction mode. The full action width is
    # then `pos_dim + orient + gripper_dim` (rot_repr_action_dim only supports
    # pos=3, so we open-code the formula here).
    pos_dim = int(getattr(args, 'pos_dim', 3))
    if pos_dim < 1:
        raise ValueError(f"pos_dim must be >= 1, got {pos_dim}")
    action_dim = (pos_dim
                  + (rot_repr_action_dim(rot_repr, 0) - 3)  # = _ROT_WIDTH[rot_repr]
                  + gripper_dim)
    prev_ad = int(shape_meta.get('action', {}).get('shape', [action_dim])[0])
    if prev_ad != action_dim:
        print(f"[pos_dim={pos_dim}, rot_repr={rot_repr!r}] overriding shape_meta.action.shape "
              f"{[prev_ad]} -> {[action_dim]} "
              f"({pos_dim} pos + {action_dim - pos_dim - gripper_dim} orient + {gripper_dim} gripper)")
    shape_meta.setdefault('action', {})['shape'] = [action_dim]
    obs_shape_meta = shape_meta['obs']
    rgb_keys = [k for k, v in obs_shape_meta.items() if v.get('type', 'low_dim') == 'rgb']
    lowdim_keys = [k for k, v in obs_shape_meta.items() if v.get('type', 'low_dim') != 'rgb']
    past_chunk_H = int(getattr(args, 'past_chunk_H', 600))
    crop_shape = tuple(args.crop_shape) if isinstance(args.crop_shape, (list, tuple)) else args.crop_shape

    output_dir = Path(getattr(args, 'output_dir', None) or './outputs/camp_memory_image_3d')
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'config.yaml', 'w') as f:
        yaml.safe_dump({k: v for k, v in vars(args).items() if not k.startswith('_')}, f)

    print(f"\n{'='*70}\nTraining 3D Vision LSTM + (continuous-pose DCT past head + gripper DCT past head)\n{'='*70}")
    print(f"Device                : {device}")
    print(f"Dataset (hdf5)         : {getattr(args, 'hdf5_path', None)}")
    print(f"obs keys (rgb)         : {rgb_keys}")
    print(f"obs keys (low_dim)     : {lowdim_keys}")
    print(f"pos_dim / rot_repr     : {pos_dim} / {rot_repr}  (orientation channel = {action_dim - pos_dim - gripper_dim} dims)")
    print(f"action_dim / gripper   : {action_dim} / {gripper_dim}  (continuous={action_dim - gripper_dim})")
    print(f"crop_shape             : {crop_shape}")
    print(f"hidden_size / layers   : {args.hidden_size} / {args.num_layers}")
    print(f"past_chunk_H / n_bases : {past_chunk_H} / {args.past_n_bases}")
    if bool(getattr(args, 'use_gripper_past_head', True)):
        print(f"gripper past head      : ON  (n_bases={getattr(args, 'gripper_past_n_bases', None)}, abstraction={getattr(args, 'gripper_past_abstraction', 'dct')}, loss={getattr(args, 'gripper_past_loss_type', 'mse')})")
    else:
        print(f"gripper past head      : OFF (not reconstructing the past gripper command; it is still fed to the LSTM)")
    print(f"action_step_subsample  : {getattr(args, 'action_step_subsample', 1)}")
    print(f"Output                 : {output_dir}")

    # ---- Dataset --------------------------------------------------------
    DatasetCls = _resolve_dataset_class(getattr(args, 'dataset_class', None))
    print(f"\nLoading dataset... ({DatasetCls.__module__}.{DatasetCls.__name__})")
    # Extra dataset-specific kwargs (e.g. `pos_slice`, `raw_orientation_format`,
    # `gripper_index_in_raw`) the YAML can pass to the dataset constructor
    # without changing this workspace. Only datasets that accept these kwargs
    # (e.g. CustomReal3DLSTMImageDataset) will receive them — the sim dataset
    # never receives `dataset_kwargs` because the sim YAML doesn't set it.
    dataset_kwargs = dict(getattr(args, 'dataset_kwargs', None) or {})
    # `pos_dim` only goes to datasets that opt in (the sim dataset doesn't
    # accept it). We pass it via dataset_kwargs when != 3 (the formula default).
    if pos_dim != 3 and 'pos_dim' not in dataset_kwargs and 'pos_slice' not in dataset_kwargs:
        dataset_kwargs['pos_dim'] = pos_dim
    train_dataset = DatasetCls(
        hdf5_path=args.hdf5_path,
        obs_shape_meta=obs_shape_meta,
        val_ratio=float(getattr(args, 'val_ratio', 0.05)),
        seed=int(args.seed),
        max_train_episodes=getattr(args, 'max_train_episodes', None),
        action_step_subsample=int(getattr(args, 'action_step_subsample', 1)),
        rot_repr=rot_repr,
        gripper_dim=gripper_dim,
        abs_action_key=str(getattr(args, 'abs_action_key', 'actions_abs')),  # the LSTM trains on the ABSOLUTE action
        **dataset_kwargs,
    )
    # Trust the dataset's reported action_dim — it knows its actual pos_slice
    # width (e.g. when overridden via dataset_kwargs.pos_slice). Override the
    # workspace's `action_dim` + shape_meta if they disagree, instead of raising.
    ds_action_dim = int(getattr(train_dataset, 'action_dim', action_dim))
    if ds_action_dim != action_dim:
        print(f"[dataset.action_dim={ds_action_dim}] overriding workspace action_dim "
              f"{action_dim} -> {ds_action_dim} (the dataset's pos/orient/gripper widths "
              f"differ from the workspace's pos_dim={pos_dim}+rot_repr={rot_repr!r}+gripper_dim={gripper_dim} formula).")
        action_dim = ds_action_dim
        shape_meta['action']['shape'] = [action_dim]
    val_dataset = train_dataset.get_validation_dataset()
    print(f"Train episodes: {len(train_dataset)}  |  Val episodes: {len(val_dataset)}")

    nw = int(getattr(args, 'num_workers', 4))
    dl_extra = {}
    if nw > 0:
        # forkserver + per-worker native-thread pinning — see _dataloader_worker_init
        # for the rationale (fork-time imagecodecs/cv2 instability that corrupts
        # collated tensors via shared-memory IPC).
        dl_extra['multiprocessing_context'] = 'forkserver'
        dl_extra['worker_init_fn'] = _dataloader_worker_init
    # Dedicated CPU generator drives the train-loader shuffle. Persisted in
    # the resume checkpoint so the (B,T,...) batch order after resume matches
    # the no-interruption run exactly.
    loader_generator = torch.Generator(device='cpu')
    loader_generator.manual_seed(int(args.seed))
    train_loader = DataLoader(train_dataset, batch_size=int(args.batch_size), shuffle=True,
                              collate_fn=collate_fn_lstm_obs_dict, num_workers=nw,
                              pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0,
                              generator=loader_generator,
                              **dl_extra)
    val_loader = DataLoader(val_dataset, batch_size=int(args.batch_size), shuffle=False,
                            collate_fn=collate_fn_lstm_obs_dict, num_workers=nw,
                            pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0,
                            **dl_extra)

    # ---- Normalizer -----------------------------------------------------
    print("Computing normalizer...")
    normalizer = train_dataset.get_normalizer()
    torch.save(normalizer, output_dir / 'normalizer.pt')

    # ---- Model ----------------------------------------------------------
    model = CAMPMemoryImage3D(
        shape_meta=shape_meta,
        action_dim=action_dim,
        gripper_dim=gripper_dim,
        hidden_size=int(args.hidden_size),
        num_layers=int(args.num_layers),
        dropout=float(args.dropout),
        past_chunk_H=past_chunk_H,
        past_n_bases=int(args.past_n_bases),
        past_abstraction=str(getattr(args, 'past_abstraction', 'dct')),
        use_gripper_past_head=bool(getattr(args, 'use_gripper_past_head', True)),
        gripper_past_n_bases=getattr(args, 'gripper_past_n_bases', None),
        gripper_past_abstraction=str(getattr(args, 'gripper_past_abstraction', 'dct')),
        use_future_head=bool(getattr(args, 'use_future_head', False)),
        chunk_H=int(getattr(args, 'chunk_H', 16)),
        future_abstraction=str(getattr(args, 'future_abstraction', 'raw')),
        future_n_bases=int(getattr(args, 'future_n_bases', 32)),
        num_future_modes=int(getattr(args, 'num_future_modes', 1)),
        use_vq=bool(getattr(args, 'use_vq', False)),
        vq_n_codes=int(getattr(args, 'vq_n_codes', 512)),
        vq_commitment_weight=float(getattr(args, 'vq_commitment_weight', 0.25)),
        crop_shape=crop_shape,
        obs_encoder_group_norm=bool(getattr(args, 'obs_encoder_group_norm', True)),
        eval_fixed_crop=bool(getattr(args, 'eval_fixed_crop', True)),
        freeze_encoder=bool(getattr(args, 'freeze_encoder', False)),
        num_kp=int(getattr(args, 'num_kp', 32)),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params total / trainable: {n_params:,} / {n_train:,}")
    print(f"Visual+proprio feature dim: {model.obs_feature_dim}")
    print(f"Inner-LSTM input dim    : {model.lstm.input_dim}  (= encoder {model.obs_feature_dim} + gripper {gripper_dim} + cont-action {model.continuous_action_dim})")

    weight_decay = float(getattr(args, 'weight_decay', 1e-5))
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                                 lr=float(args.lr), weight_decay=weight_decay)
    print(f"weight_decay            : {weight_decay:g}")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6)

    # ---- Resume: load the checkpoint BEFORE wandb.init so we can reattach to
    # the prior wandb run (if any) instead of forking a fresh one. We then
    # restore model/optimizer/scheduler/RNG state just before the loop starts.
    resume_ckpt_path = _resolve_resume_path(args, output_dir)
    resume_ckpt: Optional[Dict[str, Any]] = None
    if resume_ckpt_path is not None:
        # Plain torch.load (no `weights_only=False`): that kwarg is torch>=1.13.
        # This codebase pins torch 1.12, where torch.load already loads
        # arbitrary pickle by default. Our own checkpoint files only contain
        # tensors + numpy/python RNG states + a dict of primitive `args`.
        resume_ckpt = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
        print(f"\n[resume] found checkpoint: {resume_ckpt_path} "
              f"(epoch={resume_ckpt.get('epoch')}, "
              f"best_val={resume_ckpt.get('best_val', resume_ckpt.get('val_loss', float('nan'))):.5f})")
    prior_wandb_run_id = resume_ckpt.get('wandb_run_id') if resume_ckpt is not None else None

    log_manager = _LogManager(
        log_mode=_resolve_log_mode(args),
        log_per_step=bool(getattr(args, 'log_per_step', True)),
        output_dir=output_dir,
        wandb_project=getattr(args, 'wandb_project', 'camp_memory_image_3d'),
        wandb_entity=getattr(args, 'wandb_entity', None),
        wandb_run_name=getattr(args, 'wandb_run_name', None),
        wandb_config={k: v for k, v in vars(args).items() if not k.startswith('_')},
        wandb_run_id=prior_wandb_run_id,
    )
    print(f"Logging mode            : {log_manager.mode} (per_step={log_manager.per_step})")

    past_abst = str(getattr(args, 'past_abstraction', 'dct'))
    past_dct_basis = getattr(model.lstm, '_past_dct_basis', None) if past_abst in ('dct', 'segment_pool', 'dft', 'dwt') else None
    grip_abst = str(getattr(args, 'gripper_past_abstraction', 'dct'))
    gripper_dct_basis = (getattr(model, '_gripper_past_dct_basis', None)
                         if (model.use_gripper_past_head and grip_abst in ('dct', 'segment_pool')) else None)
    future_abst = str(getattr(args, 'future_abstraction', 'raw'))
    future_dct_basis = getattr(model.lstm, '_future_dct_basis', None) if future_abst == 'dct' else None

    noise_warmup = int(getattr(args, 'action_noise_warmup', 0))
    common_loss_kwargs = dict(
        past_loss_weight=float(getattr(args, 'past_loss_weight', 1.0)),
        gripper_past_loss_weight=float(getattr(args, 'gripper_past_loss_weight', 1.0)),
        future_loss_weight=float(getattr(args, 'future_loss_weight', 1.0)),
        l1_on_hidden_state=bool(getattr(args, 'l1_on_hidden_state', False)),
        l1_weight=float(getattr(args, 'l1_weight', 0.0)),
        past_temporal_weight=str(getattr(args, 'past_temporal_weight', 'uniform')),
        past_temporal_alpha=float(getattr(args, 'past_temporal_alpha', 1.0)),
        past_dct_basis=past_dct_basis,
        past_dct_freq_decay=float(getattr(args, 'past_dct_freq_decay', 0.0)),
        past_consistency_weight=float(getattr(args, 'past_consistency_weight', 0.0)),
        past_consistency_n_steps=list(getattr(args, 'past_consistency_n_steps', [1]) or [1]),
        gripper_past_dct_basis=gripper_dct_basis,
        gripper_past_dct_freq_decay=float(getattr(args, 'gripper_past_dct_freq_decay', 0.0)),
        gripper_past_temporal_weight=str(getattr(args, 'gripper_past_temporal_weight', 'uniform')),
        gripper_past_temporal_alpha=float(getattr(args, 'gripper_past_temporal_alpha', 1.0)),
        gripper_past_loss_type=str(getattr(args, 'gripper_past_loss_type', 'mse')),
        gripper_past_consistency_weight=float(getattr(args, 'gripper_past_consistency_weight', 0.0)),
        gripper_past_consistency_n_steps=list(getattr(args, 'gripper_past_consistency_n_steps', []) or []) or None,
        future_mode_cls_weight=float(getattr(args, 'future_mode_cls_weight', 0.0)),
        future_entropy_weight=float(getattr(args, 'future_entropy_weight', 0.0)),
        future_dct_basis=future_dct_basis,
        future_dct_freq_decay=float(getattr(args, 'future_dct_freq_decay', 0.0)),
    )

    # ---- Periodic qualitative visualization ----
    viz_every = int(getattr(args, 'viz_every_n_epochs', 0))
    viz_num_episodes = int(getattr(args, 'viz_num_episodes', 2))
    viz_cameras = tuple(getattr(args, 'viz_cameras', ('agentview', 'frontview', 'sideview', 'birdview')))
    viz_image_size = int(getattr(args, 'viz_image_size', 256))
    viz_use_robosuite = bool(getattr(args, 'viz_use_robosuite', True))
    if viz_every > 0:
        print(f"qualitative viz        : every {viz_every} epochs, {viz_num_episodes} val eps, cameras={list(viz_cameras)}, robosuite={viz_use_robosuite}")

    best_val = float('inf'); best_epoch = 0
    n_epochs = int(args.num_epochs)
    start_epoch = 1
    # Auto-save every epoch if no explicit knob is set. Multiple-of-50 epoch
    # archive checkpoints are still emitted by `save_every_epochs` below.
    save_every_epochs = int(getattr(args, 'save_every_epochs', 50))
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt['model_state'])
        optimizer.load_state_dict(resume_ckpt['optimizer_state'])
        # Scheduler state is optional for back-compat with v1 checkpoints
        # written before resume support landed.
        sch_state = resume_ckpt.get('scheduler_state')
        if sch_state is not None:
            try:
                scheduler.load_state_dict(sch_state)
            except Exception as e:
                print(f"[resume] warning: scheduler state could not be restored ({e!r}); continuing with a fresh scheduler.")
        start_epoch = int(resume_ckpt['epoch']) + 1
        best_val = float(resume_ckpt.get('best_val', best_val))
        best_epoch = int(resume_ckpt.get('best_epoch', best_epoch))
        _restore_rng_state(resume_ckpt.get('rng_state') or {}, loader_generator=loader_generator)
        print(f"[resume] -> starting at epoch {start_epoch} "
              f"(best_val={best_val:.5f} @ epoch {best_epoch}; "
              f"prior val_loss={float(resume_ckpt.get('val_loss', float('nan'))):.5f})")
        if start_epoch > n_epochs:
            print(f"[resume] checkpoint already at/past num_epochs={n_epochs}; nothing to do.")
    print(f"\n{'='*70}\nTraining...\n{'='*70}\n")
    for epoch in range(start_epoch, n_epochs + 1):
        warmup_ratio = min(1.0, epoch / noise_warmup) if noise_warmup > 0 else 1.0
        train_m = _run_epoch(model, train_loader, normalizer, device, epoch, train=True,
                             optimizer=optimizer, writer=log_manager.step_writer,
                             action_noise_scale=float(getattr(args, 'action_noise_scale', 0.0)),
                             action_dropout_prob=float(getattr(args, 'action_dropout_prob', 0.0)),
                             noise_warmup_ratio=warmup_ratio, **common_loss_kwargs)
        val_m = _run_epoch(model, val_loader, normalizer, device, epoch, train=False, writer=None, **common_loss_kwargs)

        for split, m in (('train', train_m), ('val', val_m)):
            for k, v in m.items():
                log_manager.scalar_epoch(f'{split}/{k}', v, epoch)
        log_manager.scalar_epoch('lr', optimizer.param_groups[0]['lr'], epoch)
        log_manager.wandb_log({'epoch': epoch, **{f'train/{k}': v for k, v in train_m.items()},
                               **{f'val/{k}': v for k, v in val_m.items()}, 'lr': optimizer.param_groups[0]['lr']})
        print(f"\nEpoch {epoch}/{n_epochs} | Train past={train_m['past_cont_mse']:.5f} grip={train_m['gripper_past_mse']:.5f} cons={train_m['consistency_loss']:.5f} grip_cons={train_m['gripper_past_consistency']:.5f} "
              f"| Val past={val_m['past_cont_mse']:.5f} grip={val_m['gripper_past_mse']:.5f} cons={val_m['consistency_loss']:.5f} grip_cons={val_m['gripper_past_consistency']:.5f} | LR={optimizer.param_groups[0]['lr']:.2e}")

        # ---- qualitative viz: GT vs reconstructed xyz/gripper for a few val eps
        if viz_every > 0 and (epoch == 1 or epoch % viz_every == 0):
            try:
                from camp.visualization.memory_pretrain_viz_3d import (
                    visualize_pretrained_lstm_3d,
                )
                viz_imgs = visualize_pretrained_lstm_3d(
                    model=model, val_dataset=val_dataset, normalizer=normalizer,
                    device=device, n_episodes=viz_num_episodes,
                    hdf5_path=getattr(args, 'hdf5_path', None),
                    cameras=viz_cameras, image_size=viz_image_size,
                    use_robosuite_render=viz_use_robosuite, epoch=epoch,
                )
                if viz_imgs:
                    try:
                        import wandb  # noqa: WPS433  (only needed when logging images)
                        log_manager.wandb_log({
                            'epoch': epoch,
                            **{f'viz/{k}': wandb.Image(v) for k, v in viz_imgs.items()},
                        })
                    except Exception:
                        pass
                    # Save to disk as a sanity fallback (one PNG per image).
                    viz_dir = output_dir / 'viz' / f'epoch_{epoch:04d}'
                    viz_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        from PIL import Image as _PILImage
                        for k, v in viz_imgs.items():
                            _PILImage.fromarray(v).save(viz_dir / f'{k}.png')
                    except Exception as _e:
                        print(f"[viz] PIL save failed: {_e!r}")
            except Exception as _e:
                print(f"[viz] skipped at epoch {epoch}: {_e!r}")

        scheduler.step(val_m['loss'])

        # Update best-tracking FIRST so every checkpoint file written below
        # carries the same (correct) best_val/best_epoch.
        is_new_best = val_m['loss'] < best_val
        if is_new_best:
            best_val, best_epoch = val_m['loss'], epoch

        # Capture RNG AFTER scheduler step (which doesn't draw, but be future-
        # proof) and AFTER the epoch's last data/dropout/action-noise draws.
        # Restoring this snapshot at the start of epoch+1 makes the next epoch
        # bit-identical to the uninterrupted run.
        rng_state = _capture_rng_state(loader_generator=loader_generator)
        ckpt_payload = _build_checkpoint_payload(
            epoch=epoch, model=model, optimizer=optimizer, scheduler=scheduler,
            args=args, shape_meta=shape_meta,
            best_val=best_val, best_epoch=best_epoch,
            val_loss=val_m['loss'], val_metrics=val_m,
            rng_state=rng_state, wandb_run_id=log_manager.wandb_run_id,
        )
        # 1) latest.pt — atomic per-epoch checkpoint that auto-resume reads.
        _atomic_torch_save(ckpt_payload, output_dir / _LATEST_CKPT_NAME)
        # 2) best_model.pt — only when val improved this epoch.
        if is_new_best:
            _atomic_torch_save(ckpt_payload, output_dir / 'best_model.pt')
            print(f"  [*] Best model  val_loss={best_val:.5f}")
        # 3) checkpoint_epoch_XXXX.pt — periodic archive (every save_every_epochs).
        if save_every_epochs > 0 and epoch % save_every_epochs == 0:
            _atomic_torch_save(ckpt_payload, output_dir / f'checkpoint_epoch_{epoch:04d}.pt')

    print(f"\n{'='*70}\nDone. Best val_loss={best_val:.5f} @ epoch {best_epoch}\n{'='*70}")
    log_manager.close()


# ---------------------------------------------------------------------------
# Hydra workspace wrapper
# ---------------------------------------------------------------------------

from omegaconf import DictConfig, OmegaConf
from diffusion_policy.workspace.base_workspace import BaseWorkspace


class PretrainMemoryImage3DWorkspace(BaseWorkspace):
    """BaseWorkspace adapter for the 3D image-LSTM pretraining loop."""

    include_keys = ['epoch', 'global_step']

    def __init__(self, cfg: DictConfig, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

    def run(self):
        params = OmegaConf.to_container(self.cfg.memory_pretrain, resolve=True)
        if not params.get('output_dir'):
            params['output_dir'] = str(self.output_dir)
        params.setdefault('config', None)
        run_memory_pretrain_image_3d(argparse.Namespace(**params))


# ---------------------------------------------------------------------------
# Minimal CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="3D vision-LSTM pretraining")
    ap.add_argument('--config', type=str, required=True,
                    help="YAML with an 'memory_pretrain:' block (see "
                         "config/pretrain_memory_image_3d.yaml).")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    params = cfg.get('memory_pretrain', cfg)
    params.setdefault('config', a.config)
    run_memory_pretrain_image_3d(argparse.Namespace(**params))


if __name__ == '__main__':
    main()
