from typing import Optional, Dict
import glob
import logging
import os
import re

from diffusion_policy.common.checkpoint_util import (
    TopKCheckpointManager as _BaseTopKCheckpointManager,
)


class TopKCheckpointManager(_BaseTopKCheckpointManager):
    """Top-K checkpoint manager that tolerates triggers without the monitor key.

    When the trigger cadence is finer than the metric cadence (e.g.
    ``checkpoint_every_steps < val_every_steps``), the monitor key (e.g.
    ``val_loss`` / ``test_mean_score``) is missing on intermediate triggers.
    The base manager raises ``KeyError`` in that case. This subclass instead
    saves the checkpoint with a fallback filename and tracks those files
    separately, pruning to the most recent ``max_fallback`` so step-only
    checkpoints don't accumulate without bound.

    The fallback filename is controlled by ``fallback_format_str``. Default
    is epoch-based (``epoch={epoch:04d}.ckpt``); step-based workspaces (e.g.
    MemoryVLA) override it to ``step={global_step:08d}.ckpt`` via the yaml.

    ``max_fallback`` caps the number of step-only ckpts kept on disk. With
    47 GB / ckpt and a 500 GB cgroup limit, leaving this unbounded was the
    root cause of OOM-kill-during-save crashes — the new save's FSDP gather
    pushed the container over its limit while the page cache from prior
    saves had not yet been reclaimed. Default 3 leaves ~360 GB headroom.
    """

    def __init__(
        self,
        *args,
        fallback_format_str: str = 'epoch={epoch:04d}.ckpt',
        max_fallback: int = 3,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.fallback_format_str = fallback_format_str
        self.max_fallback = int(max_fallback)

    def get_ckpt_path(self, data: Dict[str, float]) -> Optional[str]:
        if self.k == 0:
            return None
        if self.monitor_key in data:
            return super().get_ckpt_path(data)
        try:
            new_path = os.path.join(
                self.save_dir, self.fallback_format_str.format(**data)
            )
        except (KeyError, IndexError):
            return None
        self._prune_fallback(keep_path=new_path)
        return new_path

    def _prune_fallback(self, keep_path: str) -> None:
        """Delete oldest fallback ckpts so at most ``max_fallback`` remain
        after the about-to-be-written ``keep_path``.

        Matches files whose names fit ``fallback_format_str`` with any field
        values. Uses a glob built by replacing ``{...}`` placeholders with
        ``*`` and a stricter regex to avoid catching unrelated files.
        """
        if self.max_fallback <= 0:
            return
        if not os.path.isdir(self.save_dir):
            return

        glob_pat = re.sub(r"\{[^}]*\}", "*", self.fallback_format_str)
        sentinel = "\x00"
        templated = re.sub(r"\{[^}]*\}", sentinel, self.fallback_format_str)
        regex_pat = re.escape(templated).replace(sentinel, r".*")
        regex = re.compile("^" + regex_pat + "$")

        candidates = []
        for p in glob.glob(os.path.join(self.save_dir, glob_pat)):
            if not regex.match(os.path.basename(p)):
                continue
            if os.path.abspath(p) == os.path.abspath(keep_path):
                continue
            candidates.append(p)

        candidates.sort(key=lambda p: os.path.getmtime(p))
        n_to_delete = max(0, len(candidates) + 1 - self.max_fallback)
        for p in candidates[:n_to_delete]:
            try:
                os.remove(p)
            except OSError as e:
                logging.warning(f"failed to prune fallback ckpt {p}: {e}")


# ---------------------------------------------------------------------------
# Stage-1 payload reconstruction from a Stage-2 checkpoint
# ---------------------------------------------------------------------------
def infer_memory_args_from_state_dict(state_dict, prefix="lstm_model.", action_dim=2, defaults=None):
    """Infer the ``CAMPMemoryImage`` constructor arguments from the weights of a
    memory module embedded (under ``prefix``) in a Stage-2 policy state dict:
    hidden size, number of layers, which heads exist and their chunk lengths /
    DCT bases, and whether the core has a VQ bottleneck. Anything that does not
    leave a trace in the weights (dropout, crop shape, ...) comes from ``defaults``.
    """
    core = prefix + "lstm."
    keys = [k for k in state_dict if k.startswith(core)]
    if core + "lstm.weight_hh_l0" not in state_dict:
        raise KeyError(f"no memory core found under {core!r}")
    args = dict(defaults or {})
    args["action_dim"] = int(action_dim)
    args["hidden_size"] = int(state_dict[core + "lstm.weight_hh_l0"].shape[1])
    args["num_layers"] = sum(1 for k in keys if k.startswith(core + "lstm.weight_hh_l"))

    def last_out(head):
        ws = [k for k in keys if k.startswith(core + head + ".") and k.endswith(".weight")]
        if not ws:
            return None
        ws.sort(key=lambda k: int(k[len(core + head) + 1:].split(".")[0]))
        return int(state_dict[ws[-1]].shape[0])

    out = last_out("past_chunk_head")
    args["use_past_head"] = out is not None
    if out is not None:
        if core + "_past_dct_basis" in state_dict:
            n, k = state_dict[core + "_past_dct_basis"].shape
            args.update(past_abstraction="dct", past_chunk_H=int(n), past_n_bases=int(k))
        else:
            args.update(past_abstraction="raw", past_chunk_H=out // int(action_dim))

    out = last_out("future_chunk_head")
    args["use_future_head"] = out is not None
    if out is not None:
        modes = last_out("future_mode_head") or 1
        args["num_future_modes"] = int(modes)
        if core + "_future_dct_basis" in state_dict:
            n, k = state_dict[core + "_future_dct_basis"].shape
            args.update(future_abstraction="dct", chunk_H=int(n), future_n_bases=int(k))
        else:
            args.update(future_abstraction="raw", chunk_H=out // (int(action_dim) * int(modes)))

    args["use_obs_head"] = any(k.startswith(core + "obs_head.") for k in keys)
    vq = [k for k in keys if k.startswith(core + "vq_layer.")]
    args["use_vq"] = bool(vq)
    if vq:
        emb = [k for k in vq if state_dict[k].ndim == 2]
        if emb:
            args["vq_n_codes"] = int(state_dict[emb[0]].shape[0])
    return args


def stage1_payload_from_stage2(model_state_dict, shape_meta, policy_cfg=None, prefix="lstm_model."):
    """Build the ``best_model.pt``-style payload a Stage-2 image policy expects
    from ``lstm_checkpoint_path``, using the memory weights the Stage-2 checkpoint
    already carries. Lets finetuned checkpoints be evaluated without the original
    Stage-1 file."""
    policy_cfg = dict(policy_cfg or {})
    action_dim = int(shape_meta["action"]["shape"][0])
    defaults = {
        "dropout": 0.1,
        "crop_shape": tuple(policy_cfg.get("crop_shape", (76, 76))),
        "obs_encoder_group_norm": bool(policy_cfg.get("obs_encoder_group_norm", True)),
        "num_kp": int(policy_cfg.get("num_kp", 32)),
    }
    args = infer_memory_args_from_state_dict(model_state_dict, prefix, action_dim, defaults)
    model_state = {k[len(prefix):]: v for k, v in model_state_dict.items() if k.startswith(prefix)}
    return {"model_state": model_state, "args": args, "shape_meta": shape_meta,
            "epoch": None, "synthesized_from_stage2": True}


_IMAGE_2D_POLICIES = ("camp.policy.camp_image_finetune_policy.CAMPImageFinetunePolicy",
                      "camp.policy.camp_image_policy.CAMPImagePolicy")


def ensure_stage1_checkpoint(cfg, payload, out_dir):
    """If ``cfg.policy.lstm_checkpoint_path`` does not exist on disk but the
    checkpoint's model state carries the memory weights, write a synthetic
    Stage-1 payload under ``out_dir`` and point every ``lstm_checkpoint_path``
    entry of ``cfg`` at it. Returns the new path, or None when nothing was needed."""
    import os
    import pathlib
    import torch
    from omegaconf import OmegaConf

    path = OmegaConf.select(cfg, "policy.lstm_checkpoint_path", default=None)
    if not path or os.path.exists(str(path)):
        return None
    sd = payload["state_dicts"]["model"]
    if not any(k.startswith("lstm_model.") for k in sd):
        return None
    target = str(OmegaConf.select(cfg, "policy._target_", default=""))
    if target not in _IMAGE_2D_POLICIES:
        raise FileNotFoundError(
            f"Stage-1 memory checkpoint {path!r} not found and rebuilding it from the "
            f"Stage-2 weights is only supported for {_IMAGE_2D_POLICIES}; got {target}. "
            f"Pass --override policy.lstm_checkpoint_path=<best_model.pt>.")
    shape_meta = OmegaConf.to_container(
        OmegaConf.select(cfg, "shape_meta") if OmegaConf.select(cfg, "shape_meta") is not None
        else cfg.policy.shape_meta, resolve=True)
    policy_cfg = OmegaConf.to_container(cfg.policy, resolve=True)
    stage1 = stage1_payload_from_stage2(sd, shape_meta, policy_cfg)
    new_path = pathlib.Path(out_dir) / "stage1_from_stage2.pt"
    torch.save(stage1, new_path)
    for key in ("lstm_checkpoint_path", "policy.lstm_checkpoint_path", "task.dataset.lstm_checkpoint_path"):
        if OmegaConf.select(cfg, key, default=None) is not None:
            OmegaConf.update(cfg, key, str(new_path), merge=True)
    print(f"[rollout] Stage-1 checkpoint {path!r} not found; rebuilt the memory module from the "
          f"Stage-2 weights -> {new_path} (args: {stage1['args']})")
    return new_path


def release_host_memory() -> None:
    """Return freed heap pages to the OS (glibc keeps them otherwise)."""
    import ctypes
    import gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # non-glibc platform: nothing to do
        pass


class LeanCheckpointMixin:
    """Checkpoint saving that does not grow host RSS.

    ``BaseWorkspace.save_checkpoint(use_thread=True)`` (the default) copies the
    whole payload to CPU and serialises it in a *new thread*. glibc gives each
    new thread its own malloc arena, and the ~4.5 GB of freed CPU buffers stayed
    resident in that arena after every save (+4 GB host RSS per checkpoint, which
    OOM-killed long runs). Saving synchronously in the main thread and trimming
    the heap afterwards keeps the process at its steady-state size. A save costs
    a few seconds every ``checkpoint_every`` epochs, which is negligible.
    """

    def save_checkpoint(self, path=None, tag="latest", exclude_keys=None,
                        include_keys=None, use_thread=False):
        out = super().save_checkpoint(path=path, tag=tag, exclude_keys=exclude_keys,
                                      include_keys=include_keys, use_thread=False)
        release_host_memory()
        return out
