if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import os
import copy
import random

import hydra
import torch
import numpy as np
import wandb
import tqdm
import shutil
import pathlib
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from diffusion_policy.workspace.base_workspace import BaseWorkspace


def _dataloader_worker_init(_worker_id: int) -> None:
    """Pin native thread pools inside each forked/forkserver DataLoader worker.

    Why: imagecodecs (OpenJPEG / JPEG2k) and OpenCV occasionally segfault inside
    fork-based DataLoader workers when their internal thread pools race with
    Python's GIL-released decode paths. Pinning both to a single thread
    eliminates the race entirely, at negligible per-batch cost (decode is
    already overlapped across N workers).
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass
from camp.policy.camp_image_finetune_policy import (
    CAMPImageFinetunePolicy,
)
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from camp.common.checkpoint_util import TopKCheckpointManager, LeanCheckpointMixin
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.common.lr_scheduler import get_scheduler

OmegaConf.register_new_resolver("eval", eval, replace=True)


class TrainCAMPImageFinetuneWorkspace(LeanCheckpointMixin, BaseWorkspace):
    """
    Workspace for vision-based Diffusion Policy with a **finetunable**
    pretrained CAMPMemoryImage.

    Schedule (warm-up, then joint): the memory core stays frozen for the first
    ``freeze_lstm_epochs`` epochs while the diffusion policy adapts to it, then
    both are trained together with the memory at ``lstm_lr_scale`` × the policy
    learning rate.

    Key differences from TrainCAMPImageWorkspace (frozen):
        - LSTM core parameters receive a separate (lower) learning rate.
        - The warm-up schedule freezes / unfreezes the memory per epoch.
        - Dataset provides full episode data for the live LSTM forward pass.
    """

    include_keys = ["global_step", "epoch"]

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.model: CAMPImageFinetunePolicy
        self.model = hydra.utils.instantiate(cfg.policy)

        self.ema_model: CAMPImageFinetunePolicy = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)

        # ---- Optimizer with separate LSTM learning rate ----------------
        base_lr = cfg.optimizer.lr
        lstm_lr_scale = float(getattr(cfg, "lstm_lr_scale", 1.0))

        if (hasattr(self.model, "get_parameter_groups")
                and lstm_lr_scale != 1.0):
            param_groups = self.model.get_parameter_groups(base_lr)
            opt_cfg = OmegaConf.to_container(cfg.optimizer, resolve=True)
            opt_cfg.pop("lr", None)
            opt_cfg.pop("_target_", None)
            self.optimizer = torch.optim.AdamW(param_groups, **opt_cfg)
            print(f"Using separate LSTM lr scale: {lstm_lr_scale} "
                  f"(LSTM lr = {base_lr * lstm_lr_scale:.2e})")
        else:
            self.optimizer = hydra.utils.instantiate(
                cfg.optimizer, params=self.model.parameters())

        self.global_step = 0
        self.epoch = 0

    # ------------------------------------------------------------------
    # Loss + backward.
    #
    # Routing semantics:
    #   Warm-up (LSTM core fully frozen — detected by checking
    #   _lstm_core_parameters().requires_grad):
    #     → DCT is suppressed entirely. All trainable params (DP +
    #       hidden_vq + hidden_attention_gate + hidden_projection) get
    #       only raw_loss. This keeps the warm-up identical to
    #       use_dct_loss=False, which is the only way to avoid the DCT
    #       gradient leaking into the projection modules (the LSTM core
    #       it was meant to shape is frozen).
    #
    #   Post warm-up (LSTM core trainable):
    #     use_dct_loss=False              standard single backward
    #       → all trainable params get raw_loss
    #
    #     use_dct_loss=True, dct_loss_on_dp=True       single backward
    #       → all trainable params get raw_loss + α·dct_loss
    #
    #     use_dct_loss=True, dct_loss_on_dp=False      DUAL backward
    #       → DP-only params (UNet, obs_encoder, obs_projection)   ← raw_loss
    #       → LSTM-pathway params (LSTM core + hidden_vq +
    #         hidden_attention_gate + hidden_projection)            ← raw + α·dct
    # ------------------------------------------------------------------
    def _resolve_lstm_normalizer(self, dataset):
        """Pick & validate the LSTM normalizer for `set_lstm_normalizer`.

        Returns either the dataset's pretrained-LSTM normalizer, or `None`
        when the policy has no LSTM at all (no ckpt loaded) — in which case
        callers should skip set_lstm_normalizer entirely.

        Raises RuntimeError when the policy DOES have an LSTM but:
          * `dataset._lstm_normalizer` is missing or None, OR
          * the normalizer's `action` scale-dim doesn't match the policy's
            `lstm_action_dim` (= rot_repr_action_dim(rot_repr, gripper_dim)).

        Background: the DP normalizer is NOT a valid fallback. Its `action`
        key is fit on the DP rot6d action (10-dim) while the LSTM was
        pretrained with a different rot_repr action (4 for 'none', 8 for
        'quat', 10 for 'rot6d'). The old "fall through to the DP
        normalizer" path silently mis-scaled the LSTM's action input at
        rollout — visible only as degraded performance.
        """
        if getattr(self.model, "lstm_model", None) is None:
            # No pretrained LSTM in the policy → no LSTM normalizer needed.
            return None
        lstm_norm = getattr(dataset, "_lstm_normalizer", None)
        if lstm_norm is None:
            raise RuntimeError(
                f"LSTM-finetune workspace requires `dataset._lstm_normalizer` "
                f"to be set with the pretrained-LSTM normalizer state. "
                f"Dataset class {type(dataset).__name__!r} did not provide "
                f"one. Load `<lstm_ckpt_dir>/normalizer.pt` and expose it as "
                f"`self._lstm_normalizer` in your dataset's __init__ — see "
                f"`camp.dataset."
                f"robomimic_3d_lstm_image_finetune_dataset.py` for a "
                f"reference implementation."
            )
        # Shape-validate the 'action' key, which is the one that would silently
        # mis-scale if e.g. the DP normalizer was plumbed in by mistake.
        try:
            actual_dim = int(
                lstm_norm["action"].params_dict["scale"].numel())
        except (KeyError, AttributeError) as e:
            raise RuntimeError(
                f"`dataset._lstm_normalizer` has no usable 'action' entry "
                f"({e!r}). Expected a LinearNormalizer with an 'action' "
                f"SingleField fit on the LSTM's rot_repr action."
            ) from e
        # 3D policies expose the memory's action layout explicitly; the 2D
        # policies use the DP action for the memory, so read it off the module.
        expected_dim = getattr(self.model, "lstm_action_dim", None)
        if expected_dim is None:
            expected_dim = getattr(self.model.lstm_model, "action_dim", None)
        if expected_dim is not None and actual_dim != int(expected_dim):
            raise RuntimeError(
                f"LSTM normalizer 'action' scale dim mismatch: got "
                f"{actual_dim}, expected {int(expected_dim)} "
                f"(= rot_repr_action_dim for rot_repr="
                f"{getattr(self.model, 'lstm_rot_repr', None)!r}, "
                f"gripper_dim={getattr(self.model, 'lstm_gripper_dim', None)}). This usually "
                f"means the DP normalizer (e.g. 10-dim rot6d action) was "
                f"plumbed into the LSTM-normalizer slot. Make sure "
                f"`dataset._lstm_normalizer` was loaded from the LSTM "
                f"pretraining run (`<lstm_ckpt_dir>/normalizer.pt`), not "
                f"from `dataset.get_normalizer()`."
            )
        return lstm_norm

    def _compute_loss_and_backward(
        self,
        batch,
        accumulate_every: int,
    ) -> dict:
        """Compute the policy loss and route gradients per the routing table
        above. Returns logging dict with float values:
          'total_loss': what was actually back-propagated (raw, or raw + α·dct)
          'loss_raw' / 'loss_dct': only when DCT loss is enabled (logged even
              when DCT is suppressed during warm-up, for monitoring).
        """
        result = self.model.compute_loss(batch)

        # use_dct_loss=False: model returns a scalar.
        if not isinstance(result, dict):
            loss = result / accumulate_every
            loss.backward()
            return {"total_loss": float(result.detach().item())}

        # use_dct_loss=True: dict with raw + α·dct exposed separately.
        loss_main = result["loss_main"]
        loss_dct  = result["loss_dct"]
        raw_v = float(result["loss_raw_value"].item())
        dct_v = float(result["loss_dct_value"].item())

        # Warm-up detection: LSTM core fully frozen.
        lstm_core_trainable = any(
            p.requires_grad for p in self.model._lstm_core_parameters()
        )

        # ----- Warm-up path: suppress DCT, single backward of raw -----
        # All trainable params (DP + projections) get raw_loss only,
        # exactly matching the use_dct_loss=False behavior.
        if not lstm_core_trainable:
            loss = loss_main / accumulate_every
            loss.backward()
            return {
                "total_loss": raw_v,
                "loss_raw":   raw_v,
                "loss_dct":   dct_v,  # logged for monitoring; not back-propagated
            }

        # ----- Post warm-up, dct_loss_on_dp=True: single backward -----
        # Both DP and LSTM-pathway get raw + α·dct.
        if self.model.dct_loss_on_dp:
            loss = (loss_main + loss_dct) / accumulate_every
            loss.backward()
            total = raw_v + self.model.dct_loss_weight * dct_v
            return {
                "total_loss": total,
                "loss_raw":   raw_v,
                "loss_dct":   dct_v,
            }

        # ----- Post warm-up, dct_loss_on_dp=False: dual backward -----
        # Pass 1: raw_loss to ALL trainable params (no inputs= restriction)
        #         — DP gets raw via the global graph traversal.
        # Pass 2: α·dct_loss restricted to LSTM-pathway via autograd.grad
        #         and added on top of the existing .grad — the LSTM
        #         pathway ends up with raw + α·dct, DP keeps just raw.
        loss_main_scaled = loss_main / accumulate_every
        loss_dct_scaled  = loss_dct  / accumulate_every

        lstm_pathway_params = [
            p for p in self.model._lstm_pathway_parameters() if p.requires_grad
        ]

        loss_main_scaled.backward(retain_graph=True)

        if lstm_pathway_params:
            grads = torch.autograd.grad(
                loss_dct_scaled,
                lstm_pathway_params,
                allow_unused=True,
                retain_graph=False,
            )
            for p, g in zip(lstm_pathway_params, grads):
                if g is None:
                    continue
                if p.grad is None:
                    p.grad = g.detach()
                else:
                    p.grad = p.grad + g.detach()

        total = raw_v + self.model.dct_loss_weight * dct_v
        return {
            "total_loss": total,
            "loss_raw":   raw_v,
            "loss_dct":   dct_v,
        }

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        # ---- Resume ----------------------------------------------------
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                print(f"Resuming from checkpoint {lastest_ckpt_path}")
                self.load_checkpoint(path=lastest_ckpt_path)

        # ---- Dataset ---------------------------------------------------
        dataset: BaseImageDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseImageDataset)

        # Use custom collate_fn if the dataset provides one
        dl_kwargs = OmegaConf.to_container(cfg.dataloader, resolve=True)
        val_dl_kwargs = OmegaConf.to_container(cfg.val_dataloader, resolve=True)

        collate_fn = getattr(dataset, "collate_fn", None)
        if collate_fn is not None:
            dl_kwargs["collate_fn"] = collate_fn
            val_dl_kwargs["collate_fn"] = collate_fn
            print("Using custom collate_fn from dataset")

        # Harden multi-worker dataloaders against native-decoder (OpenJPEG/cv2)
        # segfaults that intermittently kill workers mid-epoch. Use forkserver
        # so workers don't inherit half-initialized native state, and pin
        # cv2/OMP/MKL threads via worker_init_fn. Yaml-level overrides win.
        for kw in (dl_kwargs, val_dl_kwargs):
            if kw.get("num_workers", 0) > 0:
                kw.setdefault("multiprocessing_context", "forkserver")
                kw.setdefault("worker_init_fn", _dataloader_worker_init)

        train_dataloader = DataLoader(dataset, **dl_kwargs)
        normalizer = dataset.get_normalizer()

        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **val_dl_kwargs)

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        # Set LSTM normalizer (sourced from the dataset's pretraining state).
        # Validation lives in `_resolve_lstm_normalizer` — see its docstring
        # for the exact contract; broadly: when the policy has a pretrained
        # LSTM, the dataset MUST provide an `_lstm_normalizer` whose `action`
        # scale-dim matches the LSTM's action width. The previous silent
        # fallback to the DP normalizer was incorrect (10-dim DP rot6d action
        # vs e.g. 4-dim LSTM rot_repr='none' action → wrong-scale gradients).
        lstm_norm = self._resolve_lstm_normalizer(dataset)
        if lstm_norm is not None:
            self.model.set_lstm_normalizer(lstm_norm)
            if cfg.training.use_ema:
                self.ema_model.set_lstm_normalizer(lstm_norm)

        # ---- LR scheduler ----------------------------------------------
        # A run resumed from an evaluation checkpoint (scripts/rmbench/make_resume_ckpt.py) has a fresh
        # optimizer; LambdaLR with last_epoch >= 0 then needs 'initial_lr' in every param group.
        for group in self.optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs
            ) // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step - 1,
        )

        # ---- EMA -------------------------------------------------------
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(cfg.ema, model=self.ema_model)
            if self.global_step > 0 and hasattr(ema, "optimization_step"):
                # resume: keep the EMA decay at its converged value instead of
                # re-running the decay warm-up (which would drag the EMA to the
                # online weights for the first ~1k steps after every resume)
                ema.optimization_step = self.global_step

        # ---- Cadence helpers ------------------------------------------
        # Any of rollout_every / val_every / sample_every set to None or
        # <=0 means "never run this hook" (useful when sharing a GPU and
        # you only want checkpoints to disk).
        def _every_enabled(v):
            return v is not None and int(v) > 0

        rollout_enabled = _every_enabled(cfg.training.rollout_every)
        val_enabled = _every_enabled(cfg.training.val_every)
        sample_enabled = _every_enabled(cfg.training.sample_every)

        # ---- Env runner ------------------------------------------------
        # Skip instantiation entirely when rollouts are disabled — building
        # the runner spawns env workers and grabs GPU memory.
        env_runner: BaseImageRunner = None
        if rollout_enabled:
            env_runner = hydra.utils.instantiate(
                cfg.task.env_runner, output_dir=self.output_dir)
            assert isinstance(env_runner, BaseImageRunner)

        # ---- Logging ---------------------------------------------------
        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging,
        )
        wandb.config.update({"output_dir": self.output_dir})

        # ---- Checkpointing ---------------------------------------------
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, "checkpoints"),
            **cfg.checkpoint.topk,
        )

        # ---- Device ----------------------------------------------------
        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        train_sampling_batch = None

        if cfg.training.debug:
            cfg.training.num_epochs = 2
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.checkpoint_every = 1
            # Only force-enable hooks that were enabled in the first place —
            # so debug mode does not silently re-arm a hook the user disabled
            # by setting rollout_every / val_every / sample_every to 0/null.
            if rollout_enabled:
                cfg.training.rollout_every = 1
            if val_enabled:
                cfg.training.val_every = 1
            if sample_enabled:
                cfg.training.sample_every = 1

        # ---- Training loop ---------------------------------------------
        log_path = os.path.join(self.output_dir, "logs.json.txt")
        with JsonLogger(log_path) as json_logger:
            # Runs until `num_epochs` *completed* epochs (self.epoch is restored on
            # resume), so relaunching with a larger num_epochs extends a run.
            while self.epoch < cfg.training.num_epochs:
                step_log = dict()

                # ======== Warm-up, then joint finetuning ===============
                freeze_epochs = int(getattr(cfg, "freeze_lstm_epochs", 0))
                if self.epoch < freeze_epochs:
                    self.model.freeze_lstm()
                    self.model.unfreeze_dp()
                    if self.epoch == 0:
                        print(f"[schedule] warm-up: memory frozen for the first {freeze_epochs} epochs")
                else:
                    self.model.unfreeze_lstm()
                    self.model.unfreeze_dp()
                    if self.epoch == freeze_epochs:
                        print(f"[schedule] joint finetuning: memory unfrozen at epoch {self.epoch}")

                # ======== Train for this epoch ==========================
                train_losses = list()
                with tqdm.tqdm(
                    train_dataloader,
                    desc=f"Training epoch {self.epoch}",
                    leave=False,
                    mininterval=cfg.training.tqdm_interval_sec,
                ) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        batch = dict_apply(
                            batch, lambda x: x.to(device, non_blocking=True))
                        if train_sampling_batch is None:
                            train_sampling_batch = batch

                        loss_info = self._compute_loss_and_backward(
                            batch, cfg.training.gradient_accumulate_every)
                        raw_loss_cpu = loss_info["total_loss"]

                        if (self.global_step
                                % cfg.training.gradient_accumulate_every == 0):
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            lr_scheduler.step()

                        if cfg.training.use_ema:
                            ema.step(self.model)

                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                        train_losses.append(raw_loss_cpu)
                        step_log = {
                            "train_loss": raw_loss_cpu,
                            "global_step": self.global_step,
                            "epoch": self.epoch,
                            "lr": lr_scheduler.get_last_lr()[0],
                        }
                        # Per-component logs (only present when DCT loss is enabled)
                        if "loss_raw" in loss_info:
                            step_log["train_loss_raw"] = loss_info["loss_raw"]
                        if "loss_dct" in loss_info:
                            step_log["train_loss_dct"] = loss_info["loss_dct"]

                        is_last_batch = (
                            batch_idx == len(train_dataloader) - 1)
                        if not is_last_batch:
                            wandb_run.log(step_log, step=self.global_step)
                            json_logger.log(step_log)
                            self.global_step += 1

                        if (cfg.training.max_train_steps is not None
                                and batch_idx
                                >= cfg.training.max_train_steps - 1):
                            break

                train_loss = np.mean(train_losses)
                step_log["train_loss"] = train_loss

                # ======== Eval ==========================================
                policy = self.model
                if cfg.training.use_ema:
                    policy = self.ema_model
                policy.eval()

                # Rollout
                if rollout_enabled and (self.epoch % cfg.training.rollout_every) == 0:
                    runner_log = env_runner.run(policy, epoch=self.epoch)
                    step_log.update(runner_log)

                    # ---- Rollout-time LSTM past-reconstruction viz ----
                    # Triggers only when the env_runner was constructed with
                    # record_for_viz=True AND the policy exposes
                    # extract_current_past_reconstruction. One PDF per seed:
                    # <output_dir>/<viz_subdir>/<epoch:04d>_<seed>.pdf, with
                    # viz_timesteps_count pages each (matplotlib-3D + the
                    # robosuite multi-camera overlay when env_args builds).
                    rv_cfg = OmegaConf.select(cfg, "rollout_viz", default=None)
                    rv_enabled = bool(rv_cfg.enabled) if rv_cfg is not None else False
                    if (rv_enabled and hasattr(env_runner, "get_recorded_trajectories")
                            and hasattr(policy, "extract_current_past_reconstruction")):
                        try:
                            from camp.visualization.memory_rollout_viz_3d import (
                                visualize_rollout,
                            )
                            trajectories = env_runner.get_recorded_trajectories()
                            viz_subdir = str(OmegaConf.select(
                                rv_cfg, "subdir", default="rollout_viz"))
                            out_dir = pathlib.Path(self.output_dir) / viz_subdir
                            written = visualize_rollout(
                                policy=policy,
                                trajectories=trajectories,
                                output_dir=out_dir,
                                epoch=int(self.epoch),
                                n_seeds=int(OmegaConf.select(rv_cfg, "n_seeds", default=10)),
                                viz_timesteps_count=int(OmegaConf.select(
                                    rv_cfg, "viz_timesteps_count", default=12)),
                                hdf5_path=str(OmegaConf.select(
                                    cfg, "task.dataset_path", default=None)),
                                cameras=tuple(OmegaConf.select(rv_cfg, "cameras", default=(
                                    "agentview", "frontview", "sideview", "birdview"))),
                                image_size=int(OmegaConf.select(rv_cfg, "image_size", default=256)),
                                use_robosuite_render=bool(OmegaConf.select(
                                    rv_cfg, "use_robosuite_render", default=True)),
                                video_fps=int(OmegaConf.select(rv_cfg, "video_fps", default=20)),
                            )
                            if written and wandb_run is not None:
                                step_log[f"rollout_viz/n_pdfs"] = len(written)
                        except Exception as e:
                            print(f"[rollout_viz] skipped at epoch {self.epoch}: {e!r}")

                # Validation loss
                if val_enabled and (self.epoch % cfg.training.val_every) == 0:
                    # Mirror the training-time DCT suppression: while the
                    # LSTM core is frozen, train_loss does not include DCT,
                    # so val_loss should not either.
                    val_lstm_core_trainable = any(
                        p.requires_grad
                        for p in self.model._lstm_core_parameters()
                    )
                    with torch.no_grad():
                        val_losses = list()
                        with tqdm.tqdm(
                            val_dataloader,
                            desc=f"Validation epoch {self.epoch}",
                            leave=False,
                            mininterval=cfg.training.tqdm_interval_sec,
                        ) as tepoch:
                            for batch_idx, batch in enumerate(tepoch):
                                batch = dict_apply(
                                    batch,
                                    lambda x: x.to(device, non_blocking=True))
                                result = self.model.compute_loss(batch)
                                if isinstance(result, dict):
                                    if val_lstm_core_trainable:
                                        # raw + alpha*dct (matches training)
                                        val_total = (
                                            result["loss_raw_value"]
                                            + self.model.dct_loss_weight
                                            * result["loss_dct_value"]
                                        )
                                    else:
                                        # warm-up: DCT is suppressed in training
                                        val_total = result["loss_raw_value"]
                                    val_losses.append(val_total)
                                else:
                                    val_losses.append(result)
                                if (cfg.training.max_val_steps is not None
                                        and batch_idx
                                        >= cfg.training.max_val_steps - 1):
                                    break
                        if len(val_losses) > 0:
                            val_loss = torch.mean(
                                torch.tensor(val_losses)).item()
                            step_log["val_loss"] = val_loss

                # Sample action MSE
                if sample_enabled and (self.epoch % cfg.training.sample_every) == 0:
                    with torch.no_grad():
                        batch = train_sampling_batch
                        obs_dict = batch["obs"]
                        gt_action = batch["action"]

                        result = policy.predict_action(obs_dict)
                        pred_action = result["action_pred"]
                        mse = F.mse_loss(pred_action, gt_action)
                        step_log["train_action_mse_error"] = mse.item()
                        del obs_dict, gt_action, result, pred_action, mse

                # ======== End of epoch ==================================
                policy.train()
                wandb_run.log(step_log, step=self.global_step)
                json_logger.log(step_log)
                self.global_step += 1
                # self.epoch now counts *completed* epochs. It is pickled into every
                # checkpoint, so a resumed run continues at exactly this epoch (no
                # repeated epoch), and the `while self.epoch < num_epochs` loop lets a
                # finished run be extended by relaunching with a larger training.num_epochs.
                self.epoch += 1

                # ---------------- Checkpoint ----------------
                # (a) cfg.training.checkpoint_every — refresh latest.ckpt (full resume
                #     state: model, EMA, optimizer, epoch, global_step) and evaluate the
                #     top-K-by-`monitor_key` manager.
                # (b) cfg.checkpoint.save_every_n_epochs — evaluation-only
                #     epoch_<XXXX>.ckpt (EMA policy + cfg, no optimizer / online model)
                #     every N completed epochs: epoch_0100 ... epoch_<num_epochs>, never
                #     at epoch 0. latest.ckpt is refreshed alongside it, and always on
                #     the final epoch, so resume / extension starts from the last state.
                saved_latest = False
                if (self.epoch % cfg.training.checkpoint_every) == 0:
                    if cfg.checkpoint.save_last_ckpt:
                        self.save_checkpoint()           # latest.ckpt
                        saved_latest = True
                    if cfg.checkpoint.save_last_snapshot:
                        self.save_snapshot()

                    metric_dict = {k.replace('/', '_'): v for k, v in step_log.items()}
                    topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
                    if topk_ckpt_path is not None:
                        self.save_checkpoint(path=topk_ckpt_path, exclude_keys=("optimizer",))  # evaluation ckpt: no optimizer state

                save_every_n = OmegaConf.select(
                    cfg, "checkpoint.save_every_n_epochs", default=None)
                eval_ckpt_due = (save_every_n is not None and int(save_every_n) > 0
                                 and self.epoch % int(save_every_n) == 0)
                if eval_ckpt_due:
                    self.save_checkpoint(tag=f'epoch_{self.epoch:04d}', exclude_keys=("optimizer", "model"))
                last_epoch = self.epoch >= cfg.training.num_epochs
                if (eval_ckpt_due or last_epoch) and cfg.checkpoint.save_last_ckpt and not saved_latest:
                    self.save_checkpoint()               # latest.ckpt in step with the eval checkpoint / final state


@hydra.main(
    version_base=None,
    config_path=str(
        pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg):
    workspace = TrainCAMPImageFinetuneWorkspace(cfg)
    workspace.run()


if __name__ == "__main__":
    main()
