"""CAMP policy adapter for RMBench (RoboTwin 2.0) closed-loop evaluation.

Implements the three functions RMBench's ``script/eval_policy.py`` imports from a policy
package -- ``get_model(usr_args)``, ``eval(TASK_ENV, model, observation)`` and
``reset_model(model)`` -- so CAMP is evaluated exactly like the benchmark's own baselines:

* observation : head camera RGB (LargeView 320x240) + the 14-D joint vector
                ``observation["joint_action"]["vector"]`` = [L arm 6, L gripper, R arm 6, R gripper]
* action      : absolute 14-D joint targets, one ``TASK_ENV.take_action(a)`` (qpos mode) per action,
                each counting as one step against the task's ``_eval_step_limit.yml`` budget.
* memory      : after every executed chunk the memory LSTM is stepped with the same-step
                (obs, action) pairs of that chunk (``update_lstm_with_intermediates``), which is the
                rollout counterpart of the training-time episode pass.

Image channel order: RMBench stores demos with ``cv2.imencode('.jpg', rgb)``; CAMP's converter
decoded them with ``imdecode`` + ``BGR2RGB``, so the training images are channel-swapped relative to
the simulator's RGB. ``CAMP_SWAP_RB=1`` (default) applies the same swap here so that the policy
sees exactly the training distribution. ``rmbench_eval.py check-obs`` verifies this numerically.
"""
from __future__ import annotations

import os
import sys

import numpy as np

CAMP_ROOT = os.environ.get("CAMP_ROOT", "/workspace")
for _p in (CAMP_ROOT, os.path.join(CAMP_ROOT, "third_party", "diffusion_policy")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import cv2  # noqa: E402
import dill  # noqa: E402
import hydra  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

SWAP_RB = os.environ.get("CAMP_SWAP_RB", "1") == "1"
JPEG_ROUNDTRIP = os.environ.get("CAMP_JPEG", "0") == "1"
HOLD_EPS = float(os.environ.get("CAMP_HOLD_EPS", "0.003"))   # rad; 0 disables the idle-arm hold
RGB_KEY, STATE_KEY = "head_camera_image", "joint_pos"


def encode_obs(observation) -> dict:
    rgb = observation["observation"]["head_camera"]["rgb"]            # (240, 320, 3) uint8, simulator RGB
    if JPEG_ROUNDTRIP:
        # RMBench stores demonstrations as JPEG (cv2.imencode('.jpg', rgb), default quality 95), so every
        # training image carries JPEG artefacts; reproduce the same encode/decode on the live frame.
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb))
        rgb = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if SWAP_RB:
        rgb = rgb[..., ::-1]
    img = np.ascontiguousarray(np.moveaxis(rgb, -1, 0), dtype=np.float32) / 255.0
    return {RGB_KEY: img, STATE_KEY: np.asarray(observation["joint_action"]["vector"], dtype=np.float32)}


class CAMPModel:
    def __init__(self, ckpt_file: str, stage1_ckpt: str | None = None, device: str = "cuda:0"):
        from camp.common.legacy import remap_legacy_cfg

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        payload = torch.load(open(ckpt_file, "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
        cfg = remap_legacy_cfg(payload["cfg"])
        if stage1_ckpt is not None:
            assert os.path.isfile(stage1_ckpt), f"Stage-1 memory checkpoint not found: {stage1_ckpt}"
            for key in ("lstm_checkpoint_path", "policy.lstm_checkpoint_path", "task.dataset.lstm_checkpoint_path"):
                if OmegaConf.select(cfg, key, default=None) is not None:
                    OmegaConf.update(cfg, key, stage1_ckpt, merge=True)
        policy = hydra.utils.instantiate(cfg.policy)
        sds = payload["state_dicts"]
        key = "ema_model" if (cfg.training.use_ema and "ema_model" in sds) else "model"
        missing, unexpected = policy.load_state_dict(sds[key], strict=False)
        assert not unexpected and not [m for m in missing if not m.startswith("_dct_basis")], (missing, unexpected)
        self.weights = key
        # The RMBench task configs use abs_action=false, for which the dataset returns an *identity*
        # action normaliser: the diffusion model was trained on raw joint targets in radians, which
        # exceed [-1, 1]. DDPM's default clip_sample=True (+-1) would clamp every sampled joint target
        # to +-1 rad (open-loop error 0.15-0.22 rad vs 0.002 rad), while sampling with no clipping at
        # all diverges under slightly out-of-distribution observations (targets of +-60 rad seen in
        # closed loop). Standard Diffusion Policy clips the predicted clean sample to the *data range*
        # (its normalised [-1, 1]); the equivalent here is a per-joint clamp to the training range of
        # the joint vector (actions are next-step joint vectors, so they share the range of joint_pos).
        a_norm = policy.normalizer["action"].params_dict
        identity = bool(torch.allclose(a_norm["scale"], torch.ones_like(a_norm["scale"]))
                        and torch.allclose(a_norm["offset"], torch.zeros_like(a_norm["offset"])))
        self.action_clip = None
        if identity and os.environ.get("CAMP_ACTION_CLIP", "range") == "range":
            st = policy.normalizer[STATE_KEY].params_dict["input_stats"]
            lo, hi = st["min"].detach().float().clone(), st["max"].detach().float().clone()
            slack = float(os.environ.get("CAMP_CLIP_SLACK", "0.05"))
            margin = 0.10 * (hi - lo) + slack                     # 10 % of the range + absolute slack (rad)
            self.action_clip = (lo - margin, hi + margin)
            sched = policy.noise_scheduler
            sched.register_to_config(clip_sample=False, thresholding=True)
            clip_lo, clip_hi = self.action_clip

            def _clamp_to_data_range(sample, lo=clip_lo, hi=clip_hi):
                return torch.max(torch.min(sample, hi.to(sample.device, sample.dtype)), lo.to(sample.device, sample.dtype))

            sched._threshold_sample = _clamp_to_data_range       # DDPMScheduler.step applies it to the predicted x0
            print("[CAMP] identity action normaliser -> predicted samples clamped to the per-joint training range")
        elif identity:
            policy.noise_scheduler.register_to_config(clip_sample=False)
            print("[CAMP] identity action normaliser -> DDPM clip_sample disabled (no clamping)")
        self.device = torch.device(device)
        self.policy = policy.to(self.device).eval()
        self.cfg = cfg
        self.n_obs_steps = int(cfg.n_obs_steps)
        self.n_action_steps = int(cfg.n_action_steps)
        assert self.n_obs_steps == 1, "this adapter feeds a single observation step (n_obs_steps=1)"
        self.feed_intermediates = bool(getattr(self.policy, "_feed_intermediate_obs", False))
        self.next_observation = None
        self.reset()

    def reset(self):
        self.policy.reset()
        self.next_observation = None
        self.last_cmd = None

    def hold_idle_arms(self, action: np.ndarray, joint_vector: np.ndarray) -> np.ndarray:
        """Keep an arm exactly at its last commanded target while the policy is not moving it.

        In the demonstrations an arm that is not in use sits at *exactly* its previous target (e.g. 0.0
        for every joint), so joints that barely move in the data get a huge range-normaliser gain (x136
        for a joint with a 0.015 rad range). In closed loop the policy's ~1e-3 rad jitter on such a joint
        is executed, read back as a slightly different joint state, amplified by that gain and pushes
        the policy out of distribution (measured: 0.003 rad on that one joint -> 0.02 rad action error,
        all other joints: no effect). Holding an arm whose whole 7-D target moved less than HOLD_EPS
        from the last command reproduces the training condition; real motions pass through unchanged.
        """
        if HOLD_EPS <= 0:
            return action
        if self.last_cmd is None:
            self.last_cmd = np.asarray(joint_vector, dtype=np.float32).copy()
        out = np.asarray(action, dtype=np.float32).copy()
        for sl in (slice(0, 7), slice(7, 14)):                      # [arm 6 + gripper] per side
            if np.max(np.abs(out[sl] - self.last_cmd[sl])) < HOLD_EPS:
                out[sl] = self.last_cmd[sl]
        self.last_cmd = out.copy()
        return out

    def _to_torch(self, obs_list):
        return {k: torch.from_numpy(np.stack([o[k] for o in obs_list])[None]).to(self.device) for k in (RGB_KEY, STATE_KEY)}

    @torch.no_grad()
    def get_action(self, obs: dict) -> np.ndarray:
        out = self.policy.predict_action(self._to_torch([obs]))            # values (1, To=1, ...)
        action = out["action"][0].detach().float().cpu().numpy()            # (n_action_steps, 14)
        if not np.all(np.isfinite(action)):
            raise RuntimeError("non-finite action from policy")
        return action

    @torch.no_grad()
    def update_memory(self, post_step_obs: list, executed_actions: np.ndarray):
        """post_step_obs[j] = observation after executed_actions[j] (full chunk only)."""
        if not self.feed_intermediates or len(post_step_obs) != self.n_action_steps:
            return
        acts = torch.from_numpy(np.asarray(executed_actions, dtype=np.float32)[None]).to(self.device)
        self.policy.update_lstm_with_intermediates(self._to_torch(post_step_obs), acts)


def get_model(usr_args):
    task, setting = usr_args["task_name"], usr_args["ckpt_setting"]
    ckpt = usr_args.get("ckpt_file") or os.path.join(usr_args.get("ckpt_root", "/workspace/data/rmbench_stage2"),
                                                     task, "checkpoints", f"{setting}.ckpt")
    stage1 = usr_args.get("stage1_ckpt") or os.path.join(usr_args.get("stage1_root", "/workspace/data/rmbench_runs"),
                                                         task, "best_model.pt")
    return CAMPModel(ckpt, stage1_ckpt=stage1, device=usr_args.get("device", "cuda:0"))


def eval(TASK_ENV, model, observation):  # noqa: A001  (name fixed by RMBench)
    obs = encode_obs(observation)
    actions = model.get_action(obs)
    post, raw = [], None
    model.next_observation = None
    executed = []
    for action in actions:
        action = model.hold_idle_arms(action, observation["joint_action"]["vector"])
        executed.append(action)
        TASK_ENV.take_action(action)                                        # action_type='qpos'
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            return                                                          # episode over: skip the extra render
        raw = TASK_ENV.get_obs()
        post.append(encode_obs(raw))
    model.update_memory(post, np.stack(executed))                        # the memory sees what was executed
    # The observation after the last action is also the next decision observation. CAMP's harness
    # reuses it instead of rendering the same state twice (RMBench's own loop simply calls get_obs()).
    model.next_observation = raw


def reset_model(model):
    model.reset()
