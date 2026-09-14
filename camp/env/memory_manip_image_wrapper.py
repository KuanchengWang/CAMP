"""
Generic gym-style image wrapper around the memory_manip_bench "vision" tasks
(UncoverBlockVisionHard / FruitSwapEasy / InsertPegVision / ButtonLightbulbVision /
LegoStackingVision / FindSodaVision / ...), used for vanilla-DP rollout eval.

It is the memory_manip_bench analogue of upstream diffusion_policy's
``RobomimicImageWrapper``, but works directly on a raw robosuite env (no
``robomimic`` dependency):

  * the observation it returns is exactly the subset of robosuite's obs dict
    named in ``shape_meta['obs']``:
      - rgb keys   -> (C, H, W) float32 in [0, 1]; vertically flipped to the
        robomimic / training-hdf5 convention (raw robosuite camera frames are
        bottom-up) and resized to the declared (H, W) with ``cv2.INTER_AREA``
        (the same resize the dataset applies to the 256x256 hdf5 frames);
      - low_dim keys -> float32, straight from robosuite's obs dict.
  * ``step(action)``: when ``abs_action`` the policy's 10-dim
    ``[goal_pos(3), rot6d(6), gripper(1)]`` action is decoded back to the 7-dim
    ``[goal_pos(3), goal_axisangle(3), gripper(1)]`` absolute command robosuite
    expects (the env must have been built with the OSC arm controller in
    ``input_type="absolute"`` mode -- see ``MemoryManipImageRunner``).
  * reward is sparse: 1.0 on ``env._check_success()`` else 0.0; ``done`` is
    forced on success / ``env._check_failure()`` (in addition to whatever the
    underlying env already reports).  ``info`` is augmented with ``success`` /
    ``failed`` (and ``task_info`` when the env exposes it).
  * ``render()`` returns the (flipped, resized) uint8 HWC frame of
    ``render_obs_key`` from the most recent obs.
"""

from typing import Optional, Sequence

import cv2
import gym
import numpy as np
from gym import spaces

from diffusion_policy.model.common.rotation_transformer import RotationTransformer


# Sensible default for tasks where wrist orientation is essentially fixed:
# downward-pointing gripper (axis-angle ~ [π, 0, 0]). This matches what the
# memory_manip_bench demos already show in actions_abs[:, 3:6] (~[2.16, 2.16, 0.13]),
# i.e. close to a downward grasp pose. Override per-task via the env_runner's
# `default_orientation_axisangle` kwarg.
_DEFAULT_FIXED_ORIENTATION_AXISANGLE = (np.pi, 0.0, 0.0)


def _flip_resize_rgb(frame: np.ndarray, h: int, w: int) -> np.ndarray:
    """Raw robosuite camera frame (H0, W0, 3) uint8, bottom-up -> top-down,
    resized to (h, w)."""
    frame = np.ascontiguousarray(frame[::-1])
    if frame.shape[0] != h or frame.shape[1] != w:
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return frame


class MemoryManipImageWrapper(gym.Env):
    metadata = {"render.modes": ["rgb_array"]}

    def __init__(
        self,
        env,
        shape_meta: dict,
        render_obs_key: str = "agentview_image",
        abs_action: bool = True,
        rotation_rep: str = "rotation_6d",
        default_orientation_axisangle: Optional[Sequence[float]] = None,
    ):
        self.env = env
        self.shape_meta = shape_meta
        self.render_obs_key = render_obs_key
        self.abs_action = bool(abs_action)
        self.rotation_rep = "none" if rotation_rep is None else str(rotation_rep)
        # When rotation_rep='none' the policy outputs [pos(3), grip(1)] = 4-dim
        # and the wrapper re-injects this constant 3-dim axis-angle to form the
        # 7-dim absolute command robosuite expects. Falls back to the default
        # downward-grasp pose if not provided. Case-insensitive so yaml-style
        # `None` (Python None) or 'None' (string) both work the same as 'none'.
        self._no_rotation = (self.rotation_rep.lower() == "none")
        if self._no_rotation:
            self.rotation_transformer = None
        else:
            self.rotation_transformer = (
                RotationTransformer(from_rep="axis_angle", to_rep=rotation_rep)
                if self.abs_action else None)
        if default_orientation_axisangle is None:
            default_orientation_axisangle = _DEFAULT_FIXED_ORIENTATION_AXISANGLE
        self.default_orientation_axisangle = np.asarray(
            default_orientation_axisangle, dtype=np.float32).reshape(3)

        # parse obs keys
        self.rgb_keys = []
        self.lowdim_keys = []
        self._rgb_hw = {}
        for key, attr in shape_meta["obs"].items():
            if attr.get("type", "low_dim") == "rgb":
                c, h, w = tuple(attr["shape"])
                assert c == 3, f"rgb obs '{key}' must be (3,H,W), got {attr['shape']}"
                self.rgb_keys.append(key)
                self._rgb_hw[key] = (int(h), int(w))
            else:
                self.lowdim_keys.append(key)
        assert self.render_obs_key in self.rgb_keys, (
            f"render_obs_key={self.render_obs_key!r} not among rgb obs keys "
            f"{self.rgb_keys}")

        # episode bookkeeping (read by the runner via get_attr)
        self.reward = 0.0
        self._render_cache = None
        self._seed = None

        # spaces (built from shape_meta, never touches the env -- so a
        # render-less "dummy" env can be wrapped just to expose spaces)
        action_shape = tuple(shape_meta["action"]["shape"])
        self.action_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=action_shape, dtype=np.float32)

        obs_space = spaces.Dict()
        for key, attr in shape_meta["obs"].items():
            shape = tuple(attr["shape"])
            if attr.get("type", "low_dim") == "rgb":
                obs_space[key] = spaces.Box(low=0.0, high=1.0, shape=shape, dtype=np.float32)
            else:
                obs_space[key] = spaces.Box(low=-np.inf, high=np.inf, shape=shape, dtype=np.float32)
        self.observation_space = obs_space

    # ------------------------------------------------------------------
    def _build_obs(self, raw_obs: dict) -> dict:
        out = {}
        for key in self.rgb_keys:
            h, w = self._rgb_hw[key]
            frame = _flip_resize_rgb(np.asarray(raw_obs[key]), h, w)
            if key == self.render_obs_key:
                self._render_cache = frame.copy()
            out[key] = np.moveaxis(frame.astype(np.float32) / 255.0, -1, 0)
        for key in self.lowdim_keys:
            out[key] = np.asarray(raw_obs[key], dtype=np.float32)
        return out

    def _undo_transform_action(self, action: np.ndarray) -> np.ndarray:
        """Decode the policy's action to the 7-dim absolute command robosuite
        expects ``[goal_pos(3), axisangle(3), gripper(1)]``.

        Layouts supported (single arm — pomdp tasks):
          * 10-dim ``[pos(3), rot6d(6), grip(1)]``      (rotation_rep='rotation_6d')
          * 8-dim  ``[pos(3), quat(4), grip(1)]``       (rotation_rep='quaternion')
          * 4-dim  ``[pos(3), grip(1)]``                (rotation_rep='none' — the
            wrapper injects ``self.default_orientation_axisangle`` for rotation)

        The 20-dim dual-arm layout (rot6d × 2) is retained for parity with upstream.
        """
        action = np.asarray(action)
        raw_shape = action.shape
        if raw_shape[-1] == 20:
            # dual arm (not used by the pomdp tasks, kept for parity w/ upstream)
            action = action.reshape(-1, 2, 10)

        if self._no_rotation:
            # Policy outputs [pos(3), grip(1)] -> re-inject the default
            # axisangle to form 7-dim env action.
            pos = action[..., :3]
            gripper = action[..., [-1]]
            rot = np.broadcast_to(
                self.default_orientation_axisangle, pos.shape).astype(np.float32)
        else:
            d_rot = action.shape[-1] - 4
            pos = action[..., :3]
            rot = action[..., 3:3 + d_rot]
            gripper = action[..., [-1]]
            rot = self.rotation_transformer.inverse(rot)
        uaction = np.concatenate([pos, rot, gripper], axis=-1).astype(np.float32)
        if raw_shape[-1] == 20:
            uaction = uaction.reshape(*raw_shape[:-1], 14)
        return uaction

    # ------------------------------------------------------------------
    def seed(self, seed=None):
        # Seed the global numpy RNG AND the robosuite env's own Generator
        # (`self.rng`), which `_reset_internal` reads to sample the task's
        # hidden state / object poses. robosuite uses the modern Generator
        # API, so build a default_rng, not a legacy RandomState.
        np.random.seed(seed=seed)
        self._seed = seed
        if seed is not None and hasattr(self.env, "rng"):
            self.env.rng = np.random.default_rng(int(seed))

    def reset(self):
        if self._seed is not None:
            np.random.seed(seed=self._seed)
            if hasattr(self.env, "rng"):
                self.env.rng = np.random.default_rng(int(self._seed))
            self._seed = None
        raw_obs = self.env.reset()
        self.reward = 0.0
        return self._build_obs(raw_obs)

    def _success(self):
        try:
            return bool(self.env._check_success())
        except Exception:
            return False

    def _failed(self):
        fn = getattr(self.env, "_check_failure", None)
        if fn is None:
            return False
        try:
            return bool(fn())
        except Exception:
            return False

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        env_action = self._undo_transform_action(action) if self.abs_action else action
        if not np.all(np.isfinite(env_action)):
            raise RuntimeError(f"Non-finite action passed to env: {env_action}")
        raw_obs, reward, done, info = self.env.step(env_action)

        success = self._success()
        failed = self._failed()
        reward = 1.0 if success else 0.0
        done = bool(done) or success or failed
        self.reward = max(float(reward), float(self.reward))

        info = dict(info) if info is not None else {}
        info["success"] = success
        info["failed"] = failed
        if hasattr(self.env, "task_info"):
            try:
                info["task_info"] = self.env.task_info()
            except Exception:
                pass
        return self._build_obs(raw_obs), float(reward), done, info

    def render(self, mode="rgb_array", **kwargs):
        assert mode == "rgb_array"
        if self._render_cache is None:
            raise RuntimeError("Must call reset()/step() before render().")
        return self._render_cache

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass
