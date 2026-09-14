"""Tiny synthetic datasets in the exact on-disk layouts CAMP trains on.

Used by the pipeline tests so the whole Stage-1 -> Stage-2 procedure can be
exercised in minutes without downloading the benchmarks.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np


# ---------------------------------------------------------------------------
# Memory-T (2D PushT) zarr — same writer the collection scripts use
# ---------------------------------------------------------------------------
def make_memory_t_zarr(path, n_episodes=6, ep_len=40, size=96, lowdim=False, seed=0):
    """Write ``path`` (a ``.zarr`` directory) with ``n_episodes`` random-walk episodes.

    ``lowdim=True`` adds the keypoint / goal arrays the state-based three-goals
    pipeline reads (``keypoint``, ``goals_reached``, ``goal_{1,2,3}_keypoint``).
    """
    from diffusion_policy.common.replay_buffer import ReplayBuffer

    rng = np.random.default_rng(seed)
    rb = ReplayBuffer.create_from_path(str(path), mode="a")
    for ep in range(n_episodes):
        T = ep_len + int(rng.integers(0, 8))
        pos = 256 + np.cumsum(rng.normal(0, 8, size=(T, 2)), axis=0).astype(np.float32)
        act = pos + rng.normal(0, 4, size=(T, 2)).astype(np.float32)
        img = rng.integers(0, 255, size=(T, size, size, 3), dtype=np.uint8)
        data = {
            "img": img,
            "state": np.clip(pos, 0, 512).astype(np.float32),
            "action": np.clip(act, 0, 512).astype(np.float32),
            "n_contacts": rng.integers(0, 2, size=(T, 1)).astype(np.float32),
        }
        if lowdim:
            kp = pos[:, None, :] + rng.normal(0, 20, size=(T, 9, 2)).astype(np.float32)
            data["keypoint"] = kp
            goals = np.zeros((T, 3), dtype=np.float32)
            goals[T // 2:, 0] = 1.0
            data["goals_reached"] = goals
            for g in range(1, 4):
                data[f"goal_{g}_keypoint"] = np.tile(
                    np.array([[160 + 96 * (g - 1), 300]], dtype=np.float32), (9, 1))[None].repeat(T, 0) \
                    + rng.normal(0, 5, size=(T, 9, 2)).astype(np.float32)
        rb.add_episode(data, compressors=None)
    return pathlib.Path(path)


# ---------------------------------------------------------------------------
# Memory-Manip-Bench (robomimic-style) hdf5
# ---------------------------------------------------------------------------
def make_memory_manip_hdf5(path, env_name="UncoverBlockVisionHard", camera="agentview",
                    n_demos=4, ep_len=24, size=96, seed=0, env_kwargs=None):
    """Write a robomimic-style image hdf5 with ``env_args`` metadata.

    Layout per demo (``data/demo_<i>``): ``obs/<camera>_image``,
    ``obs/robot0_eye_in_hand_image`` (uint8 HWC), ``obs/robot0_eef_pos``,
    ``obs/robot0_eef_quat``, ``obs/robot0_gripper_qpos``, delta ``actions`` and
    absolute ``actions_abs = [goal_pos(3), axis_angle(3), gripper(1)]``.
    ``env_kwargs`` is stored in ``data.attrs['env_args']`` so the rollout runner
    can rebuild the environment; pass a JSON-serialisable dict (typically
    containing the BASIC composite controller config).
    """
    import h5py

    rng = np.random.default_rng(seed)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    env_kwargs = dict(env_kwargs or {})
    env_kwargs.setdefault("robots", ["Panda"])
    env_kwargs.setdefault("camera_names", [camera, "robot0_eye_in_hand"])
    env_kwargs.setdefault("camera_heights", size)
    env_kwargs.setdefault("camera_widths", size)
    env_kwargs.setdefault("control_freq", 20)
    env_kwargs.setdefault("horizon", 50)
    env_kwargs.setdefault("ignore_done", True)

    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": env_name, "type": 1, "env_kwargs": env_kwargs})
        total = 0
        for i in range(1, n_demos + 1):
            T = ep_len + int(rng.integers(0, 6))
            g = data.create_group(f"demo_{i}")
            obs = g.create_group("obs")
            obs.create_dataset(f"{camera}_image", data=rng.integers(0, 255, size=(T, size, size, 3), dtype=np.uint8))
            obs.create_dataset("robot0_eye_in_hand_image", data=rng.integers(0, 255, size=(T, size, size, 3), dtype=np.uint8))
            eef = np.array([0.0, 0.0, 1.0]) + np.cumsum(rng.normal(0, 0.01, size=(T, 3)), axis=0)
            obs.create_dataset("robot0_eef_pos", data=eef.astype(np.float32))
            obs.create_dataset("robot0_eef_quat", data=np.tile([0.0, 1.0, 0.0, 0.0], (T, 1)).astype(np.float32))
            obs.create_dataset("robot0_gripper_qpos", data=rng.uniform(0, 0.04, size=(T, 2)).astype(np.float32))
            grip = np.where(np.arange(T) < T // 2, -1.0, 1.0)[:, None]
            delta = np.concatenate([rng.normal(0, 0.05, size=(T, 6)), grip], axis=1)
            abs_act = np.concatenate([eef + 0.01, np.tile([np.pi, 0.0, 0.0], (T, 1)), grip], axis=1)
            g.create_dataset("actions", data=delta.astype(np.float32))
            g.create_dataset("actions_abs", data=abs_act.astype(np.float32))
            g.create_dataset("rewards", data=np.zeros(T, dtype=np.float32))
            g.create_dataset("dones", data=np.zeros(T, dtype=np.int64))
            g.attrs["num_samples"] = T
            total += T
        data.attrs["total"] = total
    return path
