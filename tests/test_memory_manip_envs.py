"""Every Memory-Manip-Bench environment builds, resets, steps and renders headlessly,
and the CAMP gym wrapper exposes the observation / action contract the
policies expect.  Each env runs in its own spawned process (one EGL context
per process).
"""
import multiprocessing as mp

import numpy as np
import pytest

from conftest import requires_robosuite

ENVS = {
    "UncoverBlockVisionHard": "agentview",
    "FruitSwapVision": "agentview",
    "FruitSwapEasy": "peg_focus_view",
    "InsertPegVision": "peg_focus_view",
    "ButtonLightbulbVision": "agentview",
    "LegoStackingVision": "peg_focus_view",
    "FindSodaVision": "drawerview",
    "OpenDoorsVision": "doorview",
}


def _probe(env_name, camera, size, q):
    try:
        from robosuite.controllers import load_composite_controller_config
        import memory_manip_bench  # registers the envs with robosuite
        from camp.env.memory_manip_image_wrapper import MemoryManipImageWrapper

        env = memory_manip_bench.make_env(
            env_name, robots="Panda",
            controller_configs=load_composite_controller_config(controller="BASIC", robot="Panda"),
            has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
            camera_names=[camera, "robot0_eye_in_hand"], camera_heights=size, camera_widths=size,
            control_freq=20, horizon=40, ignore_done=True, hard_reset=False,
        )
        obs = env.reset()
        for key in [f"{camera}_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat",
                    "robot0_gripper_qpos"]:
            assert key in obs, (env_name, key, sorted(obs))
        assert obs[f"{camera}_image"].shape == (size, size, 3)
        assert "robot0_joint_pos" in obs  # make_env re-enables the observable the datasets were recorded with
        for _ in range(3):
            obs, rew, done, info = env.step(np.zeros(env.action_dim, dtype=np.float32))
        assert env.action_dim == 7

        shape_meta = {
            "obs": {
                f"{camera}_image": {"shape": [3, size, size], "type": "rgb"},
                "robot0_eye_in_hand_image": {"shape": [3, size, size], "type": "rgb"},
                "robot0_eef_pos": {"shape": [3], "type": "low_dim"},
                "robot0_eef_quat": {"shape": [4], "type": "low_dim"},
                "robot0_gripper_qpos": {"shape": [2], "type": "low_dim"},
            },
            "action": {"shape": [10]},
        }
        w = MemoryManipImageWrapper(env, shape_meta, render_obs_key=f"{camera}_image",
                                   abs_action=True, rotation_rep="rotation_6d")
        w.seed(0)
        o = w.reset()
        assert o[f"{camera}_image"].shape == (3, size, size) and o[f"{camera}_image"].dtype == np.float32
        assert 0.0 <= float(o[f"{camera}_image"].max()) <= 1.0
        pos = np.asarray(o["robot0_eef_pos"], dtype=np.float32)
        # hold the current pose: [pos(3), rot6d(6) of the downward grasp, gripper(1)]
        rot6d = np.array([1, 0, 0, 0, -1, 0], dtype=np.float32)
        act = np.concatenate([pos, rot6d, [-1.0]]).astype(np.float32)
        o, r, d, info = w.step(act)
        assert set(o) == set(shape_meta["obs"]) and "success" in info
        frame = w.render()
        assert frame.shape == (size, size, 3) and frame.dtype == np.uint8
        w.close()
        q.put(("ok", env_name))
    except Exception as e:  # pragma: no cover - reported by the parent
        import traceback
        q.put(("error", f"{env_name}: {e!r}\n{traceback.format_exc()}"))


@requires_robosuite
@pytest.mark.parametrize("env_name,camera", list(ENVS.items()))
def test_env_reset_step_render_and_wrapper(env_name, camera):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_probe, args=(env_name, camera, 96, q))
    p.start()
    p.join(600)
    assert not p.is_alive(), f"{env_name}: env probe timed out"
    status, msg = q.get(timeout=10)
    assert status == "ok", msg
