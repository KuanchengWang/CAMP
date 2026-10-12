"""Find-Soda's target patch is a model parameter (``sim.model.body_pos``), not simulator state.
These tests pin down that the patch the camera renders, the patch the success check uses and
the patch stored with a demonstration are one and the same position on every reset path:

* rollout            ``env.reset()``
* data collection    ``DataCollectionWrapper.reset()`` (reloads the episode from its own XML)
* dataset replay     ``reset_from_xml_string`` / ``set_ep_meta``

The environment runs in a spawned process (one EGL context per process).
"""
import multiprocessing as mp

import pytest

from conftest import requires_robosuite


def _probe(q):
    try:
        import json
        import os
        import re
        import tempfile

        import h5py
        import numpy as np
        from robosuite.controllers import load_composite_controller_config
        from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix
        from robosuite.wrappers import DataCollectionWrapper

        import memory_manip_bench
        from memory_manip_bench.teleop.dataset_utils import gather_demonstrations_as_hdf5
        from memory_manip_bench.teleop.teleop_session import save_ep_meta, seed_episode

        size = 256
        env = memory_manip_bench.make_env(
            "FindSodaVision", robots="Panda",
            controller_configs=load_composite_controller_config(controller="BASIC", robot="Panda"),
            has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
            camera_names=["drawerview"], camera_heights=size, camera_widths=size,
            control_freq=20, horizon=200, ignore_done=True,
        )

        def patch_xy(e):
            return np.array(e.sim.data.body_xpos[e._target_body_id][:2])

        def xml_patch_xy(xml):
            m = re.search(r'<body name="target_patch" pos="([^"]+)"', xml)
            return np.array([float(v) for v in m.group(1).split()[:2]])

        def rendered_patch_xy(e, obs):
            """Centre of the orange disc in the camera image, back-projected onto the table."""
            img = obs["drawerview_image"][::-1]                    # robosuite renders bottom-up
            r, g, b = [img[..., i].astype(int) for i in range(3)]
            v, u = np.nonzero((r > 170) & (g > 70) & (g < 175) & (b < 90) & (r - g > 55))
            assert len(u) > 50, "target patch not visible"
            K = get_camera_intrinsic_matrix(e.sim, "drawerview", size, size)
            E = get_camera_extrinsic_matrix(e.sim, "drawerview")
            rays = E[:3, :3] @ (np.linalg.inv(K) @ np.stack([u + 0.5, v + 0.5, np.ones_like(u)]).astype(float))
            z = e.sim.data.body_xpos[e._target_body_id][2] + 0.0025
            P = E[:3, 3:4] + rays * ((z - E[2, 3]) / rays[2])
            return np.array([(P[0].min() + P[0].max()) / 2, (P[1].min() + P[1].max()) / 2])

        # ---- 1. rollout path: rendered patch == success-check patch -------------------
        seen = []
        for seed in (0, 1, 2):
            env.rng = np.random.default_rng(seed)
            obs = env.reset()
            t = np.array(env.target_pos[:2])
            assert np.allclose(patch_xy(env), t, atol=1e-9), (seed, patch_xy(env), t)
            assert np.linalg.norm(rendered_patch_xy(env, obs) - t) < 0.01, (seed, rendered_patch_xy(env, obs), t)
            seen.append(t)
            # the success region is the disc: the can counts inside 8 cm, not outside
            for dist, inside in ((0.0, True), (0.07, True), (0.09, False)):
                qpos = np.array([t[0] + dist, t[1], env.target_pos[2] + 0.047, 1.0, 0.0, 0.0, 0.0])
                env.sim.data.set_joint_qpos(env.soda.joints[0], qpos)
                env.sim.forward()
                assert bool(env._soda_on_target()) == inside, (seed, dist)
        assert np.linalg.norm(seen[0] - seen[1]) > 1e-3, "target patch is not randomised across seeds"
        # same seed -> same episode
        env.rng = np.random.default_rng(0)
        env.reset()
        assert np.allclose(env.target_pos[:2], seen[0])

        # ---- 2. replay path: a reload from XML keeps the patch; ep_meta overrides it ---
        env.rng = np.random.default_rng(3)
        env.reset()
        t, drawer = np.array(env.target_pos[:2]), env.soda_drawer_idx
        xml = env.sim.model.get_xml()
        assert np.allclose(xml_patch_xy(xml), t, atol=1e-5)
        meta = env.get_ep_meta()
        assert np.allclose(meta["target_xy"], t) and meta["soda_drawer_idx"] == drawer
        env.rng = np.random.default_rng(1234)                      # a different stream must not matter
        for _ in range(2):
            env.reset_from_xml_string(xml)
            assert np.allclose(env.target_pos[:2], t, atol=1e-5) and np.allclose(patch_xy(env), t, atol=1e-5)
            assert env.soda_drawer_idx == drawer
        want = [-0.25, 0.11]
        env.set_ep_meta({"target_xy": want, "soda_drawer_idx": (drawer + 1) % 3})
        env.reset_from_xml_string(xml)                             # ep_meta wins over the XML
        obs = env._get_observations(force_update=True)
        assert np.allclose(env.target_pos[:2], want) and np.allclose(patch_xy(env), want)
        assert env.soda_drawer_idx == (drawer + 1) % 3
        assert np.linalg.norm(rendered_patch_xy(env, obs) - np.array(want)) < 0.01
        env.unset_ep_meta()

        # ---- 3. collection path: the saved XML / ep_meta is what the operator sees -----
        tmp = tempfile.mkdtemp()
        raw = os.path.join(tmp, "raw")
        os.makedirs(raw)
        wrapped = DataCollectionWrapper(env, raw)
        truth = []
        for seed in (10, 11):
            seed_episode(wrapped, seed)
            wrapped.reset()
            inner = wrapped.unwrapped
            t = np.array(inner.target_pos[:2])
            assert np.allclose(xml_patch_xy(wrapped._current_task_instance_xml), t, atol=1e-5), \
                "the episode XML stores a different target patch than the env shows"
            assert np.allclose(patch_xy(inner), t, atol=1e-5)
            for _ in range(3):
                wrapped.step(np.zeros(inner.action_dim))
            wrapped.successful = True                               # keep the episode
            assert save_ep_meta(wrapped)["target_xy"] == [float(v) for v in t]
            truth.append((t, inner.soda_drawer_idx))
        wrapped.reset()                                             # flush the last episode
        gather_demonstrations_as_hdf5(raw, tmp, json.dumps({"env_name": "FindSodaVision"}))
        with h5py.File(os.path.join(tmp, "demo.hdf5"), "r") as f:
            got = []
            for k in f["data"]:
                m = json.loads(f["data"][k].attrs["ep_meta"])
                assert np.allclose(xml_patch_xy(f["data"][k].attrs["model_file"]), m["target_xy"], atol=1e-5)
                got.append((np.array(m["target_xy"]), m["soda_drawer_idx"]))
        assert len(got) == 2
        for t, d in truth:
            assert any(np.allclose(t, g, atol=1e-9) and d == gd for g, gd in got), (t, got)
        env.close()
        q.put(("ok", ""))
    except Exception as e:  # pragma: no cover - reported by the parent
        import traceback
        q.put(("error", f"{e!r}\n{traceback.format_exc()}"))


@requires_robosuite
def test_find_soda_target_patch_is_consistent_on_every_reset_path():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_probe, args=(q,))
    p.start()
    p.join(600)
    assert not p.is_alive(), "find-soda probe timed out"
    status, msg = q.get(timeout=10)
    assert status == "ok", msg
