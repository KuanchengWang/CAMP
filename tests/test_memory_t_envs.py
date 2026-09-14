"""Memory-T-Bench env smoke tests (no policy)."""
import numpy as np
import pytest

import memory_t_bench


@pytest.mark.parametrize("task", sorted(memory_t_bench.TASKS))
def test_image_env_reset_step(task):
    env_cls = memory_t_bench.TASKS[task][1]
    env = env_cls(render_size=96)
    env.seed(0)
    obs = env.reset()
    assert obs["image"].shape == (3, 96, 96)
    assert obs["agent_pos"].shape == (2,)
    obs, reward, done, info = env.step(np.asarray(obs["agent_pos"], dtype=np.float64))
    assert obs["image"].shape == (3, 96, 96)
    assert env.render(mode="rgb_array").shape == (96, 96, 3)


def test_multi_goals_success_threshold_is_configurable():
    from memory_t_bench.envs.pusht_image_three_goals_env import PushTImageThreeGoalsEnv
    from memory_t_bench.envs.pusht_keypoints_three_goals_env import PushTKeypointsThreeGoalsEnv
    default = PushTImageThreeGoalsEnv(); default.seed(0); default.reset()
    assert default.success_threshold == pytest.approx(0.85)  # Memory-T-Bench Multi-Goals criterion
    strict = PushTImageThreeGoalsEnv(success_threshold=0.95); strict.seed(0); strict.reset()
    assert strict.success_threshold == pytest.approx(0.95)
    kp = PushTKeypointsThreeGoalsEnv(**PushTKeypointsThreeGoalsEnv.genenerate_keypoint_manager_params())
    kp.seed(0); kp.reset()
    assert kp.success_threshold == pytest.approx(0.85)
    from memory_t_bench.envs.pusht_env import PushTEnv
    base = PushTEnv(); base.seed(0); base.reset()
    assert base.success_threshold == pytest.approx(0.85)


def test_every_memory_t_task_uses_085_overlap():
    from memory_t_bench.envs.pusht_two_swap_env import PushTTwoSwapEnv
    from memory_t_bench.envs.pusht_three_goals_swap_env import PushTThreeGoalsSwapEnv
    from memory_t_bench.envs.pusht_keypoints_friction_three_tracks_env import PushTKeypointsFrictionThreeTracksEnv
    for cls in (PushTTwoSwapEnv, PushTThreeGoalsSwapEnv):
        env = cls(); env.seed(0); env.reset()
        assert env.success_threshold == pytest.approx(0.85), cls.__name__
    env = PushTKeypointsFrictionThreeTracksEnv(); env.seed(0); env.reset()
    assert env.coverage_threshold == pytest.approx(0.85)
