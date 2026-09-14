"""Memory-T-Bench: partially observable, contact-rich 2D pushing tasks (pymunk).

Task names follow https://robo-camp.github.io/ ; the environments are
PushT-derived (Chi et al., Diffusion Policy) and live in ``memory_t_bench.envs``.

| task (config name) | website name | image env                        | keypoint env                        | hidden information                    |
|--------------------|--------------|----------------------------------|-------------------------------------|---------------------------------------|
| multi_goals        | Multi-Goals  | PushTImageThreeGoalsEnv          | PushTKeypointsThreeGoalsEnv         | which of the three goals is done      |
| swap_direct        | Swap-Direct  | PushTImageTwoSwapEnv             | PushTTwoSwapEnv                     | where each T block started            |
| swap_shuffle       | Swap-Shuffle | PushTImageThreeGoalsSwapEnv      | PushTThreeGoalsSwapEnv              | where each T block started            |
| find_track         | Find-Track   | PushTImageFrictionThreeTracksEnv | PushTKeypointsFrictionThreeTracksEnv| which track is passable               |

Demonstrations are collected with ``scripts/memory_t_bench/collect_<task>.py`` and
released as ``harrywang01/Memory-T-Bench`` (``<task>/data.zarr.zip``).
"""
from memory_t_bench.envs.pusht_image_three_goals_env import PushTImageThreeGoalsEnv
from memory_t_bench.envs.pusht_keypoints_three_goals_env import PushTKeypointsThreeGoalsEnv
from memory_t_bench.envs.pusht_image_two_swap_env import PushTImageTwoSwapEnv
from memory_t_bench.envs.pusht_two_swap_env import PushTTwoSwapEnv
from memory_t_bench.envs.pusht_image_three_goals_swap_env import PushTImageThreeGoalsSwapEnv
from memory_t_bench.envs.pusht_three_goals_swap_env import PushTThreeGoalsSwapEnv
from memory_t_bench.envs.pusht_image_friction_three_tracks_env import PushTImageFrictionThreeTracksEnv
from memory_t_bench.envs.pusht_keypoints_friction_three_tracks_env import PushTKeypointsFrictionThreeTracksEnv

# config/task name -> (website name, image env, keypoint env, HF folder)
TASKS = {
    "multi_goals":  ("Multi-Goals",  PushTImageThreeGoalsEnv,          PushTKeypointsThreeGoalsEnv,          "multi-goals"),
    "swap_direct":  ("Swap-Direct",  PushTImageTwoSwapEnv,             PushTTwoSwapEnv,                      "swap-direct"),
    "swap_shuffle": ("Swap-Shuffle", PushTImageThreeGoalsSwapEnv,      PushTThreeGoalsSwapEnv,               "swap-shuffle"),
    "find_track":   ("Find-Track",   PushTImageFrictionThreeTracksEnv, PushTKeypointsFrictionThreeTracksEnv, "find-track"),
}
HF_REPO_ID = "harrywang01/Memory-T-Bench"
