"""Memory-Manip-Bench: memory-dependent tabletop manipulation tasks (robosuite / MuJoCo).

Seven tasks for a Franka Panda (names follow https://robo-camp.github.io/), built on
stock ``robosuite`` 1.5.1.  Importing this package registers the environments with
``robosuite.make``; ``memory_manip_bench.make_env`` is a thin convenience wrapper.

| task (config name) | website name     | robosuite env (``env_name``)                 | task camera      | hidden information                                  |
|--------------------|------------------|----------------------------------------------|------------------|-----------------------------------------------------|
| uncover_blocks     | Uncover-Blocks   | UncoverBlockVisionHard                       | agentview        | which cover hides the block (each may be lifted once) |
| swap_block         | Swap-Block       | FruitSwapEasy (FruitSwapVision: random buffer) | peg_focus_view | where each block started before the swap            |
| probe_insert       | Probe-Insert     | InsertPegVision                              | peg_focus_view   | which hole accepts the peg (re-trying fails)        |
| button_lightbulb   | Button-Lightbulb | ButtonLightbulbVision                        | agentview        | the hidden button -> bulb wiring                    |
| stack_lego         | Stack-Lego       | LegoStackingVision                           | peg_focus_view   | which brick fits which stud pattern                 |
| find_soda          | Find-Soda        | FindSodaVision                               | drawerview       | which drawer holds the can                          |
| open_door          | Open-Door        | OpenDoorsVision                              | doorview         | which door is unlocked (each may be tried once)     |

Every env exposes ``_check_success()`` / ``_check_failure()`` (sparse reward +
early termination in CAMP's rollout wrapper) and ``task_info()``.  Demonstrations
are collected by teleoperation (``scripts/memory_manip_bench/teleop``) and
released as ``harrywang01/Memory-Manip-Bench`` (one robomimic-style hdf5 per task).
"""
from memory_manip_bench.envs import (  # noqa: F401  (import == registration with robosuite)
    ButtonLightbulbVision,
    FindSodaVision,
    FruitSwapEasy,
    FruitSwapVision,
    InsertPegVision,
    LegoStackingVision,
    OpenDoorsVision,
    UncoverBlockVisionHard,
)

# config/task name -> (website name, env_name, task camera, released hdf5)
TASKS = {
    "uncover_blocks":   ("Uncover-Blocks",   "UncoverBlockVisionHard", "agentview",      "image_uncoverblock.hdf5"),
    "swap_block":       ("Swap-Block",       "FruitSwapEasy",          "peg_focus_view", "image_blockswap.hdf5"),
    "probe_insert":     ("Probe-Insert",     "InsertPegVision",        "peg_focus_view", "image_insertpeg.hdf5"),
    "button_lightbulb": ("Button-Lightbulb", "ButtonLightbulbVision",  "agentview",      "image_buttonlightbulb.hdf5"),
    "stack_lego":       ("Stack-Lego",       "LegoStackingVision",     "peg_focus_view", "image_legostacking.hdf5"),
    "find_soda":        ("Find-Soda",        "FindSodaVision",         "drawerview",     "image_findsoda.hdf5"),
    "open_door":        ("Open-Door",        "OpenDoorsVision",        "doorview",       "image_opendoors.hdf5"),
}
HF_REPO_ID = "harrywang01/Memory-Manip-Bench"

ENV_NAMES = ["UncoverBlockVisionHard", "FruitSwapVision", "FruitSwapEasy", "InsertPegVision",
             "ButtonLightbulbVision", "LegoStackingVision", "FindSodaVision", "OpenDoorsVision"]


def make_env(env_name: str, **env_kwargs):
    """``robosuite.make`` for a Memory-Manip-Bench env.

    Also activates the ``robot0_joint_pos`` observable, which the data-collection
    build of robosuite reported by default, so observation dictionaries match the
    released datasets.
    """
    import robosuite

    env = robosuite.make(env_name, **env_kwargs)
    try:
        env.modify_observable("robot0_joint_pos", "active", True)
    except Exception:  # pragma: no cover - observable absent for exotic robots
        pass
    return env
