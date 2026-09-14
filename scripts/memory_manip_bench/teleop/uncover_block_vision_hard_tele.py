"""
Teleoperation script for UncoverBlockVisionHard (4-cover variant).

Per-reset randomisation:
    The env independently samples (a) which of the FOUR identical
    light-blue covers conceals the red block (LEFT / MID_LEFT /
    MID_RIGHT / RIGHT), (b) small XY pose noise on each cover slot,
    and (c) small XY pose noise on the block within its cover's
    interior. The covers are visually identical from above; the
    operator does NOT know which one hides the block until they
    lift it.

Goal protocol:
    1. Pick a cover by its handle and lift it past the lift threshold
       (~15 cm above the table).
    2. If the red block is exposed underneath, you're done — episode
       auto-ends on success.
    3. Otherwise, set the cover back down on the table and try a
       DIFFERENT cover. You have at most 4 lift attempts.

Failure (env hard-terminates the episode):
    Re-lifting a cover that was previously lifted-and-set-down
    (memory failure), OR exceeding the 4-lift budget without
    revealing the block.

The teleop loop will print the per-episode hidden assignment AFTER
the operator finishes the episode (for accounting), but does NOT show
it during the episode.
"""

import time
import json
import rclpy
import numpy as np
from copy import deepcopy

import robosuite as suite
from robosuite.controllers import load_composite_controller_config
from robosuite.wrappers import DataCollectionWrapper, VisualizationWrapper
from robosuite.controllers.composite.composite_controller import WholeBody

from memory_manip_bench.envs.uncover_block_vision_hard import (
    UncoverBlockVisionHard,
    _SLOT_NAMES,
)
from memory_manip_bench.teleop.dataset_utils import gather_demonstrations_as_hdf5
from memory_manip_bench.teleop.teleop_node_utils import TeleopNode
from memory_manip_bench.teleop.teleop_session import (
    init_teleop_session, episode_seed, seed_episode, mark_saved,
    discard_episode, compile_session,
)
from memory_manip_bench.teleop.phantom import PhantomOmni


ENV_NAME = "UncoverBlockVisionHard"


if __name__ == "__main__":
    rclpy.init()
    node = TeleopNode()
    print("ROS 2 Started. Waiting for /arm/measured_cp...")
    while node.master_position is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    print("[!] Phantom Omni connected.")

    controller_config = load_composite_controller_config(controller="BASIC", robot="Panda")

    config = {
        "env_name": ENV_NAME,
        "robots": ["Panda"],
        "controller_configs": controller_config,
    }
    env_info_json = json.dumps(config)

    session = init_teleop_session(ENV_NAME)

    env = UncoverBlockVisionHard(
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=True,
        renderer="mjviewer",
        has_offscreen_renderer=True,
        use_camera_obs=False,
        render_camera="agentview",
        control_freq=20,
        ignore_done=True,
    )

    env = VisualizationWrapper(env)
    env = DataCollectionWrapper(env, session["raw_dir"])

    device = PhantomOmni(env=env, ros_node=node, pos_sensitivity=1.0, rot_sensitivity=1.0)

    counts_by_block_slot = {i: 0 for i in _SLOT_NAMES}

    print("\n" + "=" * 60)
    print(" UNCOVER BLOCK TELEOPERATION (4-cover hidden-block search)")
    print("=" * 60)

    try:
        while True:
            print(f"\n[Saved] {session['num_saved']} total. by-hidden-block-slot: "
                  f"{ {_SLOT_NAMES[k]: v for k, v in counts_by_block_slot.items()} }")
            user_input = input("Press [ENTER] to start (or 'q' to quit): ")
            if user_input.lower() == "q":
                break

            ep_seed = episode_seed(session)
            seed_episode(env, ep_seed)
            obs = env.reset()
            inner = env.unwrapped

            print(f"\n[Episode {session['num_saved'] + 1}] (seed={ep_seed}) "
                  f"Find the red block — DO NOT re-lift a cover that was already set down.")
            print("  >>> Recording... press SHIFT to start moving the master arm. <<<")

            device.start_control()

            success_hold_count = 10
            all_prev_gripper_actions = [
                {f"{arm}_gripper": np.zeros(robot.gripper[arm].dof)
                 for arm in robot.arms if robot.gripper[arm].dof > 0}
                for robot in env.robots
            ]

            while True:
                start_time = time.time()
                rclpy.spin_once(node, timeout_sec=0.001)

                active_robot = env.robots[device.active_robot]
                input_ac_dict = device.input2action()
                if input_ac_dict is None:
                    print("\n[!] ESC pressed. Halting current demonstration.")
                    break

                action_dict = deepcopy(input_ac_dict)
                for arm in active_robot.arms:
                    if isinstance(active_robot.composite_controller, WholeBody):
                        controller_input_type = active_robot.composite_controller.joint_action_policy.input_type
                    else:
                        controller_input_type = active_robot.part_controllers[arm].input_type
                    if controller_input_type == "delta":
                        action_dict[arm] = input_ac_dict[f"{arm}_delta"]
                    elif controller_input_type == "absolute":
                        action_dict[arm] = input_ac_dict[f"{arm}_abs"]

                env_action = [robot.create_action_vector(all_prev_gripper_actions[i])
                              for i, robot in enumerate(env.robots)]
                env_action[device.active_robot] = active_robot.create_action_vector(action_dict)
                env_action = np.concatenate(env_action)

                for gripper_ac in all_prev_gripper_actions[device.active_robot]:
                    all_prev_gripper_actions[device.active_robot][gripper_ac] = action_dict[gripper_ac]

                obs, reward, done, info = env.step(env_action)
                env.render()

                # Stop stepping once the env has terminated to avoid
                # "executing action in terminated episode" errors.
                if done:
                    if inner.failed:
                        print(f"\n[X] Episode FAILED: {inner.failure_reason}")
                    elif inner._check_success():
                        print("\n[*] Goal reached!")
                    else:
                        print("\n[!] Episode ended.")
                    break

                if inner.failed:
                    print(f"\n[X] Episode FAILED: {inner.failure_reason}")
                    break

                if inner._check_success():
                    print(f"[*] Success condition met! Hold for {success_hold_count} more steps...")
                    success_hold_count -= 1
                else:
                    success_hold_count = 10

                if success_hold_count <= 0:
                    print("\n[*] Goal reached!")
                    break

                diff = (1 / 20) - (time.time() - start_time)
                if diff > 0:
                    time.sleep(diff)

            final = inner.task_info()
            bs = int(final["block_slot"])
            discovered_idx = int(final.get("discovered_cover_idx", -1))
            if discovered_idx >= 0:
                print(f"  block was exposed under: {_SLOT_NAMES[discovered_idx]}")
            else:
                print(f"  block was hidden under: {_SLOT_NAMES[bs]}")
            print(f"  cover_attempt_count: {final['cover_attempt_count'].tolist()}, "
                  f"total_lifts: {final['total_lifts']}, "
                  f"phase: {final['task_phase']}")

            save_input = input("\nSave this demonstration? (y/n): ")
            if save_input.lower() == "y":
                mark_saved(session)
                counts_by_block_slot[bs] = counts_by_block_slot.get(bs, 0) + 1
                print(f"[+] Saved episode {session['num_saved']} (seed={ep_seed}).")
            else:
                print(f"[-] Discarding episode (seed={ep_seed}); will retry same configuration.")
                discard_episode(env)

    except KeyboardInterrupt:
        print("\n[!] Pipeline interrupted by user.")
    finally:
        rclpy.shutdown()
        env.close()

        print(f"\nCompiling {session['num_saved']} saved demonstrations into `.hdf5` dataset...")
        print(f"by-hidden-block-slot: "
              f"{ {_SLOT_NAMES[k]: v for k, v in counts_by_block_slot.items()} }")
        compile_session(session, env_info_json, gather_demonstrations_as_hdf5)
