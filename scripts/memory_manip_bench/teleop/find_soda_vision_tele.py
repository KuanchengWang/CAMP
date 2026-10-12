"""
Teleoperation script for FindSodaVision.

Per-reset randomisation:
    The env independently samples (a) which drawer hides the soda
    (top / middle / bottom), (b) a small XY+yaw cabinet pose noise, and
    (c) the target patch location on the table. The operator is told
    NOTHING about which drawer holds the soda — they have to search.

Goal protocol:
    1. Open drawers one at a time. If the open drawer doesn't contain
       the soda, close it and try a different one.
    2. Once the soda is visible, pick it out of the drawer and place
       it on the red target patch.
    3. Open the gripper to release; episode auto-ends on success.

Failure (env hard-terminates the episode):
    Re-opening a drawer that was already explored and closed.

The teleop loop will print the per-episode hidden assignment AFTER the
operator finishes the episode (for accounting), but does NOT show it
during the episode.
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

from memory_manip_bench.envs.find_soda_vision import FindSodaVision
from memory_manip_bench.teleop.dataset_utils import gather_demonstrations_as_hdf5
from memory_manip_bench.teleop.teleop_node_utils import TeleopNode
from memory_manip_bench.teleop.teleop_session import (
    init_teleop_session, episode_seed, seed_episode, mark_saved,
    discard_episode, compile_session, save_ep_meta,
)
from memory_manip_bench.teleop.phantom import PhantomOmni


ENV_NAME = "FindSodaVision"
_DRAWER_NAMES = {0: "TOP", 1: "MIDDLE", 2: "BOTTOM"}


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

    env = FindSodaVision(
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=True,
        renderer="mjviewer",
        has_offscreen_renderer=True,
        render_camera="drawerview",
        use_camera_obs=False,
        control_freq=20,
        ignore_done=True,
    )

    env = VisualizationWrapper(env)
    env = DataCollectionWrapper(env, session["raw_dir"])

    device = PhantomOmni(env=env, ros_node=node, pos_sensitivity=1.0, rot_sensitivity=1.0)

    counts_by_drawer = {0: 0, 1: 0, 2: 0}

    print("\n" + "=" * 60)
    print(" FIND SODA TELEOPERATION (3-drawer search & place)")
    print("=" * 60)

    try:
        while True:
            print(f"\n[Saved] {session['num_saved']} total. by-hidden-drawer: {counts_by_drawer}")
            user_input = input("Press [ENTER] to start (or 'q' to quit): ")
            if user_input.lower() == "q":
                break

            ep_seed = episode_seed(session)
            seed_episode(env, ep_seed)
            obs = env.reset()
            inner = env.unwrapped

            print(f"\n[Episode {session['num_saved'] + 1}] (seed={ep_seed}) "
                  f"Search the drawers — DO NOT re-open one that was empty.")
            print("  >>> Recording... press SHIFT to start moving the master arm. <<<")

            device.start_control()

            success_hold_count = 10
            all_prev_gripper_actions = [
                {f"{arm}_gripper": np.zeros(robot.gripper[arm].dof)
                 for arm in robot.arms if robot.gripper[arm].dof > 0}
                for robot in env.robots
            ]

            failure_flag = False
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

                if inner.failed:
                    print(f"\n[X] Episode FAILED: {inner.failure_reason}")
                    failure_flag = True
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
            print(f"  hidden drawer was: {_DRAWER_NAMES[final['soda_drawer_idx']]}")
            print(f"  explored mask: {final['explored_mask']}, phase: {final['task_phase']}")
            print(f"  target patch xy: {np.round(final['target_pos'][:2], 3)}, "
                  f"soda xy: {np.round(final['soda_xyz'][:2], 3)}")

            save_input = "n" if failure_flag else input("\nSave this demonstration? (y/n): ")
            if save_input.lower() == "y":
                # target patch position + hidden drawer of THIS episode
                save_ep_meta(env)
                mark_saved(session)
                counts_by_drawer[final["soda_drawer_idx"]] = (
                    counts_by_drawer.get(final["soda_drawer_idx"], 0) + 1)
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
        print(f"by-hidden-drawer: {counts_by_drawer}")
        compile_session(session, env_info_json, gather_demonstrations_as_hdf5)
