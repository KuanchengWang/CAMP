"""
Teleoperation script for InsertPegVision.

Per-reset randomisation:
    The env independently samples (a) which of the three holes is the
    "correct" one (deep enough for the peg to fully seat), (b) a small
    XY pose noise on the hole-board, and (c) a small XY pose noise on
    the peg-stand. The operator is told NOTHING about which hole is
    correct — they have to try.

Goal protocol:
    1. Grasp the peg by its handle, lift it from the stand.
    2. Try one hole — the SHORT (incorrect) holes bottom out the peg
       early (handle visibly above the rim). If wrong, lift the peg
       back out and try a DIFFERENT hole.
    3. Once the peg seats flush in the correct hole (handle resting
       on the rim), the episode auto-ends on success.

Failure (env hard-terminates the episode):
    Re-trying the SAME hole after it has already been proven not-fit
    (peg's bottom went past the entry threshold of that hole twice).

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

from memory_manip_bench.envs.insert_peg_vision import InsertPegVision
from memory_manip_bench.teleop.dataset_utils import gather_demonstrations_as_hdf5
from memory_manip_bench.teleop.teleop_node_utils import TeleopNode
from memory_manip_bench.teleop.teleop_session import (
    init_teleop_session, episode_seed, seed_episode, mark_saved,
    discard_episode, compile_session,
)
from memory_manip_bench.teleop.phantom import PhantomOmni


ENV_NAME = "InsertPegVision"
_HOLE_NAMES = {0: "FRONT", 1: "MIDDLE", 2: "BACK"}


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

    env = InsertPegVision(
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=True,
        renderer="mjviewer",
        render_camera="peg_focus_view",
        has_offscreen_renderer=True,
        use_camera_obs=False,
        control_freq=20,
        ignore_done=True,
    )

    env = VisualizationWrapper(env)
    env = DataCollectionWrapper(env, session["raw_dir"])

    device = PhantomOmni(env=env, ros_node=node, pos_sensitivity=1.0, rot_sensitivity=1.0)

    counts_by_hole = {0: 0, 1: 0, 2: 0}

    print("\n" + "=" * 60)
    print(" INSERT PEG TELEOPERATION (3-hole memory peg insertion)")
    print("=" * 60)

    try:
        while True:
            print(f"\n[Saved] {session['num_saved']} total. by-hidden-hole: {counts_by_hole}")
            user_input = input("Press [ENTER] to start (or 'q' to quit): ")
            if user_input.lower() == "q":
                break

            ep_seed = episode_seed(session)
            seed_episode(env, ep_seed)
            obs = env.reset()
            inner = env.unwrapped

            print(f"\n[Episode {session['num_saved'] + 1}] (seed={ep_seed}) "
                  f"Find the deep hole — DO NOT re-try a hole that already rejected the peg.")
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
            print(f"  correct hole was: {_HOLE_NAMES[final['correct_hole_idx']]}")
            print(f"  attempt counts: {final['attempt_count'].tolist()}, "
                  f"phase: {final['task_phase']}")

            save_input = "n" if failure_flag else input("\nSave this demonstration? (y/n): ")
            if save_input.lower() == "y":
                mark_saved(session)
                counts_by_hole[final["correct_hole_idx"]] = (
                    counts_by_hole.get(final["correct_hole_idx"], 0) + 1)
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
        print(f"by-hidden-hole: {counts_by_hole}")
        compile_session(session, env_info_json, gather_demonstrations_as_hdf5)
