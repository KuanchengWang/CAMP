"""
Teleoperation script for OpenDoorsVision.

Per-reset randomisation:
    The env independently samples (a) which doors are PUSH-to-open and
    which are PULL-to-open (deterministic via numpy global RNG / seed),
    and (b) a small XY+yaw cabinet pose noise. The operator is told
    NOTHING about which doors are which - they have to attempt each
    one to find out.

Goal protocol:
    1. Attempt each of the 3 doors at least once. (An "attempt" is
       defined as the door's hinge moving past 5 deg in either direction.)
    2. After all 3 doors have been attempted, revisit the doors that
       did NOT open (i.e. the wrong direction was tried) and open them
       in the correct direction.
    3. Episode auto-ends on success when all 3 doors are simultaneously
       open AND total_attempts <= max_attempts (default 6).

Failure (env hard-terminates the episode):
    total_attempts > max_attempts.
    On failure the teleop loop discards the demo automatically, prompts
    the operator (skipping the y/n) and resets for the next episode.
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

from memory_manip_bench.envs.open_doors_vision import OpenDoorsVision
from memory_manip_bench.teleop.dataset_utils import gather_demonstrations_as_hdf5
from memory_manip_bench.teleop.teleop_node_utils import TeleopNode
from memory_manip_bench.teleop.teleop_session import (
    init_teleop_session, episode_seed, seed_episode, mark_saved,
    discard_episode, compile_session,
)
from memory_manip_bench.teleop.phantom import PhantomOmni


ENV_NAME = "OpenDoorsVision"
_DOOR_NAMES = {0: "LEFT", 1: "MIDDLE", 2: "RIGHT"}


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

    env = OpenDoorsVision(
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=True,
        renderer="mjviewer",
        has_offscreen_renderer=True,
        use_camera_obs=False,
        control_freq=20,
        ignore_done=True,
    )

    env = VisualizationWrapper(env)
    env = DataCollectionWrapper(env, session["raw_dir"])

    device = PhantomOmni(env=env, ros_node=node, pos_sensitivity=1.0, rot_sensitivity=1.0)

    counts_by_combo = {}  # tuple(correct_pull) -> int

    print("\n" + "=" * 60)
    print(" OPEN DOORS TELEOPERATION (3 doors, push-or-pull, budget=6)")
    print("=" * 60)

    try:
        while True:
            print(f"\n[Saved] {session['num_saved']} total. by-combo (correct_pull): {counts_by_combo}")
            user_input = input("Press [ENTER] to start (or 'q' to quit): ")
            if user_input.lower() == "q":
                break

            ep_seed = episode_seed(session)
            seed_episode(env, ep_seed)
            obs = env.reset()
            inner = env.unwrapped

            print(f"\n[Episode {session['num_saved'] + 1}] (seed={ep_seed}) "
                  f"Attempt each door, then re-open the closed ones.")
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

                # Hard-terminate on protocol failure (budget exceeded).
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
            print(f"  correct_pull (1=pull, 0=push): {final['correct_pull'].tolist()}")
            print(f"  tried mask: {final['tried_mask'].tolist()}, opened mask: {final['opened_mask'].tolist()}")
            print(f"  total attempts: {final['total_attempts']}/{final['max_attempts']}, phase: {final['task_phase']}")

            # On failure, AUTOMATICALLY discard (no prompt) and reset.
            save_input = "n" if failure_flag else input("\nSave this demonstration? (y/n): ")
            if save_input.lower() == "y":
                mark_saved(session)
                key = tuple(int(x) for x in final["correct_pull"].tolist())
                counts_by_combo[key] = counts_by_combo.get(key, 0) + 1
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
        print(f"by-combo counts: {counts_by_combo}")
        compile_session(session, env_info_json, gather_demonstrations_as_hdf5)
