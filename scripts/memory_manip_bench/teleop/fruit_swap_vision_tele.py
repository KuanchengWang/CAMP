"""
Teleoperation for the (revised) FruitSwapVision task.

Per-reset randomisation:
    Each episode the env independently samples (a) which patch is the
    EMPTY buffer and (b) the magenta/cyan assignment to the two non-empty
    patches. The operator is no longer asked for "which class first" or
    "flip y/n" — instead the assignment is printed at episode start and
    the operator picks whichever cube is geometrically convenient as the
    first mover.

Free-choice 3-step protocol:
    (1) Move EITHER cube from its start patch -> the empty buffer patch.
    (2) Move the OTHER cube from its start patch -> the FIRST mover's
        original start patch.
    (3) Move the FIRST mover from the buffer patch -> the SECOND mover's
        original start patch.

The phase machine in the env credits each phase only when the
corresponding cube is within `dist_threshold` of the target patch AND the
gripper has been opened (so "let go before the env counts it"). After all
three phases credit, success holds for `success_hold_count` steps and the
episode auto-terminates.

Per-episode bookkeeping is intentionally light — the env tells you which
patch is which (`empty_idx`, `magenta_start_idx`, `cyan_start_idx`) and
who the first mover ended up being (`first_mover`).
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

from memory_manip_bench.envs.fruit_swap_vision import FruitSwapVision
from memory_manip_bench.teleop.dataset_utils import gather_demonstrations_as_hdf5
from memory_manip_bench.teleop.teleop_node_utils import TeleopNode
from memory_manip_bench.teleop.teleop_session import (
    init_teleop_session, episode_seed, seed_episode, mark_saved,
    discard_episode, compile_session,
)
from memory_manip_bench.teleop.phantom import PhantomOmni


ENV_NAME = "FruitSwapVision"
_PATCH_NAMES = {0: "RED", 1: "BLUE", 2: "GREEN"}


def _print_assignment(info):
    print(
        "  EMPTY patch :", _PATCH_NAMES[info["empty_idx"]],
        "| MAGENTA start:", _PATCH_NAMES[info["magenta_start_idx"]],
        "(target", _PATCH_NAMES[info["magenta_target_idx"]] + ")",
        "| CYAN start:", _PATCH_NAMES[info["cyan_start_idx"]],
        "(target", _PATCH_NAMES[info["cyan_target_idx"]] + ")",
    )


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

    env = FruitSwapVision(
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

    counts_by_assignment = {}  # (empty, m_start, c_start) -> int
    counts_by_first_mover = {"magenta": 0, "cyan": 0}

    print("\n" + "=" * 50)
    print(" FRUIT SWAP TELEOPERATION (3-patch buffer swap)")
    print("=" * 50)

    try:
        while True:
            print(f"\n[Saved] {session['num_saved']} total."
                  f" first_mover counts: {counts_by_first_mover}")
            user_input = input("Press [ENTER] to start (or 'q' to quit): ")
            if user_input.lower() == "q":
                break

            ep_seed = episode_seed(session)
            seed_episode(env, ep_seed)
            obs = env.reset()
            inner = env.unwrapped
            assignment = inner.swap_info()

            print(f"\n[Episode {session['num_saved'] + 1}] (seed={ep_seed})")
            _print_assignment(assignment)
            print("  Pick whichever cube is convenient as the first mover.")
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

                # Hard termination on protocol violation — collected data
                # is kept in memory so the operator can still choose to
                # save the failed run (useful as a negative example) or
                # discard via the y/n prompt below.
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

            final = inner.swap_info()
            print(f"  Phase reached: {final['task_phase']}, first_mover: {final['first_mover']}")
            save_input = input("\nSave this demonstration? (y/n): ")
            if save_input.lower() == "y":
                mark_saved(session)
                key = (final["empty_idx"], final["magenta_start_idx"], final["cyan_start_idx"])
                counts_by_assignment[key] = counts_by_assignment.get(key, 0) + 1
                if final["first_mover"] in counts_by_first_mover:
                    counts_by_first_mover[final["first_mover"]] += 1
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
        print(f"first_mover counts: {counts_by_first_mover}")
        print(f"assignment counts (empty, magenta_start, cyan_start): {counts_by_assignment}")
        compile_session(session, env_info_json, gather_demonstrations_as_hdf5)
