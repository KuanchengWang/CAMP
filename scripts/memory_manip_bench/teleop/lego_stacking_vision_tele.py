"""
Teleoperation script for LegoStackingVision.

Per-reset randomisation:
    The env independently samples (a) which colour (RED / BLUE) is the
    "star" brick this episode — its solid bottom can only sit flush on
    the build pad, never flush on top of another brick — and (b) which
    start spot each brick occupies.  The bricks look identical from
    above; the operator does not know which is the star until they
    attempt to stack.

Goal protocol (intended solution trajectory):

    Attempt 1 — no prior information:
      1. Pick one brick and place it on the gray build pad.
      2. Pick the other brick and place it on top.
         • If the top brick seats FLUSH → SUCCESS (hollow bottom = normal).
         • If the top brick rides ~7 mm ABOVE FLUSH → wrong order
           (solid bottom = star is on top).  The env auto-respawns the
           bricks to their ORIGINAL start positions with THE SAME
           colour-type assignment.  Keep going in the same episode.

    Attempt 2+ — with memory of the wrong-order outcome:
      3. Pick the brick whose colour caused the raised stack first, and
         place it on the pad (this is the star — it belongs at the bottom).
      4. Pick the remaining brick and place it on top → SUCCESS.

Failure:
    Horizon timeout without completing a stable 2-tower with the star
    brick at the bottom.

The teleop loop prints the per-episode hidden assignment AFTER the
operator finishes (for accounting), but does NOT show it during the
episode so the dataset reflects genuine exploration.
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

from memory_manip_bench.envs.lego_stacking_vision import (
    LegoStackingVision,
    _COLOR_NAMES,
)
from memory_manip_bench.teleop.dataset_utils import gather_demonstrations_as_hdf5
from memory_manip_bench.teleop.teleop_node_utils import TeleopNode
from memory_manip_bench.teleop.teleop_session import (
    init_teleop_session, episode_seed, seed_episode, mark_saved,
    discard_episode, compile_session,
)
from memory_manip_bench.teleop.phantom import PhantomOmni


ENV_NAME = "LegoStackingVision"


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

    env = LegoStackingVision(
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=True,
        renderer="mjviewer",
        has_offscreen_renderer=True,
        use_camera_obs=False,
        control_freq=20,
        ignore_done=True,
        hard_reset=False,
    )

    env = VisualizationWrapper(env)
    env = DataCollectionWrapper(env, session["raw_dir"])

    device = PhantomOmni(env=env, ros_node=node, pos_sensitivity=1.0, rot_sensitivity=1.0)

    counts_by_star_color = {0: 0, 1: 0}
    counts_first_try     = 0   # successes with num_attempts == 0
    counts_with_retry    = 0   # successes with num_attempts > 0

    print("\n" + "=" * 60)
    print(" LEGO STACKING TELEOPERATION (2-brick hidden-order memory task)")
    print("=" * 60)
    print(" Protocol:")
    print("   1. Place one brick on the gray pad.")
    print("   2. Place the other brick on top.")
    print("      • Flush stack       → SUCCESS")
    print("      • Raised ~7 mm      → wrong order: bricks respawn at the")
    print("        same positions; remember which colour was on top and")
    print("        place that one at the BOTTOM next time.")
    print("=" * 60)

    try:
        while True:
            print(
                f"\n[Saved] {session['num_saved']} total. "
                f"by-star-color: { {_COLOR_NAMES[k]: v for k, v in counts_by_star_color.items()} }  "
                f"first-try: {counts_first_try}  with-retry: {counts_with_retry}"
            )
            user_input = input("Press [ENTER] to start (or 'q' to quit): ")
            if user_input.lower() == "q":
                break

            ep_seed = episode_seed(session)
            seed_episode(env, ep_seed)
            obs = env.reset()
            inner = env.unwrapped

            print(
                f"\n[Episode {session['num_saved'] + 1}] (seed={ep_seed}) "
                f"Stack the 2 bricks with the star (solid bottom) at the BOTTOM."
            )
            print("  >>> Recording... press SHIFT to start moving the master arm. <<<")

            device.start_control()

            success_hold_count = 10
            all_prev_gripper_actions = [
                {f"{arm}_gripper": np.zeros(robot.gripper[arm].dof)
                 for arm in robot.arms if robot.gripper[arm].dof > 0}
                for robot in env.robots
            ]

            failure_flag = False
            last_num_attempts = 0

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
                        failure_flag = True
                    elif inner._check_success():
                        print("\n[*] Goal reached!")
                    else:
                        print("\n[!] Episode ended.")
                        failure_flag = True
                    break

                # Notify operator when the env performed a mid-episode respawn.
                cur_attempts = inner.num_attempts
                if cur_attempts > last_num_attempts:
                    star_color = _COLOR_NAMES[int(inner.color_perm[0])]
                    print(
                        f"\n  [!] Wrong order detected — bricks respawned at "
                        f"original positions (attempt {cur_attempts}). "
                        f"Place the {star_color} brick at the BOTTOM this time."
                    )
                    last_num_attempts = cur_attempts

                # Hard termination on protocol violation — collected data
                # is kept in memory so the operator can still choose to
                # save the failed run (useful as a negative example) or
                # discard via the y/n prompt below.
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
            star_c = int(final["star_color_idx"])
            na     = int(final["num_attempts"])
            print(f"  star colour was : {_COLOR_NAMES[star_c]}")
            print(f"  normal colour was: {_COLOR_NAMES[int(final['normal_color_idx'])]}")
            print(f"  num_attempts    : {na}")
            print(f"  color_perm: {final['color_perm'].tolist()}, "
                  f"slot_perm: {final['slot_perm'].tolist()}, "
                  f"brick_in_slot: {final['brick_in_slot'].tolist()}, "
                  f"phase: {final['task_phase']}")

            save_input = "n" if failure_flag else input("\nSave this demonstration? (y/n): ")
            if save_input.lower() == "y":
                mark_saved(session)
                counts_by_star_color[star_c] = counts_by_star_color.get(star_c, 0) + 1
                if na == 0:
                    counts_first_try += 1
                else:
                    counts_with_retry += 1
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
        print(
            f"by-star-color: { {_COLOR_NAMES[k]: v for k, v in counts_by_star_color.items()} }  "
            f"first-try: {counts_first_try}  with-retry: {counts_with_retry}"
        )
        compile_session(session, env_info_json, gather_demonstrations_as_hdf5)
