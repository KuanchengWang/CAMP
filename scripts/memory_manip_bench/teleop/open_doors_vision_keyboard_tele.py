"""
Keyboard teleoperation script for OpenDoorsVision.
No ROS required — uses the built-in pynput Keyboard device.

Control mapping
---------------
Arrow UP / DOWN        move end-effector in +X / -X  (forward / back)
Arrow LEFT / RIGHT     move end-effector in -Y / +Y  (left / right)
.  (period)            move end-effector DOWN  (-Z)
;  (semicolon)         move end-effector UP    (+Z)
Spacebar               toggle gripper open / close
q                      abort current episode (discard prompt follows)
Ctrl+C                 exit the session and compile dataset

Orientation is hard-locked; no rotation keys are active.

Per-reset randomisation:
    The env independently samples (a) which ONE of the 3 doors is
    push-openable - the other 2 are fully locked - and (b) a small
    XY+yaw cabinet pose noise. Both are deterministic in the episode
    seed. The operator is told NOTHING about which door opens - they
    have to push each one to find out.

Goal protocol:
    1. Approach each door at most ONCE. The env counts an "attempt" on
       door i whenever the gripper crosses inside the proximity radius
       of door i's handle (after first having been outside the larger
       exit radius). Coming back to a door you already tried hard-fails
       the episode - you have to commit to your guess.
    2. Locked doors will not move at all; only the openable door swings.
    3. Episode auto-ends on success when the openable door has been
       pushed past the OPEN threshold (with no repeat attempts).

Failure (env hard-terminates the episode):
    Any door attempted more than once.
    On failure the teleop loop discards the demo automatically.

Crash / window-close recovery:
    session.json and the raw/ episode directories are written
    atomically to disk on every confirmed save, so shutting down the
    script at any point (including a viewer-window close that kills the
    process) never loses already-saved demos.  On the next startup the
    script automatically recompiles demo.hdf5 from whatever raw/
    directories are present before collecting new episodes.
"""

import signal
import time
import json
import numpy as np
from copy import deepcopy

from robosuite.controllers import load_composite_controller_config
from robosuite.wrappers import DataCollectionWrapper, VisualizationWrapper
from robosuite.controllers.composite.composite_controller import WholeBody
from robosuite.devices.keyboard import Keyboard

from memory_manip_bench.envs.open_doors_vision import OpenDoorsVision
from memory_manip_bench.teleop.dataset_utils import gather_demonstrations_as_hdf5
from memory_manip_bench.teleop.teleop_session import (
    init_teleop_session, episode_seed, seed_episode, mark_saved,
    discard_episode, compile_session,
)


ENV_NAME   = "OpenDoorsVision"
CONTROL_HZ = 20
_DOOR_NAMES = {0: "LEFT", 1: "MIDDLE", 2: "RIGHT"}

# Set by signal handlers or render-error catch; checked each loop iteration
# so we break out cleanly even when the viewer window is closed.
_stop_requested = False


def _request_stop(sig=None, frame=None):
    global _stop_requested
    _stop_requested = True


# Catch SIGTERM (e.g. `kill <pid>`) and SIGHUP (terminal closed) the same
# way as Ctrl+C so the finally block and compile step always run.
signal.signal(signal.SIGTERM, _request_stop)
signal.signal(signal.SIGHUP, _request_stop)


if __name__ == "__main__":
    controller_config = load_composite_controller_config(controller="BASIC", robot="Panda")
    config = {
        "env_name": ENV_NAME,
        "robots":   ["Panda"],
        "controller_configs": controller_config,
    }
    env_info_json = json.dumps(config)

    session = init_teleop_session(ENV_NAME)

    # ── Startup compile ────────────────────────────────────────────────
    # If the previous run was killed by a viewer-window close (X11 calls
    # exit() directly, bypassing Python finally), the raw/ dirs are safe
    # but demo.hdf5 may be stale.  Recompile now so no demos are lost.
    print("[session] Recompiling demo.hdf5 from raw/ (catches up from any previous crash)...")
    compile_session(session, env_info_json, gather_demonstrations_as_hdf5)
    print("[session] Startup compile done.")

    env = OpenDoorsVision(
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=True,
        renderer="mjviewer",
        has_offscreen_renderer=True,
        render_camera="doorview",
        use_camera_obs=False,
        control_freq=CONTROL_HZ,
        ignore_done=True,
        initialization_noise=None,
    )

    env = VisualizationWrapper(env)
    env = DataCollectionWrapper(env, session["raw_dir"])

    device = Keyboard(env=env, pos_sensitivity=1.0, rot_sensitivity=0.0)

    counts_by_door = {0: 0, 1: 0, 2: 0}

    print("\n" + "=" * 60)
    print(" OPEN DOORS TELEOPERATION  (keyboard)")
    print(" 3 doors — 1 push-openable, 2 locked")
    print(" Rule: each door may be approached at most ONCE.")
    print("=" * 60)
    print(" Arrow UP/DOWN    →  EEF forward / back  (+X / -X)")
    print(" Arrow LEFT/RIGHT →  EEF left  / right   (-Y / +Y)")
    print(" .  / ;           →  EEF down  / up      (-Z / +Z)")
    print(" Spacebar         →  toggle gripper")
    print(" q                →  abort episode")
    print(" Ctrl+C           →  exit & compile dataset")
    print("=" * 60)

    try:
        while not _stop_requested:
            print(f"\n[Saved] {session['num_saved']} total.  "
                  f"by-openable-door (0=LEFT 1=MID 2=RIGHT): {counts_by_door}")
            user_input = input("Press [ENTER] to start a new episode (or 'q' to quit): ")
            if user_input.strip().lower() == "q":
                break

            ep_seed = episode_seed(session)
            seed_episode(env, ep_seed)

            try:
                obs = env.reset()
            except Exception as exc:
                print(f"\n[!] env.reset() failed ({exc}); stopping session.")
                _request_stop()
                break

            inner = env.unwrapped

            print(f"\n[Episode {session['num_saved'] + 1}]  seed={ep_seed}")
            print("  Push each door once to find the one that opens.")
            print("  >>> Use arrow keys / . ; to move.  Space = gripper. <<<")

            device.start_control()

            success_hold_count = 10
            all_prev_gripper_actions = [
                {f"{arm}_gripper": np.zeros(robot.gripper[arm].dof)
                 for arm in robot.arms if robot.gripper[arm].dof > 0}
                for robot in env.robots
            ]

            failure_flag = False
            render_failed = False

            while not _stop_requested:
                start_time = time.time()

                active_robot   = env.robots[device.active_robot]
                input_ac_dict  = device.input2action()

                # 'q' key → input2action returns None
                if input_ac_dict is None:
                    print("\n[!] Episode aborted by operator.")
                    break

                action_dict = deepcopy(input_ac_dict)
                for arm in active_robot.arms:
                    if isinstance(active_robot.composite_controller, WholeBody):
                        ctrl_input_type = (
                            active_robot.composite_controller
                                        .joint_action_policy.input_type
                        )
                    else:
                        ctrl_input_type = active_robot.part_controllers[arm].input_type

                    if ctrl_input_type == "delta":
                        arm_action = input_ac_dict[f"{arm}_delta"].copy()
                        arm_action[3:6] = 0.0
                        action_dict[arm] = arm_action
                    elif ctrl_input_type == "absolute":
                        arm_action = input_ac_dict[f"{arm}_abs"].copy()
                        arm_action[3:6] = 0.0
                        action_dict[arm] = arm_action

                    arm_action[3:6] = 0.0
                    action_dict[arm] = arm_action

                env_action = [
                    robot.create_action_vector(all_prev_gripper_actions[i])
                    for i, robot in enumerate(env.robots)
                ]
                env_action[device.active_robot] = active_robot.create_action_vector(
                    action_dict
                )
                env_action = np.concatenate(env_action)

                for gripper_ac in all_prev_gripper_actions[device.active_robot]:
                    all_prev_gripper_actions[device.active_robot][gripper_ac] = (
                        action_dict[gripper_ac]
                    )

                try:
                    obs, reward, done, info = env.step(env_action)
                except Exception as exc:
                    print(f"\n[!] env.step() failed ({exc}); stopping session.")
                    render_failed = True
                    _request_stop()
                    break

                # Render — catching GLFW / GLX / X11 errors that occur
                # when the viewer window is closed while still running.
                try:
                    env.render()
                except Exception as exc:
                    print(f"\n[!] Render failed ({exc}); stopping session.")
                    render_failed = True
                    _request_stop()
                    break

                if done:
                    if inner.failed:
                        print(f"\n[X] Episode FAILED: {inner.failure_reason}")
                        failure_flag = True
                    elif inner._check_success():
                        print("\n[*] Goal reached!")
                    else:
                        print("\n[!] Episode ended.")
                    break

                if inner.failed:
                    print(f"\n[X] Episode FAILED: {inner.failure_reason}")
                    failure_flag = True
                    break

                if inner._check_success():
                    print(f"[*] Success! Hold for {success_hold_count} more steps...")
                    success_hold_count -= 1
                else:
                    success_hold_count = 10
                if success_hold_count <= 0:
                    print("\n[*] Goal reached!")
                    break

                elapsed = time.time() - start_time
                wait    = (1.0 / CONTROL_HZ) - elapsed
                if wait > 0:
                    time.sleep(wait)

            # ── Post-episode summary ──────────────────────────────────────
            if render_failed:
                # Window was closed mid-episode; discard the in-flight
                # partial episode (already-saved ones are untouched).
                print("[!] Discarding in-flight episode due to render failure.")
                try:
                    discard_episode(env)
                except Exception:
                    pass
                break

            final        = inner.task_info()
            openable_idx = final["openable_door_idx"]
            print(f"  openable door: {openable_idx} ({_DOOR_NAMES.get(openable_idx, '?')})")
            print(f"  tried mask: {final['tried_mask'].tolist()},  "
                  f"opened mask: {final['opened_mask'].tolist()}")
            print(f"  per-door attempts: {final['door_attempt_count'].tolist()},  "
                  f"total: {final['total_attempts']},  phase: {final['task_phase']}")

            save_input = "n" if failure_flag else input("\nSave this demonstration? (y/n): ")
            if save_input.strip().lower() == "y":
                mark_saved(session)
                counts_by_door[openable_idx] = counts_by_door.get(openable_idx, 0) + 1
                print(f"[+] Saved episode {session['num_saved']}  (seed={ep_seed}).")
            else:
                print(f"[-] Discarding episode (seed={ep_seed}); will retry same config.")
                discard_episode(env)

    except KeyboardInterrupt:
        print("\n[!] Session interrupted by user (Ctrl+C).")
    finally:
        # env.close() can itself raise a GLFWError when the window was
        # already destroyed by the X11 BadWindow error — guard it so
        # compile_session always runs regardless.
        try:
            env.close()
        except Exception as exc:
            print(f"[!] env.close() raised {exc!r} (ignored).")

        print(f"\nCompiling {session['num_saved']} saved demonstrations into .hdf5 ...")
        print(f"by-openable-door counts: {counts_by_door}")
        compile_session(session, env_info_json, gather_demonstrations_as_hdf5)
        print("[session] Done. You can safely restart the script to collect more demos.")
