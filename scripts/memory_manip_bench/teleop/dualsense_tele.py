"""
Unified DualSense Edge teleoperation for POMDP vision tasks.

Usage
-----
    python scripts/memory_manip_bench/teleop/dualsense_tele.py --environment FindSodaVision
    python scripts/memory_manip_bench/teleop/dualsense_tele.py --environment InsertPegVision --directory ./data

Supported environments
----------------------
    FindSodaVision, OpenDoorsVision, InsertPegVision, LegoStackingVision,
    UncoverBlockVisionHard, FruitSwapEasy, ButtonLightbulbVision

Controls  (see DualSenseEdge class for full mapping)
--------
    Left stick      XY translation
    R2 / L2         Z up / down
    Right stick     Yaw / Pitch
    L1 / R1         Roll
    Cross (X)       Toggle gripper
    Options         End episode
"""

import importlib
import json
import os
import shutil
import time
import argparse
from copy import deepcopy

import numpy as np

from robosuite.controllers import load_composite_controller_config
from robosuite.controllers.composite.composite_controller import WholeBody
from memory_manip_bench.teleop.dualsense_edge import DualSenseEdge
from memory_manip_bench.teleop.dataset_utils import gather_demonstrations_as_hdf5
from memory_manip_bench.teleop.teleop_session import save_ep_meta
from robosuite.wrappers import DataCollectionWrapper, VisualizationWrapper

SUPPORTED_ENVS = [
    "FindSodaVision",
    "OpenDoorsVision",
    "InsertPegVision",
    "LegoStackingVision",
    "UncoverBlockHoleBoard",
]


_ENV_MODULE = {
    "FindSodaVision":        ("memory_manip_bench.envs.find_soda_vision",        "FindSodaVision"),
    "OpenDoorsVision":       ("memory_manip_bench.envs.open_doors_vision",       "OpenDoorsVision"),
    "InsertPegVision":       ("memory_manip_bench.envs.insert_peg_vision",       "InsertPegVision"),
    "LegoStackingVision":    ("memory_manip_bench.envs.lego_stacking_vision",    "LegoStackingVision"),
    "UncoverBlockHoleBoard": ("memory_manip_bench.envs.uncover_block_hole_board","UncoverBlockHoleBoard"),
}


def _make_env(env_name, controller_config, render_camera="frontview", seed=None):
    mod_path, cls_name = _ENV_MODULE[env_name]
    EnvClass = getattr(importlib.import_module(mod_path), cls_name)
    return EnvClass(
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=True,
        renderer="mjviewer",
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
        ignore_done=True,
        render_camera=render_camera,
        seed=seed,
    )


def _unwrap(env):
    """Traverse wrappers to reach the base task environment."""
    inner = env
    while hasattr(inner, "env"):
        inner = inner.env
    return inner


def _discard_episode(env, tmp_dir):
    for attr in ("states", "action_infos"):
        if hasattr(env, attr):
            setattr(env, attr, [])
    if hasattr(env, "ep_directory") and os.path.exists(env.ep_directory):
        shutil.rmtree(env.ep_directory)
        os.makedirs(env.ep_directory, exist_ok=True)
    print("[-] Demo discarded.")


def run_episode(env, device):
    """
    Run one episode with DualSense Edge control.

    Returns True on task success, False on failure or user abort.
    """
    env.reset()
    env.render()
    device.start_control()

    all_prev_gripper = [
        {f"{arm}_gripper": np.zeros(robot.gripper[arm].dof)
         for arm in robot.arms if robot.gripper[arm].dof > 0}
        for robot in env.robots
    ]
    success_hold = 10

    while True:
        t0 = time.time()

        active_robot = env.robots[device.active_robot]
        input_ac_dict = device.input2action()

        if input_ac_dict is None:           # Options button triggered reset
            print("\n[!] Episode ended by user (Options).")
            return False

        action_dict = deepcopy(input_ac_dict)
        for arm in active_robot.arms:
            if isinstance(active_robot.composite_controller, WholeBody):
                ctrl_type = active_robot.composite_controller.joint_action_policy.input_type
            else:
                ctrl_type = active_robot.part_controllers[arm].input_type

            if ctrl_type == "delta":
                action_dict[arm] = input_ac_dict[f"{arm}_delta"]
            elif ctrl_type == "absolute":
                action_dict[arm] = input_ac_dict[f"{arm}_abs"]

        env_action = [
            robot.create_action_vector(all_prev_gripper[i])
            for i, robot in enumerate(env.robots)
        ]
        env_action[device.active_robot] = active_robot.create_action_vector(action_dict)
        env_action = np.concatenate(env_action)

        for k in all_prev_gripper[device.active_robot]:
            all_prev_gripper[device.active_robot][k] = action_dict[k]

        inner = _unwrap(env)

        # If the env already terminated (success or failure), don't step further
        if getattr(inner, "done", False):
            if inner._check_success():
                print("\n[*] SUCCESS!")
                return True
            return False

        env.step(env_action)
        env.render()

        # task-specific failure (optional; env may not expose these attrs)
        if getattr(inner, "failed", False):
            reason = getattr(inner, "failure_reason", "unknown")
            print(f"\n[X] Episode FAILED: {reason}")
            return False

        if inner._check_success():
            success_hold -= 1
            if success_hold <= 0:
                print("\n[*] SUCCESS!")
                return True
        else:
            success_hold = 10

        diff = 1 / 20 - (time.time() - t0)
        if diff > 0:
            time.sleep(diff)


def main():
    parser = argparse.ArgumentParser(description="DualSense Edge teleop for POMDP tasks")
    parser.add_argument("--environment",     type=str, required=True, choices=SUPPORTED_ENVS,
                        help="Task environment name")
    parser.add_argument("--directory",       type=str, default="./datasets",
                        help="Root directory for saved datasets")
    parser.add_argument("--pos-sensitivity", type=float, default=1.0)
    parser.add_argument("--rot-sensitivity", type=float, default=1.0)
    parser.add_argument("--joystick-index",  type=int, default=0,
                        help="pygame joystick index (0 = first controller)")
    parser.add_argument("--reverse-xy", action="store_true",
                        help="Reverse X and Y translation axes")
    parser.add_argument("--camera", type=str, default="frontview",
                        help="Camera to render (e.g. frontview, drawerview, sideview, birdview)")
    parser.add_argument("--rotation-mode", type=str, default="full",
                        choices=["full", "none", "yaw_only"],
                        help="Rotation DOF: full (default), none (freeze all), yaw_only (table-normal axis only)")
    parser.add_argument("--seed", type=int, default=None,
                        help="RNG seed for deterministic episode randomization")
    args = parser.parse_args()

    out_dir = os.path.join(args.directory, args.environment.lower())
    os.makedirs(out_dir, exist_ok=True)

    controller_config = load_composite_controller_config(controller="BASIC", robot="Panda")
    config = {
        "env_name":          args.environment,
        "robots":            ["Panda"],
        "controller_configs": controller_config,
    }
    env_info_json = json.dumps(config)

    env = _make_env(args.environment, controller_config, render_camera=args.camera, seed=args.seed)
    env = VisualizationWrapper(env)
    tmp_dir = f"/tmp/ds_teleop_{args.environment}_{str(time.time()).replace('.', '_')}"
    env = DataCollectionWrapper(env, tmp_dir)

    device = DualSenseEdge(
        env=env,
        pos_sensitivity=args.pos_sensitivity,
        rot_sensitivity=args.rot_sensitivity,
        joystick_index=args.joystick_index,
        reverse_xy=args.reverse_xy,
        no_rotation=args.rotation_mode == "none",
        yaw_only=args.rotation_mode == "yaw_only",
    )

    num_saved = 0
    print(f"\n{'='*60}")
    print(f"  {args.environment}  —  DualSense Edge Teleoperation")
    print(f"  Dataset → {out_dir}/demo.hdf5")
    print(f"{'='*60}")

    try:
        while True:
            print(f"\n[{num_saved} saved]  Press ENTER to start episode, 'q' to quit: ", end="", flush=True)
            cmd = input()
            if cmd.strip().lower() == "q":
                break

            success = run_episode(env, device)

            if success:
                ans = input("Save this demo? (y/n): ").strip().lower()
                if ans == "y":
                    save_ep_meta(env)   # per-episode randomisation the state does not carry
                    num_saved += 1
                    print(f"[+] Demo kept ({num_saved} total).")
                else:
                    _discard_episode(env, tmp_dir)
            else:
                _discard_episode(env, tmp_dir)

    except KeyboardInterrupt:
        print("\n[!] Interrupted by user.")
    finally:
        env.close()
        if num_saved > 0:
            print(f"\nCompiling {num_saved} demo(s) → {out_dir}/demo.hdf5 ...")
            gather_demonstrations_as_hdf5(tmp_dir, out_dir, env_info_json)
            print("[*] Dataset saved.")
        else:
            print("No demos to save.")


if __name__ == "__main__":
    main()
