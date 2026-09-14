import os
import time
import json
import rclpy
import shutil
import numpy as np
import glob
from copy import deepcopy

# robosuite Imports
import robosuite as suite
from robosuite.controllers import load_composite_controller_config
from robosuite.wrappers import DataCollectionWrapper, VisualizationWrapper
from robosuite.controllers.composite.composite_controller import WholeBody

# Custom Imports
from memory_manip_bench.teleop.dataset_utils_obs import gather_demonstrations_as_hdf5
from memory_manip_bench.teleop.teleop_node_utils import TeleopNode
from memory_manip_bench.teleop.teleop_session import (
    init_teleop_session, episode_seed, seed_episode, mark_saved,
    discard_episode, compile_session,
)
from memory_manip_bench.teleop.phantom import PhantomOmni

# ============================================
# Import the task environment
# ============================================
from memory_manip_bench.envs.button_lightbulb_vision import ButtonLightbulbVision


ENV_NAME = "ButtonLightbulbVision"

# Main Data Collection Pipeline
if __name__ == "__main__":
    rclpy.init()
    node = TeleopNode()
    print("ROS 2 Started. Waiting for /arm/measured_cp...")

    # Wait for the first message from the Phantom Omni to ensure connection
    while node.master_position is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    print("[!] Phantom Omni connected.")

    controller_config = load_composite_controller_config(controller="BASIC", robot="Panda")

    # Environment Configuration for the HDF5 metadata
    config = {
        "env_name": ENV_NAME,
        "robots": ["Panda"],
        "controller_configs": controller_config,
    }
    env_info_json = json.dumps(config)

    session = init_teleop_session(ENV_NAME)

    # ============================================
    # Set task environment configuration
    # ============================================
    env = ButtonLightbulbVision(
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=True,
        renderer='mjviewer',
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
        ignore_done=True,
    )

    # Wrap environment for data collection and visualization
    data_wrapper = DataCollectionWrapper(env, session["raw_dir"])
    env = VisualizationWrapper(data_wrapper)

    # Initialize the Phantom Omni device
    device = PhantomOmni(env=env, ros_node=node, pos_sensitivity=1.0, rot_sensitivity=1.0)
    
    print("\n" + "="*50)
    print("  DATA COLLECTION PIPELINE")
    print("  Use your Phantom Omni to move. Press SPACE to toggle gripper. Press ESC to stop.")
    print("="*50)

    try:
        while True:
            print(f"Saved: {session['num_saved']} total demonstrations.")
            user_input = input("Press [ENTER] to start recording (or type 'q' to quit): ")

            if user_input.lower() == 'q':
                break

            ep_seed = episode_seed(session)
            seed_episode(env, ep_seed)
            print(f"\n[Episode {session['num_saved'] + 1}] (seed={ep_seed}) Ready. Press the Omni button to start moving...")

            print(">>> Recording Started! <<<")
            step_count = 0

            obs = env.reset()
            device.start_control()

            # Snapshot hidden per-episode state so dataset replay can
            # reproduce the lit-bulb trajectory faithfully (see env's
            # _reset_internal — these are picked up via ep_meta).
            ep_mapping = np.array(data_wrapper.env.mapping, dtype=np.int32)
            ep_target = np.array(data_wrapper.env.target_bulb_idx, dtype=np.int32)

            custom_obs = {
                "bulb_states": [obs["bulb_states"]],
                "target_bulb_idx": [obs["target_bulb_idx"]],
                "ep_mapping": ep_mapping,
                "ep_target_bulb_idx": ep_target,
            }

            success_hold_count = 10
            failure_flag = False
            all_prev_gripper_actions = [{ f"{arm}_gripper": np.zeros(robot.gripper[arm].dof) for arm in robot.arms if robot.gripper[arm].dof > 0 } for robot in env.robots]
            
            while True:
                start_time = time.time()
                rclpy.spin_once(node, timeout_sec=0.001)

                active_robot = env.robots[device.active_robot]
                
                input_ac_dict = device.input2action()
                
                # ESC manually aborts the loop
                if input_ac_dict is None:
                    print("\n[!] ESC pressed. Halting current demonstration.")
                    break 
                    
                action_dict = deepcopy(input_ac_dict)

                for arm in active_robot.arms:
                    action_dict[f"{arm}_gripper"] = np.ones(active_robot.gripper[arm].dof)

                for arm in active_robot.arms:
                    if isinstance(active_robot.composite_controller, WholeBody): 
                        controller_input_type = active_robot.composite_controller.joint_action_policy.input_type
                    else:
                        controller_input_type = active_robot.part_controllers[arm].input_type

                    if controller_input_type == "delta":
                        action_dict[arm] = input_ac_dict[f"{arm}_delta"]
                    elif controller_input_type == "absolute":
                        action_dict[arm] = input_ac_dict[f"{arm}_abs"]

                # Construct the full environment action vector across all robots
                env_action = [robot.create_action_vector(all_prev_gripper_actions[i]) for i, robot in enumerate(env.robots)]
                env_action[device.active_robot] = active_robot.create_action_vector(action_dict)
                env_action = np.concatenate(env_action)
                
                # Update the stored previous actions
                for gripper_ac in all_prev_gripper_actions[device.active_robot]:
                    all_prev_gripper_actions[device.active_robot][gripper_ac] = action_dict[gripper_ac]

                obs, reward, done, info = env.step(env_action)
                env.render()

                # custom_obs["button_positions"].append(obs["button_positions"])
                # custom_obs["bulb_positions"].append(obs["bulb_positions"])
                # custom_obs["bulb_states"].append(obs["bulb_states"])
                # custom_obs["target_bulb_idx"].append(obs["target_bulb_idx"])
                
                # # --- NEW: Append the ground-truth object array ---
                # --- NEW: Append the ground-truth hidden states ---
                custom_obs["bulb_states"].append(obs["bulb_states"])
                custom_obs["target_bulb_idx"].append(obs["target_bulb_idx"])

                # Success state machine
                # 1. Instantly check for explicit failure
                if env._check_failure():
                    print("\n[X] FAILURE CONDITION MET!")
                    print("    Reason: Memory failure (pressed target button twice, or repeated a wrong button).")
                    failure_flag = True
                    break

                # 2. Check for success
                if env._check_success():
                    print(f"[✓] Success condition met! Hold for {success_hold_count} more steps...")
                    success_hold_count -= 1
                else:
                    success_hold_count = 10 
                    
                # 3. Auto-break when task is completed perfectly
                if success_hold_count <= 0:
                    print(f"\n[✓] Goal Reached!")
                    failure_flag = False
                    break 

                diff = (1 / 20) - (time.time() - start_time)
                if diff > 0:
                    time.sleep(diff)

            # --- NEW: Sync array lengths ---
            min_len = min(len(data_wrapper.states), len(data_wrapper.action_infos))
            data_wrapper.states = data_wrapper.states[:min_len]
            data_wrapper.action_infos = data_wrapper.action_infos[:min_len]
            
            # for key in custom_obs:
            #     custom_obs[key] = custom_obs[key][:min_len]
            # -------------------------------

            # Automatically skip saving if the episode failed
            if failure_flag:
                save_input = 'n'
            else:
                save_input = input("\nDo you want to SAVE this demonstration? (y/n): ")
            
            if save_input.lower() == 'y':
                # --- NEW: Save the custom tracking dict as an .npz archive ---
                save_path = os.path.join(data_wrapper.ep_directory, "custom_obs.npz")
                np.savez(save_path, **custom_obs)
                mark_saved(session)
                print(f"[+] Saved episode {session['num_saved']} (seed={ep_seed}).")

            else:
                print(f"[-] Discarding episode (seed={ep_seed}); will retry same configuration.")
                discard_episode(data_wrapper)

    except KeyboardInterrupt:
        print("\n[!] Pipeline interrupted by user.")
    finally:
        rclpy.shutdown()
        env.close()

        ep_folders = glob.glob(os.path.join(session["raw_dir"], "ep_*"))
        for ep_dir in ep_folders:
            condition_file = os.path.join(ep_dir, "model.xml")
            if not os.path.exists(condition_file):
                shutil.rmtree(ep_dir) # Vaporize the ghost folder

        print(f"\nCompiling {session['num_saved']} saved demonstrations into `.hdf5` dataset...")
        compile_session(session, env_info_json, gather_demonstrations_as_hdf5)
