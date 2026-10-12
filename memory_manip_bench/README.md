# Memory-Manip-Bench

Seven memory-dependent tabletop manipulation tasks for a Franka Panda, built on
[robosuite](https://github.com/ARISE-Initiative/robosuite) 1.5.1 (MuJoCo 3).
Every task hides one piece of information that the policy can only discover by
interacting and must then remember; forgetting it makes the episode fail.

The package depends on **stock robosuite from PyPI** (`robosuite==1.5.1`); all
task code, assets and teleoperation tools live here. Importing
`memory_manip_bench` registers the environments with `robosuite.make`.

## Tasks

<table align="center">
<tr>
<td align="center"><img src="../media/memory_manip_bench/uncover_blocks.gif" width="210"><br><b>Uncover-Blocks</b></td>
<td align="center"><img src="../media/memory_manip_bench/swap_block.gif" width="210"><br><b>Swap-Block</b></td>
<td align="center"><img src="../media/memory_manip_bench/probe_insert.gif" width="210"><br><b>Probe-Insert</b></td>
<td align="center"><img src="../media/memory_manip_bench/button_lightbulb.gif" width="210"><br><b>Button-Lightbulb</b></td>
</tr>
<tr>
<td align="center"><img src="../media/memory_manip_bench/stack_lego.gif" width="210"><br><b>Stack-Lego</b></td>
<td align="center"><img src="../media/memory_manip_bench/find_soda.gif" width="210"><br><b>Find-Soda</b></td>
<td align="center"><img src="../media/memory_manip_bench/open_door.gif" width="210"><br><b>Open-Door</b></td>
</tr>
</table>

The gifs are demonstrations from the released dataset, re-rendered at 512×512 with
`scripts/memory_manip_bench/tools/render_demo_gif.py` (see below).

| task (config name) | website name | `env_name` (robosuite registry) | task camera | what must be remembered | released data |
|---|---|---|---|---|---|
| `uncover_blocks` | Uncover-Blocks | `UncoverBlockVisionHard` (four covers) | `agentview` | which covers were already lifted | `image_uncoverblock.hdf5` |
| `swap_block` | Swap-Block | `FruitSwapEasy` (`FruitSwapVision` = randomised buffer patch) | `peg_focus_view` | where each cube started | `image_blockswap.hdf5` |
| `probe_insert` | Probe-Insert | `InsertPegVision` | `peg_focus_view` | which holes were already tried | `image_insertpeg.hdf5` |
| `button_lightbulb` | Button-Lightbulb | `ButtonLightbulbVision` | `agentview` | which button toggles which bulb | `image_buttonlightbulb.hdf5` |
| `stack_lego` | Stack-Lego | `LegoStackingVision` | `peg_focus_view` | which colour is the solid-bottom brick | `image_legostacking.hdf5` |
| `find_soda` | Find-Soda | `FindSodaVision` | `drawerview` | which drawers were already checked | `image_findsoda.hdf5` |
| `open_door` | Open-Door | `OpenDoorsVision` | `doorview` | which doors were already tried | `image_opendoors.hdf5` |

Environment sources: [`envs/`](envs/). Each env exposes `_check_success()` /
`_check_failure()` (CAMP's rollout wrapper turns them into a sparse 0/1 reward
and terminates on failure) and `task_info()` for diagnostics. All envs share
fixed `agentview / frontview / sideview / birdview` cameras
([`envs/_shared_cameras.py`](envs/_shared_cameras.py)) plus the task camera
listed above, and use [`arena.py`](arena.py), a `TableArena` with the two-light
setup the datasets were rendered with. Objects and fixtures are in
[`assets/objects/`](assets/objects/).

```python
import memory_manip_bench
env = memory_manip_bench.make_env("UncoverBlockVisionHard", robots="Panda",
        controller_configs=robosuite.load_composite_controller_config(controller="BASIC", robot="Panda"),
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"], camera_heights=96, camera_widths=96)
```

## Data

The datasets used in the paper are released as
[`harrywang01/Memory-Manip-Bench`](https://huggingface.co/datasets/harrywang01/Memory-Manip-Bench),
one robomimic-style hdf5 per task (`obs/<camera>_image`,
`obs/robot0_eye_in_hand_image`, `obs/robot0_eef_pos`, `obs/robot0_eef_quat`,
`obs/robot0_gripper_qpos`, delta `actions`, absolute `actions_abs`, and the
`env_args` needed to rebuild the env):

```bash
huggingface-cli download harrywang01/Memory-Manip-Bench --repo-type dataset \
    --include image_uncoverblock.hdf5 --local-dir data/
```

## Collecting your own demonstrations

Teleoperation scripts live in [`../scripts/memory_manip_bench/teleop/`](../scripts/memory_manip_bench/teleop/):

| Device | Script | Extra deps |
|---|---|---|
| Sony DualSense Edge (any task) | `dualsense_tele.py --environment <env_name>` | `hidapi` |
| Keyboard (no extra hardware) | `open_doors_vision_keyboard_tele.py` (template for other tasks) | `pynput` |
| 3D Systems Phantom Omni via ROS 2 | `<env>_tele.py` | `rclpy` |

Each session writes `custom_dataset/<env_name>/raw/<episode>/state_*.npz`
(+ the MuJoCo `model.xml` of the episode and, for envs with per-episode
randomisation that is not simulator state, `ep_meta.json`) and compiles them into
`custom_dataset/<env_name>/demo.hdf5` on exit
(`scripts/memory_manip_bench/tools/bundle_demos.py` re-runs that step after a
crash). The compiled file is a standard robosuite/robomimic **state** dataset.

Converting it to the **image + absolute-action** hdf5 CAMP trains on:

1. Render observations from states with robomimic's `dataset_states_to_obs.py`
   (a robomimic checkout that supports robosuite 1.5; `import memory_manip_bench`
   must run first so the env is registered — `run_robomimic_no_lang.py` does that
   and stubs robomimic's language module):
   ```bash
   python scripts/memory_manip_bench/tools/run_robomimic_no_lang.py \
       <robomimic>/robomimic/scripts/dataset_states_to_obs.py \
       --dataset custom_dataset/UncoverBlockVisionHard/demo.hdf5 \
       --output_name image_uncoverblock.hdf5 \
       --camera_names agentview robot0_eye_in_hand --camera_height 256 --camera_width 256 \
       --done_mode 2
   ```
2. Add absolute end-effector actions with upstream Diffusion Policy's converter:
   ```bash
   python third_party/diffusion_policy/diffusion_policy/scripts/robomimic_dataset_conversion.py \
       -i image_uncoverblock.hdf5 -o data/image_uncoverblock.hdf5
   ```
   which writes `actions_abs = [goal_pos(3), goal_axis_angle(3), gripper(1)]`
   next to the delta `actions`. `tools/verify_actions_abs.py` checks the result;
   `tools/hdf5_viewer.py` / `tools/hdf5_verifier.py` inspect any of these files.

## Rendering demos as gifs

`scripts/memory_manip_bench/tools/render_demo_gif.py` replays a demo from its
stored MuJoCo states inside the env rebuilt from the demo's own model XML and
writes a gif at any resolution / camera:

```bash
python scripts/memory_manip_bench/tools/render_demo_gif.py --dataset data/image_findsoda.hdf5 \
    --demo demo_1 --camera drawerview --size 512 --out find_soda.gif
# zoomed agentview (render at 1024, crop, downscale to 512)
python scripts/memory_manip_bench/tools/render_demo_gif.py --dataset data/image_buttonlightbulb.hdf5 \
    --camera agentview --size 1024 --crop 0.12 0 0.88 0.76 --out_size 512 --out button_lightbulb.gif
```

Find-Soda's placement target is a model parameter (`sim.model.body_pos`), not
simulator state: it is stored in each demo's `model_file` and `ep_meta`
(`target_xy`, `soda_drawer_idx`), and `FindSodaVision` keeps it on a reload from
XML instead of re-sampling it, so a replay shows the patch the can was placed on.

All states go through one env instance in order. Button-Lightbulb's bulbs are
driven by a rising-edge detector on the button joints, so a replay that resets
the env for every frame makes the lights flash; streaming the states avoids it.
The stored XMLs come from MuJoCo ≥ 3.3 and are converted for the pinned 3.2.3
parser (asset paths are re-pointed at the local install).

## Rendering

Headless rendering uses EGL: `export MUJOCO_GL=egl` (set in the Docker image).
`MUJOCO_GL=osmesa` renders on the CPU; `MUJOCO_GL=glfw` opens a window.

## Notes

* `make_env` also activates the `robot0_joint_pos` observable so observation
  dictionaries match the released datasets, which were recorded with it on.
* The env classes keep their historical registry names (`FruitSwapEasy`,
  `InsertPegVision`, ...) because the released datasets store them in
  `env_args` and the released checkpoints in their configs.
