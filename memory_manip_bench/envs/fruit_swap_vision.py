"""
Fruit-Swap (vision) — three-patch buffer swap.

Three colored visual cylinders ("patches") sit at fixed positions arranged
on a circle (red / blue / green, 120 degrees apart). Two graspable cubes
(magenta + cyan) spawn on TWO of the three patches, chosen uniformly per
reset; the third patch is empty and serves as the only buffer through
which a swap can be staged.

Goal:
    Swap the two cubes so that magenta ends up on cyan's starting patch
    and cyan ends up on magenta's starting patch (the originally-empty
    patch must end up empty again).

Free-choice 3-step protocol:
    Phase 0 (initial)      — magenta on m_start, cyan on c_start, buffer empty.
    Phase 1                — EITHER cube has been parked on the buffer
                              patch. Whichever cube that is becomes the
                              "first mover" for the rest of the episode.
    Phase 2                — the OTHER cube ("second mover") has been
                              moved to the first mover's original start
                              patch.
    Phase 3 (success)      — first mover has been moved from the buffer
                              to the second mover's original start.

Each phase advance also requires the gripper to be open (so the operator
or policy lets go of the cube before the env credits the phase) and the
condition to hold for `_phase_hold_required` consecutive control steps.

Failure (HARD — sets `self.failed=True` and `done=True`):
    - After phase 1+: SECOND mover ever overlaps the buffer patch
      (only the first mover may park in the buffer; the second mover
      must move start->target directly).
    - After phase 2:  SECOND mover ever leaves its target
      (catches the second mover bouncing off and going elsewhere).
"""

import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from memory_manip_bench.arena import MemoryManipTableArena
from robosuite.models.objects import BoxObject, CylinderObject
from robosuite.models.tasks import ManipulationTask
from memory_manip_bench.envs._shared_cameras import add_shared_cameras


class FruitSwapVision(ManipulationEnv):
    # Patch-triangle geometry on the table top. Subclasses can override
    # to shift the cluster (e.g. closer to the robot) or change spread.
    _patch_center_x = 0.0
    _patch_center_y = 0.0
    _patch_radius = 0.12

    def __init__(
        self,
        robots,
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        initialization_noise="default",
        table_full_size=(1.0, 1.0, 0.05),
        table_friction=(1.0, 5e-3, 1e-4),
        use_camera_obs=True,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        placement_initializer=None,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        lite_physics=True,
        horizon=1000,
        ignore_done=False,
        hard_reset=True,
        camera_names=("agentview", "robot0_eye_in_hand"),
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mjviewer",
        renderer_config=None,
        # Fruit-swap-specific knobs:
        dist_threshold=0.05,
        leave_threshold=0.08,
        phase_hold_required=5,
        spawn_noise=0.01,
    ):
        # Per-episode swap-role state. Filled in by `_reset_internal()`.
        # Patch indices are 0/1/2 indexing into (red, blue, green).
        self.empty_idx = None
        self.magenta_start_idx = None
        self.cyan_start_idx = None
        self.magenta_target_idx = None  # = cyan_start_idx
        self.cyan_target_idx = None     # = magenta_start_idx

        # Phase-machine state.
        self.task_phase = 0
        self.first_mover = None     # "magenta" | "cyan" | None
        self._phase_hold = 0
        self._phase_hold_required = int(phase_hold_required)
        self.failed = False
        self.failure_reason = None  # str or None

        # Geometry / threshold tuning.
        self._dist_threshold = float(dist_threshold)
        self._leave_threshold = float(leave_threshold)
        self._spawn_noise = float(spawn_noise)

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            base_types="default",
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            lite_physics=lite_physics,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=camera_segmentations,
            renderer=renderer,
            renderer_config=renderer_config,
        )

    def _load_model(self):
        super()._load_model()

        table_full_size = (1.0, 1.0, 0.05)
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)
        self.arena = MemoryManipTableArena(
            table_full_size=table_full_size,
            table_friction=(1., 5e-3, 1e-4),
            table_offset=(0, 0, 0.8),
        )

        # Standard cross-task cameras (agentview / frontview /
        # sideview / birdview) — identical poses across every pomdp
        # task.
        add_shared_cameras(self.arena)

        self.box_magenta = BoxObject(name="cube_magenta", size=[0.02, 0.02, 0.02], rgba=[1, 0, 1, 1])
        self.box_cyan = BoxObject(name="cube_cyan", size=[0.02, 0.02, 0.02], rgba=[0, 1, 1, 1])

        # Visual-only "patches".
        self.cylinder_red = CylinderObject(name="cylinder_red", size=[0.06, 0.001], rgba=[1, 0, 0, 1], joints=None, obj_type="visual")
        self.cylinder_blue = CylinderObject(name="cylinder_blue", size=[0.06, 0.001], rgba=[0, 0, 1, 1], joints=None, obj_type="visual")
        self.cylinder_green = CylinderObject(name="cylinder_green", size=[0.06, 0.001], rgba=[0, 1, 0, 1], joints=None, obj_type="visual")

        for cyl in (self.cylinder_red, self.cylinder_blue, self.cylinder_green):
            self.arena.worldbody.append(cyl.get_obj())

        self.model = ManipulationTask(
            mujoco_arena=self.arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.box_magenta, self.box_cyan]
        )

    def _setup_references(self):
        super()._setup_references()
        self.box_magenta_body_id = self.sim.model.body_name2id(self.box_magenta.root_body)
        self.box_cyan_body_id = self.sim.model.body_name2id(self.box_cyan.root_body)
        self.cylinder_red_body_id = self.sim.model.body_name2id(self.cylinder_red.root_body)
        self.cylinder_blue_body_id = self.sim.model.body_name2id(self.cylinder_blue.root_body)
        self.cylinder_green_body_id = self.sim.model.body_name2id(self.cylinder_green.root_body)

    def reward(self, action=None):
        return 1.0 if self._check_success() else 0.0

    # ------------------------------------------------------------------
    # Per-episode randomisation
    # ------------------------------------------------------------------
    def _sample_swap_assignment(self):
        """Return (empty_idx, magenta_start_idx, cyan_start_idx).

        Uses numpy global RNG so callers can seed via `np.random.seed()`
        (matches the rest of robosuite). 3 buffer choices x 2 magenta/cyan
        orderings = 6 distinct initial configurations per task.
        """
        empty_idx = int(np.random.randint(0, 3))
        non_empty = [i for i in range(3) if i != empty_idx]
        if np.random.rand() < 0.5:
            magenta_start_idx, cyan_start_idx = non_empty[0], non_empty[1]
        else:
            magenta_start_idx, cyan_start_idx = non_empty[1], non_empty[0]
        return empty_idx, magenta_start_idx, cyan_start_idx

    def _patch_pos(self, idx):
        return [self.pos_red, self.pos_blue, self.pos_green][idx]

    def _patch_body_id(self, idx):
        return [
            self.cylinder_red_body_id,
            self.cylinder_blue_body_id,
            self.cylinder_green_body_id,
        ][idx]

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def _reset_internal(self):
        super()._reset_internal()

        # 1. Patch coordinates (fixed triangle layout). Center/radius are
        #    class attributes so subclasses can shift the cluster.
        center_x, center_y = self._patch_center_x, self._patch_center_y
        table_z = self.arena.table_top_abs[2]
        cyl_z = table_z + 0.001
        radius = self._patch_radius
        angles = [0, 2 * np.pi / 3, 4 * np.pi / 3]
        cylinders = [self.cylinder_red, self.cylinder_blue, self.cylinder_green]
        positions = []
        for angle, cyl in zip(angles, cylinders):
            cyl_pos = np.array([center_x + radius * np.cos(angle),
                                center_y + radius * np.sin(angle),
                                cyl_z])
            positions.append(cyl_pos)
            body_id = self.sim.model.body_name2id(cyl.root_body)
            self.sim.model.body_pos[body_id] = cyl_pos
        self.pos_red = positions[0].copy()
        self.pos_blue = positions[1].copy()
        self.pos_green = positions[2].copy()

        # 2. Per-episode random swap assignment (skipped if a deterministic
        #    reset is in progress — e.g. replaying a recorded demo).
        if not self.deterministic_reset:
            empty_idx, magenta_start_idx, cyan_start_idx = (
                self._sample_swap_assignment())
            self.empty_idx = empty_idx
            self.magenta_start_idx = magenta_start_idx
            self.cyan_start_idx = cyan_start_idx
            # Each cube's swap target = the other cube's starting patch.
            self.magenta_target_idx = cyan_start_idx
            self.cyan_target_idx = magenta_start_idx

        # 3. Place cubes on their starting patches with a small XY noise.
        box_half_height = 0.02
        magenta_start = self._patch_pos(self.magenta_start_idx).copy()
        cyan_start = self._patch_pos(self.cyan_start_idx).copy()
        magenta_start[:2] += np.random.uniform(
            -self._spawn_noise, self._spawn_noise, 2)
        cyan_start[:2] += np.random.uniform(
            -self._spawn_noise, self._spawn_noise, 2)
        magenta_start[2] = table_z + box_half_height
        cyan_start[2] = table_z + box_half_height

        default_quat = np.array([1, 0, 0, 0])
        self.sim.data.set_joint_qpos(
            self.box_magenta.joints[0],
            np.concatenate([magenta_start, default_quat]))
        self.sim.data.set_joint_qpos(
            self.box_cyan.joints[0],
            np.concatenate([cyan_start, default_quat]))

        # 4. Reset the phase machine.
        self.task_phase = 0
        self.first_mover = None
        self._phase_hold = 0
        self._second_mover_left = False
        self.failed = False
        self.failure_reason = None

        self.sim.forward()

    # ------------------------------------------------------------------
    # Phase-condition helpers (read-only — no state mutation).
    # ------------------------------------------------------------------
    def _gripper_is_open(self):
        gripper_qpos = self.sim.data.qpos[7]
        arm = self.robots[0].arms[0]
        open_qpos = self.robots[0].gripper[arm].init_qpos[0]
        return np.abs(gripper_qpos) - np.abs(open_qpos) > 0.01

    def _cube_xy(self, body_id):
        return self.sim.data.body_xpos[body_id][:2]

    def _on_patch(self, cube_body_id, patch_idx):
        """Cube within `dist_threshold` of patch centre (XY only)."""
        return np.linalg.norm(
            self._cube_xy(cube_body_id) - self._patch_pos(patch_idx)[:2]
        ) < self._dist_threshold

    def _off_patch(self, cube_body_id, patch_idx):
        """Cube further than `leave_threshold` from patch centre."""
        return np.linalg.norm(
            self._cube_xy(cube_body_id) - self._patch_pos(patch_idx)[:2]
        ) > self._leave_threshold

    # ------------------------------------------------------------------
    # Observables — keep parent's defaults (proprio + cameras) unchanged.
    # ------------------------------------------------------------------
    def _setup_observables(self):
        return super()._setup_observables()

    # ------------------------------------------------------------------
    # Phase machine.
    # ------------------------------------------------------------------
    def _fail(self, reason):
        """Mark the episode as failed (latched). `_check_done()` reads this."""
        if self.failed:
            return
        self.failed = True
        self.failure_reason = reason
        print(f"[FAIL] Protocol violation: {reason}")

    def _advance_phase_machine(self):
        """Advance phase based on cube positions + gripper-open + hold count.

        Phase 0 -> 1: EITHER cube on the buffer patch. That cube becomes
                      `first_mover`.
        Phase 1 -> 2: SECOND mover on FIRST mover's start patch.
        Phase 2 -> 3: FIRST mover on SECOND mover's start patch (success).

        Failure (latches `self.failed=True`):
            phase >= 1: SECOND mover overlaps the buffer patch.
            phase >= 2: SECOND mover leaves its target patch.
        """
        if self.failed or self.task_phase >= 3:
            return

        gripper_open = self._gripper_is_open()
        m_id = self.box_magenta_body_id
        c_id = self.box_cyan_body_id
        e = self.empty_idx
        m_s = self.magenta_start_idx
        c_s = self.cyan_start_idx

        # ----- Phase 0 -> 1: either cube on buffer ----------------------
        if self.task_phase == 0:
            magenta_on_buffer = self._on_patch(m_id, e)
            cyan_on_buffer = self._on_patch(c_id, e)
            cond = (magenta_on_buffer or cyan_on_buffer) and gripper_open
            if cond:
                self._phase_hold += 1
            else:
                self._phase_hold = 0
            if self._phase_hold >= self._phase_hold_required:
                # Tie-break by smaller distance if both on buffer.
                if magenta_on_buffer and cyan_on_buffer:
                    dm = np.linalg.norm(
                        self._cube_xy(m_id) - self._patch_pos(e)[:2])
                    dc = np.linalg.norm(
                        self._cube_xy(c_id) - self._patch_pos(e)[:2])
                    self.first_mover = "magenta" if dm <= dc else "cyan"
                elif magenta_on_buffer:
                    self.first_mover = "magenta"
                else:
                    self.first_mover = "cyan"
                self.task_phase = 1
                self._phase_hold = 0
                print(f"Phase 1 complete: {self.first_mover.upper()} parked on the empty buffer patch.")
                return

        # Indices for second-mover/first-mover swaps.
        if self.first_mover == "magenta":
            sm_id, sm_target_idx = c_id, m_s
            fm_id, fm_target_idx = m_id, c_s
            sm_label = "cyan"
        elif self.first_mover == "cyan":
            sm_id, sm_target_idx = m_id, c_s
            fm_id, fm_target_idx = c_id, m_s
            sm_label = "magenta"
        else:
            return  # shouldn't happen since we only get here with phase >= 1

        # ----- Failure: SECOND mover ever on the buffer (phase >= 1) ----
        if self.task_phase >= 1 and self._on_patch(sm_id, e):
            self._fail(f"second mover ({sm_label}) overlapped the buffer patch")
            return

        # ----- Phase 1 -> 2: second mover on first mover's start --------
        if self.task_phase == 1:
            cond = self._on_patch(sm_id, sm_target_idx) and gripper_open
            if cond:
                self._phase_hold += 1
            else:
                self._phase_hold = 0
            if self._phase_hold >= self._phase_hold_required:
                self.task_phase = 2
                self._phase_hold = 0
                print(f"Phase 2 complete: {sm_label.upper()} moved to {self.first_mover.upper()}'s starting patch.")
                return

        # ----- Phase 2 -> 3: first mover on second mover's start --------
        if self.task_phase == 2:
            # Hard failure: second mover leaves its target after phase 2.
            if self._off_patch(sm_id, sm_target_idx):
                self._second_mover_left = True
                self._fail(f"second mover ({sm_label}) left its target after phase 2")
                return
            cond = self._on_patch(fm_id, fm_target_idx) and gripper_open
            if cond:
                self._phase_hold += 1
            else:
                self._phase_hold = 0
            if self._phase_hold >= self._phase_hold_required:
                self.task_phase = 3
                self._phase_hold = 0
                print(f"Phase 3 complete: {self.first_mover.upper()} moved to {sm_label.upper()}'s starting patch. SWAP COMPLETE.")

    def _post_action(self, action):
        reward, done, info = super()._post_action(action)
        self._advance_phase_machine()
        # Hard-terminate on protocol violation OR success.
        if self.failed or self._check_success():
            done = True
            self.done = True
        info = dict(info) if info is not None else {}
        info.update(self.swap_info())
        return reward, done, info

    def _check_success(self):
        """Read-only success check — phase 3 reached and gripper open."""
        return self.task_phase == 3 and self._gripper_is_open()

    # ------------------------------------------------------------------
    # Info — exposed via env.swap_info for downstream consumers.
    # ------------------------------------------------------------------
    def swap_info(self):
        """Snapshot of the per-episode swap configuration + phase state."""
        return {
            "empty_idx": int(self.empty_idx) if self.empty_idx is not None else -1,
            "magenta_start_idx": int(self.magenta_start_idx) if self.magenta_start_idx is not None else -1,
            "cyan_start_idx": int(self.cyan_start_idx) if self.cyan_start_idx is not None else -1,
            "magenta_target_idx": int(self.magenta_target_idx) if self.magenta_target_idx is not None else -1,
            "cyan_target_idx": int(self.cyan_target_idx) if self.cyan_target_idx is not None else -1,
            "task_phase": int(self.task_phase),
            "first_mover": self.first_mover if self.first_mover else "none",
            "second_mover_left": bool(self._second_mover_left),
            "failed": bool(self.failed),
            "failure_reason": self.failure_reason if self.failure_reason else "",
        }
