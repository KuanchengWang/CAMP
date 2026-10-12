"""
FindSodaVision — a 3-drawer "search and place" memory task.

Setup:
    A 3-level drawer cabinet sits on a riser pedestal at the back of the
    table (raised so the bottom drawer is still reachable for the Panda
    arm). Each drawer slides forward on a prismatic joint when pulled.
    A soda is hidden inside ONE of the three drawers (chosen uniformly
    per reset). A red placement target is painted on the table in front
    of the cabinet.

Goal:
    1. Open drawers one at a time. If the open drawer doesn't contain the
       soda, close it and try a different one.
    2. Once the drawer with the soda is open, pick the soda out and
       place it on the red target patch.

Failure (latched, terminates the episode):
    - Re-opening a drawer that was already explored and closed (the
       agent must remember which drawers it has already checked).
    - Episode horizon reached.

Phase machine (drives `_check_success` / `_check_failure`):
    Phase 0 (initial): all drawers closed, soda in random drawer.
    Phase 1: any drawer is open by > open_threshold.
            - If the open drawer == soda drawer => first_seen=True,
              go to phase 2.
            - Else => mark drawer as explored.
    Phase 2: soda drawer is open AND soda has been lifted (above the
             cabinet top) AND held by the gripper.
    Phase 3 (success): soda XYZ is within target_radius of the target
             patch AND gripper has released (open) AND soda is resting
             on / very near the table.

The env exposes `task_info()` for downstream consumers (datasets, runners).
"""

import os
import xml.etree.ElementTree as ET

import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from memory_manip_bench.arena import MemoryManipTableArena
from robosuite.models.objects import MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import (
    array_to_string, find_elements, new_body, new_geom, new_joint, new_site,
)
from memory_manip_bench.envs._shared_cameras import add_shared_cameras
from memory_manip_bench.assets import asset_path


# Paths to the bundled cabinet + soda-can XML assets.
_DRAWER_CABINET_XML = os.path.normpath(asset_path("objects",
    "drawer", "three_drawer_cabinet.xml"))
_SODA_CAN_XML = os.path.normpath(asset_path("objects",
    "drawer", "soda_can.xml"))


class _ThreeDrawerCabinet(MujocoXMLObject):
    """Loader for the bundled three-drawer cabinet XML asset.

    The asset's body root contains three child sliding drawers
    (`drawer_0_link` ... `drawer_2_link`) plus the static shell + a
    pedestal per cassette. We use `joints=None` because the cabinet is
    a static fixture; the inner drawer slide joints are still parsed
    because they're declared inside the asset XML.
    """

    def __init__(self, name="cabinet"):
        super().__init__(_DRAWER_CABINET_XML, name=name, joints=None,
                         obj_type="all", duplicate_collision_geoms=True)


class _SodaCanObject(MujocoXMLObject):
    """Loader for the soda-can asset (Coke mesh scaled to 9 cm tall)."""

    def __init__(self, name="soda"):
        super().__init__(
            _SODA_CAN_XML, name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all", duplicate_collision_geoms=True)


_DRAWER_NAMES = {0: "TOP", 1: "MIDDLE", 2: "BOTTOM"}


class FindSodaVision(ManipulationEnv):
    # ---- Drawer cassette geometry (must match three_drawer_cabinet.xml) ----
    # The asset is now THREE INDEPENDENT articulated cassettes laid out
    # side-by-side along the asset's local Y axis. Each cassette has a
    # static pedestal + static shell + sliding drawer tray. The drawer
    # slides along world -X (toward the robot) and is hidden under the
    # shell's top cover when closed; pulling the handle reveals the
    # cavity from above.
    _DRAWER_HALF_X = 0.100        # half-extent X of drawer outer body (20 cm)
    _DRAWER_HALF_Y = 0.120        # half-extent Y of drawer outer body (24 cm)
    _DRAWER_HALF_Z = 0.0525       # half-extent Z of drawer outer body (10.5 cm)
    _DRAWER_FLOOR_Z = -0.0500     # body-relative Z of cavity floor center
    _CASSETTE_Y_PITCH = 0.34      # asset-Y separation between adjacent cassettes
    _DRAWER_OPEN_RANGE = 0.18     # slide joint range max (m)
    _OPEN_THRESHOLD = 0.110       # >= this counts as "open" (m)
    _CLOSED_THRESHOLD = 0.020     # <= this counts as "closed" (m)
    _PEDESTAL_HALF_H = 0.040      # 8 cm pedestal raises the drawer cavity
    _SHELL_HALF_Z = 0.0575        # shell extends ~11.5 cm above pedestal
    _TARGET_RADIUS = 0.08         # XY tolerance for placing the can on target

    # Soda-can dimensions (robosuite Coke mesh scaled to 10.5 cm tall —
    # flush with the drawer cavity). Bottom site at body z=-0.063, top
    # at body z=+0.042.
    _CAN_BOTTOM_OFFSET = 0.063   # |body z of can bottom site|
    _CAN_HEIGHT = 0.105
    _CAN_RADIUS = 0.0325

    # Color palette
    _TARGET_RGBA = (0.95, 0.45, 0.10, 1.0)  # bright orange placement disc
    _BLOCK_RGBA = (0.95, 0.45, 0.10, 1.0)   # (legacy, unused after can swap)

    def __init__(
        self,
        robots,
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        base_types="default",
        initialization_noise="default",
        table_full_size=(1.0, 1.0, 0.05),
        table_friction=(1.0, 5e-3, 1e-4),
        use_camera_obs=True,
        use_object_obs=True,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        lite_physics=True,
        horizon=1500,
        ignore_done=False,
        hard_reset=True,
        camera_names=("agentview", "robot0_eye_in_hand"),
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mjviewer",
        renderer_config=None,
        # Task-specific knobs:
        target_radius=None,
        # Drawer cabinet stays FIXED in pose / yaw (parallel rows) —
        # only the target patch and soda-in-drawer pose are
        # randomised per episode. This matches the "don't vary the
        # drawers, vary the bowls" rule.
        cabinet_pose_noise=0.00,
        cabinet_yaw_noise=0.00,
        seed=None,
        reward_shaping=False,
    ):
        # Per-episode random state filled in by `_reset_internal`.
        self.soda_drawer_idx = None
        self.cabinet_pos = None
        self.cabinet_yaw = 0.0
        self.target_pos = None
        # Phase machine.
        self.task_phase = 0
        self.first_seen_target = False
        self.explored_mask = None  # which drawers have been opened then closed
        self._explored_after_close = None  # tracks "opened then re-closed"
        self._was_open = None      # last-step open/closed snapshot
        self.failed = False
        self.failure_reason = None

        if target_radius is not None:
            self._TARGET_RADIUS = float(target_radius)
        self._cabinet_pose_noise = float(cabinet_pose_noise)
        self._cabinet_yaw_noise = float(cabinet_yaw_noise)

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            base_types=base_types,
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
            seed=seed,
        )

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _load_model(self):
        super()._load_model()

        xpos = self.robots[0].robot_model.base_xpos_offset["table"](1.0)
        self.robots[0].robot_model.set_base_xpos(xpos)

        self.arena = MemoryManipTableArena(
            table_full_size=(1.0, 1.0, 0.05),
            table_friction=(1.0, 5e-3, 1e-4),
            table_offset=(0.0, 0.0, 0.8),
        )

        # 1. The graspable target object — a soda can (Coke mesh scaled
        #    to 9 cm tall, matching the previous orange block height).
        #    Variable name is kept as `self.soda` for backward compat
        #    with existing task_info / dataset keys.
        self.soda = _SodaCanObject(name="soda")

        # 2. Three-cassette parallel drawer assembly.
        self.cabinet = _ThreeDrawerCabinet(name="cabinet")

        # 3. Add target patch + drawerview camera to the arena.
        self._build_static_extras(self.arena)

        self.model = ManipulationTask(
            mujoco_arena=self.arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.soda, self.cabinet],
        )

    def _build_static_extras(self, arena):
        """Add the target patch + drawerview camera to the arena.

        The drawer cassettes (pedestal + sliding tray) are loaded from
        the bundled XML asset; no separate riser is built here. This
        method only places the red placement-target patch on the table
        and a side-mounted camera ("drawerview") that frames the row of
        drawer fronts.

        Coordinate convention (robosuite TableArena):
          - Panda base at x ≈ -0.66 reaching +X.
          - Drawer slide axis is world -X; drawers face -X (toward the
            robot) and slide toward the robot when pulled.
        """
        table_z = 0.8 + 0.025  # table_offset_z + table half-height

        # Default cabinet (assembly) center: middle of the table along X
        # so the closed drawer fronts sit ~0.55 m from the robot base
        # — comfortably inside reach without needing full extension.
        # Closer to the robot — was +0.05; the cassette row sits ~12
        # cm in from the back of the table, well within Panda reach
        # without forcing full-extension on the BASIC controller.
        cabinet_x_init = 0.00
        cabinet_y_init = 0.00

        # ---- Painted target patch ----
        # Place the patch on the table BETWEEN the robot and the row of
        # drawers, off to the +Y side so it doesn't overlap the slide
        # path. With the assembly at x≈+0.05 and drawers fully open at
        # x≈-0.13, a target at world (-0.20, +0.35) is comfortably
        # reachable and ≥15 cm from the open-drawer envelope.
        # Target patch sits in front of the (now closer) drawer row.
        # When drawer 0/2 is fully open at -0.10 - 0.18 = -0.28 in X,
        # the patch at -0.36 keeps a clean ~8 cm staging area.
        target_x_init = -0.26
        target_y_init = 0.35
        target = new_body(
            name="target_patch",
            pos=array_to_string([target_x_init, target_y_init, table_z + 0.001]),
        )
        # Both ring + disc are SOLID (collidable) so the gripper cannot
        # pass through them — fingers/can land on the target's top
        # surface, never below it.
        target.append(new_geom(
            name="target_ring", type="cylinder",
            size=array_to_string([self._TARGET_RADIUS * 1.18, 0.0008]),
            pos="0 0 0",
            rgba="1.0 1.0 1.0 1.0",
            group="1",
        ))
        target.append(new_geom(
            name="target_geom", type="cylinder",
            size=array_to_string([self._TARGET_RADIUS, 0.001]),
            pos=array_to_string([0, 0, 0.0015]),
            rgba=array_to_string([*self._TARGET_RGBA]),
            group="1",
        ))
        target.append(new_site(
            name="target_site",
            pos="0 0 0.002", size="0.003", rgba="0 0 0 0",
        ))
        arena.worldbody.append(target)

        # ---- Custom "drawerview" camera ----
        # Mounted up and to the operator side; aimed at the assembly's
        # main body so it frames the row of three drawer fronts.
        cam = ET.Element("camera", attrib={
            "name": "drawerview",
            "pos": f"{cabinet_x_init - 0.40:.3f} 1.20 1.45",
            "mode": "targetbody",
            "target": "cabinet_main",
        })
        arena.worldbody.append(cam)

        # Standard cross-task cameras (agentview / frontview /
        # sideview / birdview) — identical poses across every pomdp
        # task. The custom `drawerview` above remains as a
        # task-specific convenience camera.
        add_shared_cameras(arena)

    # ------------------------------------------------------------------
    # References & observables
    # ------------------------------------------------------------------
    def _setup_references(self):
        super()._setup_references()
        # All drawer joints / bodies / handle sites live INSIDE the
        # cabinet asset and have its naming prefix.
        self._drawer_joint_qposadr = []
        self._drawer_joint_dofadr = []
        for i in range(3):
            jid = self.sim.model.joint_name2id(f"cabinet_drawer_{i}_joint")
            self._drawer_joint_qposadr.append(self.sim.model.jnt_qposadr[jid])
            self._drawer_joint_dofadr.append(self.sim.model.jnt_dofadr[jid])
        self._drawer_body_ids = [
            self.sim.model.body_name2id(f"cabinet_drawer_{i}_link")
            for i in range(3)
        ]
        self._drawer_front_site_ids = [
            self.sim.model.site_name2id(f"cabinet_drawer_{i}_handle_site")
            for i in range(3)
        ]
        self._cabinet_body_id = self.sim.model.body_name2id("cabinet_main")
        self._target_body_id = self.sim.model.body_name2id("target_patch")
        self._target_site_id = self.sim.model.site_name2id("target_site")
        self._soda_body_id = self.sim.model.body_name2id(self.soda.root_body)

    def _setup_observables(self):
        return super()._setup_observables()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def _reset_internal(self):
        super()._reset_internal()

        # 1. Sample which drawer hides the orange block.
        # All randomness here is drawn from `self.rng` (seeded in
        # ManipulationEnv.__init__) so the same seed deterministically
        # reproduces drawer choice, cabinet pose, and target patch pose.
        #
        # Per-episode state (hidden drawer, target patch) is resolved with
        # the priority  explicit `_ep_meta` (dataset replay)  >  fresh
        # sample  >  what the loaded model / previous reset says
        # (`deterministic_reset`, i.e. inside `reset_from_xml_string`).
        meta = getattr(self, "_ep_meta", None) or {}
        meta_drawer = meta.get("soda_drawer_idx")
        meta_target = meta.get("target_xy")
        if not self.deterministic_reset:
            self.soda_drawer_idx = int(self.rng.integers(0, 3))
            dx = float(self.rng.uniform(-self._cabinet_pose_noise,
                                        self._cabinet_pose_noise))
            dy = float(self.rng.uniform(-self._cabinet_pose_noise,
                                        self._cabinet_pose_noise))
            dyaw = float(self.rng.uniform(-self._cabinet_yaw_noise,
                                          self._cabinet_yaw_noise))
            # Anchor the cabinet 12 cm in front of the table center
            # (was 0.10 — a stale literal from before the "bring
            # closer" pass), then add the now-zero pose-noise jitter.
            self.cabinet_pos = np.array([0.10 + dx, 0.00 + dy])
            self.cabinet_yaw = float(dyaw)
        if meta_drawer is not None:
            self.soda_drawer_idx = int(meta_drawer)
        if self.soda_drawer_idx is None:
            # reset_from_xml_string on a fresh env with no ep_meta: the caller
            # sets the simulator state next, which places the can.
            self.soda_drawer_idx = 0
        if self.cabinet_pos is None:
            self.cabinet_pos = np.array([0.10, 0.00])

        # 2. Position the parallel-drawer assembly. The asset is authored
        #    directly in world coordinates (drawer slides along world -X,
        #    drawer fronts face the robot), so the only rotation applied
        #    is the small per-episode yaw jitter.
        table_z = self.arena.table_top_abs[2]
        cabinet_center_z = table_z   # asset Z origin sits AT the table top

        from robosuite.utils.transform_utils import axisangle2quat
        q_noise = axisangle2quat(np.array([0.0, 0.0, self.cabinet_yaw]))
        wxyz_total = np.array([q_noise[3], q_noise[0], q_noise[1], q_noise[2]])

        self.sim.model.body_pos[self._cabinet_body_id] = np.array(
            [self.cabinet_pos[0], self.cabinet_pos[1], cabinet_center_z])
        self.sim.model.body_quat[self._cabinet_body_id] = wxyz_total

        # Reset all drawer joints to closed.
        for i in range(3):
            self.sim.data.qpos[self._drawer_joint_qposadr[i]] = 0.0
            self.sim.data.qvel[self._drawer_joint_dofadr[i]] = 0.0
        self.sim.forward()

        # 3. Place the red target patch in the MIDDLE of the table,
        #    in front of the (closed) drawer assembly. Position-only
        #    variation (the patch is a circle so orientation doesn't
        #    matter). The X/Y noise is sampled from self.rng so the
        #    same seed reproduces the same target pose deterministically.
        # Target patch is randomised inside a 6 × 40 cm rectangle in
        # front of the (fixed) drawer row. Clamps:
        #   - X ∈ [-0.24, -0.18] — shifted +0.15 m (away from robot arm)
        #     relative to the previous [-0.39, -0.33] range.
        #     NOTE: with drawers fully open at x ≈ -0.28, the target
        #     now sits inside the open-drawer X envelope; keep the
        #     target in the Y side lanes to avoid physical overlap.
        #   - Y ∈ [-0.20, +0.20] keeps the patch ≥ 21 cm clear of
        #     the table's side edges at y = ±0.5.
        #
        # The patch position lives in `sim.model.body_pos`, which is NOT
        # part of the simulator state, so it must not be re-drawn when an
        # episode is reloaded: `reset_from_xml_string` (used by
        # DataCollectionWrapper right after every reset, by robomimic's
        # `reset_to` and by the demo renderer) calls this method again
        # with `deterministic_reset=True`. Re-sampling there moved the
        # patch after the episode's model XML had been saved, so the saved
        # XML and every state replay showed a patch the demonstrator never
        # saw. Under a deterministic reset the patch stays where the
        # loaded XML puts it.
        if meta_target is not None:
            target_x, target_y = float(meta_target[0]), float(meta_target[1])
        elif not self.deterministic_reset:
            tx_noise = float(self.rng.uniform(-0.06, 0.06))
            ty_noise = float(self.rng.uniform(-0.20, 0.20))
            target_x = float(np.clip(-0.26 + tx_noise, -0.29, -0.23))
            target_y = float(np.clip(0.00 + ty_noise, -0.20, +0.20))
        else:
            target_x, target_y = [
                float(v) for v in self.sim.model.body_pos[self._target_body_id][:2]]
        self.sim.model.body_pos[self._target_body_id] = np.array(
            [target_x, target_y, table_z + 0.001])
        self.target_pos = np.array([target_x, target_y, table_z])

        # 4. Drop the soda can inside the chosen drawer, standing upright.
        #    The can's body origin is offset from the geometric center
        #    (bottom site at body z=-0.054), so the can-body-z that puts
        #    the bottom of the can on the drawer floor is
        #    floor_surface_z + _CAN_BOTTOM_OFFSET.
        i = self.soda_drawer_idx
        drawer_xyz = self.sim.data.body_xpos[self._drawer_body_ids[i]]
        floor_surface_z = drawer_xyz[2] + self._DRAWER_FLOOR_Z + 0.0025
        # Wider soda-in-drawer noise so the agent has to localise
        # the can after pulling the drawer (was ±1.5 cm × ±2 cm,
        # now ±3 cm × ±4 cm).
        hx = drawer_xyz[0] + float(self.rng.uniform(-0.030, 0.030))
        hy = drawer_xyz[1] + float(self.rng.uniform(-0.040, 0.040))
        hz = floor_surface_z + self._CAN_BOTTOM_OFFSET + 0.001
        self.sim.data.set_joint_qpos(
            self.soda.joints[0],
            np.array([hx, hy, hz, 1.0, 0.0, 0.0, 0.0]))
        self.sim.data.set_joint_qvel(
            self.soda.joints[0], np.zeros(6))

        # 5. Brief settling to let any contact convergence happen.
        for _ in range(15):
            self.sim.step()
            qv = np.array(self.sim.data.get_joint_qvel(self.soda.joints[0]))
            qv *= 0.5
            self.sim.data.set_joint_qvel(self.soda.joints[0], qv)
        self.sim.data.set_joint_qvel(self.soda.joints[0], np.zeros(6))
        # Re-pin drawer joint qpos in case the small jiggle from
        # settling perturbed them.
        for ii in range(3):
            self.sim.data.qpos[self._drawer_joint_qposadr[ii]] = 0.0
            self.sim.data.qvel[self._drawer_joint_dofadr[ii]] = 0.0

        # 6. Reset phase machine.
        self.task_phase = 0
        self.first_seen_target = False
        self.explored_mask = np.zeros(3, dtype=bool)
        self._explored_after_close = np.zeros(3, dtype=bool)
        self._was_open = np.zeros(3, dtype=bool)
        self.failed = False
        self.failure_reason = None

        self.sim.forward()

    # ------------------------------------------------------------------
    # Reward / phase machine helpers
    # ------------------------------------------------------------------
    def reward(self, action=None):
        return 1.0 if self._check_success() else 0.0

    def _drawer_qpos(self, i):
        return float(self.sim.data.qpos[self._drawer_joint_qposadr[i]])

    def _is_open(self, i):
        return self._drawer_qpos(i) >= self._OPEN_THRESHOLD

    def _is_closed(self, i):
        return self._drawer_qpos(i) <= self._CLOSED_THRESHOLD

    def _gripper_is_open(self):
        # Panda gripper: qpos[7] is the finger DOF.
        gripper_qpos = self.sim.data.qpos[7]
        arm = self.robots[0].arms[0]
        open_qpos = self.robots[0].gripper[arm].init_qpos[0]
        return float(np.abs(gripper_qpos)) - float(np.abs(open_qpos)) > 0.01

    def _soda_xyz(self):
        return self.sim.data.body_xpos[self._soda_body_id].copy()

    def _soda_above_cabinet(self):
        h = self._soda_xyz()[2]
        # Cassette top edge = pedestal top + shell height.
        cab_z = self.sim.data.body_xpos[self._cabinet_body_id][2]
        cab_top_z = cab_z + 2 * self._PEDESTAL_HALF_H + 2 * self._SHELL_HALF_Z
        return h > cab_top_z + 0.02

    def _soda_on_target(self):
        hx, hy, hz = self._soda_xyz()
        tx, ty, tz = self.target_pos
        dxy = float(np.linalg.norm(np.array([hx - tx, hy - ty])))
        return (dxy < self._TARGET_RADIUS) and (hz < tz + 0.05)

    def _post_action(self, action):
        reward, done, info = super()._post_action(action)

        # Track open/close transitions per drawer (rising/falling edges
        # on `_is_open`). We only mark a drawer as "explored & closed"
        # when it has been opened then re-closed. Re-opening any
        # explored-and-closed drawer is a hard failure.
        for i in range(3):
            now_open = self._is_open(i)
            if now_open and not self._was_open[i]:
                # Rising edge: drawer just opened.
                if self.explored_mask[i] and self._explored_after_close[i]:
                    self._fail(
                        f"re-opened previously explored {_DRAWER_NAMES[i]} drawer")
                    break
                # First open of this drawer.
                self.explored_mask[i] = True
            if (not now_open) and self._was_open[i] and self.explored_mask[i]:
                # Falling edge: drawer was open, now closed.
                self._explored_after_close[i] = True
            self._was_open[i] = now_open

        if not self.failed:
            self._advance_phase_machine()

        if self.failed or self._check_success():
            done = True
            self.done = True

        info = dict(info) if info is not None else {}
        info.update(self.task_info())
        return reward, done, info

    def _fail(self, reason):
        if self.failed:
            return
        self.failed = True
        self.failure_reason = reason
        print(f"[FAIL] {reason}")

    def _advance_phase_machine(self):
        if self.task_phase >= 3:
            return

        if self.task_phase == 0:
            if any(self._is_open(i) for i in range(3)):
                # Sees the soda-drawer being opened first time.
                if self._is_open(self.soda_drawer_idx):
                    self.first_seen_target = True
                self.task_phase = 1

        if self.task_phase == 1:
            # Need to lift soda above the cabinet AND the soda's
            # original drawer must be the open one (otherwise the agent
            # is still searching).
            if (self._is_open(self.soda_drawer_idx)
                    and self._soda_above_cabinet()
                    and not self._gripper_is_open()):
                self.task_phase = 2

        if self.task_phase == 2:
            # Success requires the soda to land on the target patch
            # AND the gripper to release (open).
            if self._soda_on_target() and self._gripper_is_open():
                self.task_phase = 3
                print("Phase 3 complete: soda placed on target. SUCCESS.")

    def _check_success(self):
        return self.task_phase == 3 and self._soda_on_target() and self._gripper_is_open()

    def _check_failure(self):
        return bool(self.failed)

    def is_done(self):
        return self._check_success() or self._check_failure()

    # ------------------------------------------------------------------
    # Episode metadata (for dataset replay)
    # ------------------------------------------------------------------
    def get_ep_meta(self):
        """Per-episode randomisation that the simulator state does not carry:
        the target patch position (a model parameter) and the hidden drawer.
        Stored with a demonstration (demo attr ``ep_meta``) and handed back
        through ``set_ep_meta`` so a replay shows the patch the demonstrator
        placed the can on.
        """
        meta = super().get_ep_meta()
        meta["target_xy"] = (
            [float(v) for v in np.asarray(self.target_pos)[:2]]
            if self.target_pos is not None else None)
        meta["soda_drawer_idx"] = (
            int(self.soda_drawer_idx) if self.soda_drawer_idx is not None else None)
        return meta

    def task_info(self):
        return {
            "soda_drawer_idx": int(self.soda_drawer_idx)
            if self.soda_drawer_idx is not None else -1,
            "task_phase": int(self.task_phase),
            "drawer_qpos": np.array(
                [self._drawer_qpos(i) for i in range(3)], dtype=np.float32),
            "drawer_open": np.array(
                [self._is_open(i) for i in range(3)], dtype=np.int8),
            "explored_mask": self.explored_mask.astype(np.int8).copy()
            if self.explored_mask is not None else np.zeros(3, dtype=np.int8),
            "explored_after_close": self._explored_after_close.astype(np.int8).copy()
            if self._explored_after_close is not None else np.zeros(3, dtype=np.int8),
            "first_seen_target": bool(self.first_seen_target),
            "failed": bool(self.failed),
            "failure_reason": self.failure_reason if self.failure_reason else "",
            "target_pos": np.asarray(self.target_pos, dtype=np.float32)
            if self.target_pos is not None else np.zeros(3, dtype=np.float32),
            "soda_xyz": self._soda_xyz().astype(np.float32)
            if self.soda_drawer_idx is not None else np.zeros(3, dtype=np.float32),
        }
