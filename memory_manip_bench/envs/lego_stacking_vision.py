"""
LegoStacking — two-brick hidden-order memory task.

Setup:
    Two 2×2 LEGO-styled bricks of distinct colours (RED and BLUE) sit
    FLAT on the table at FIXED positions (never moved). One brick has a
    HOLLOW bottom (normal brick) and the other has a SOLID bottom (star
    brick). A neutral light-gray build pad sits in the middle.

    Only the COLOUR → TYPE assignment is randomised per episode: each
    episode one of RED/BLUE is randomly chosen to be the star.

Goal:
    A stable 2-tall tower on the build pad with the STAR (filled-
    bottom) brick at the BOTTOM (slot 0) and the NORMAL (hollow-bottom)
    brick on top (slot 1).

Protocol:
    Attempt 1 — colour-to-type mapping unknown:
      1. Pick one brick and place it on the pad (slot 0).
      2. Pick the other brick and place it on top (slot 1).
         - Flush stack  → SUCCESS (normal on top).
         - Raised ~7 mm → WRONG ORDER (star on top): bricks respawn at
           exactly the same positions with exactly the same colours;
           `num_attempts` is incremented; episode continues.

    Attempt 2+ — agent remembers which colour was the star:
      3. Pick the star-coloured brick and place it on the pad (bottom).
      4. Place the other brick on top → SUCCESS.

Hidden state:
    Which colour (RED or BLUE) is the star. Randomised each episode.

Phase machine:
    Phase 0: No bricks on the build pad.
    Phase 1: One brick on the build pad (slot 0).
    Phase 2: SUCCESS — stable 2-tower, star at slot 0.

Failure (latched): Horizon reached without completing the tower.
"""

import os
import xml.etree.ElementTree as ET

import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from memory_manip_bench.arena import MemoryManipTableArena
from robosuite.models.objects import MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string, new_body, new_geom
from memory_manip_bench.envs._shared_cameras import add_shared_cameras
from memory_manip_bench.assets import asset_path


_COLOR_NAMES = {0: "RED", 1: "BLUE"}
_COLOR_RGBA  = {
    0: (0.92, 0.16, 0.16, 1.0),
    1: (0.12, 0.30, 0.90, 1.0),
}

_BRICK_NORMAL_XML = os.path.normpath(asset_path("objects",
    "lego_stacking", "brick_normal.xml"))
_BRICK_STAR_XML = os.path.normpath(asset_path("objects",
    "lego_stacking", "brick_star.xml"))


class _BrickObject(MujocoXMLObject):
    def __init__(self, name, xml_path):
        super().__init__(
            xml_path, name=name,
            joints=[dict(type="free", damping="0.005")],
            obj_type="all", duplicate_collision_geoms=True)


class LegoStackingVision(ManipulationEnv):
    # ---- Brick geometry ----
    _BRICK_BODY_H   = 0.036
    _STUD_HEIGHT    = 0.007

    # ---- Build pad ----
    _BASE_X         = -0.05
    _BASE_Y         =  0.00
    _BASE_HALF_X    =  0.080
    _BASE_HALF_Y    =  0.080
    _BASE_HALF_Z    =  0.003

    # ---- Brick start positions ----
    # Two slots at ±Y; slot_perm decides which brick goes in which slot.
    # Slot 0 → y = -0.10, Slot 1 → y = +0.10.
    _BRICK_START_X     = -0.25
    _BRICK_START_Y     = [-0.10, 0.10]   # index = slot index

    # ---- Detection thresholds ----
    _Z_SLOT_TOL         = 0.008
    _XY_SLOT_TOL        = 0.05
    _SETTLE_LIN_SPEED   = 0.010
    _SETTLE_ANG_SPEED   = 0.10
    _SETTLE_STEPS       = 5
    _SUCCESS_HOLD_STEPS = 10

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
        reward_shaping=False,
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
        horizon=2500,
        ignore_done=False,
        hard_reset=True,
        camera_names=("agentview", "robot0_eye_in_hand"),
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mjviewer",
        renderer_config=None,
        seed=None,
    ):
        # color_perm[i] = colour index (0=RED, 1=BLUE) for brick i.
        # slot_perm[i]  = start slot (0=LEFT, 1=RIGHT) for brick i.
        # Both randomised each episode; neither changes during soft resets.
        self.color_perm = np.array([0, 1], dtype=np.int8)
        self.slot_perm  = np.array([0, 1], dtype=np.int8)

        self.task_phase   = 0
        self.failed       = False
        self.failure_reason = None
        self.num_attempts = 0

        self._settled_steps      = np.zeros(2, dtype=np.int32)
        self.brick_in_slot       = np.full(2, -1, dtype=np.int8)
        self._success_hold_count = 0

        # Cached settled qpos for fast soft-reset (set after first placement).
        self._start_qpos = None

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
    # Model
    # ------------------------------------------------------------------
    def _load_model(self):
        super()._load_model()

        self.robots[0].robot_model.set_base_xpos(
            self.robots[0].robot_model.base_xpos_offset["table"](1.0))

        self.arena = MemoryManipTableArena(
            table_full_size=(1.0, 1.0, 0.05),
            table_friction=(1.0, 5e-3, 1e-4),
            table_offset=(0.0, 0.0, 0.8),
        )

        # bricks[0] = star (filled bottom), bricks[1] = normal (hollow bottom).
        self.bricks = [
            _BrickObject(name="brick_star",   xml_path=_BRICK_STAR_XML),
            _BrickObject(name="brick_normal", xml_path=_BRICK_NORMAL_XML),
        ]

        self._build_static_extras(self.arena)

        self.model = ManipulationTask(
            mujoco_arena=self.arena,
            mujoco_robots=[r.robot_model for r in self.robots],
            mujoco_objects=self.bricks,
        )

    def _build_static_extras(self, arena):
        base = new_body(name="base_plate",
                        pos=array_to_string([self._BASE_X, self._BASE_Y, 0.80]))
        base.append(new_geom(
            name="base_plate_geom", type="box",
            size=array_to_string([self._BASE_HALF_X,
                                   self._BASE_HALF_Y,
                                   self._BASE_HALF_Z]),
            pos=array_to_string([0.0, 0.0, self._BASE_HALF_Z]),
            rgba="0.62 0.62 0.64 1", group="1",
            friction="1.0 0.05 0.001", solref="0.005 1",
        ))
        arena.worldbody.append(base)

        # `assemblyview` — the data-collection camera. This is the *exact*
        # pose of InsertPegVision's `peg_focus_view` camera (see
        # insert_peg_vision.py): target anchor at world (-0.22, 0, 0.94),
        # camera at world (0.44, 0, 1.27), `targetbody` mode, fovy 50.
        # Camera and anchor share y = 0 so the view direction lies in the
        # world x-z plane and the table edge renders perfectly level
        # (no roll).
        anchor = new_body(name="assemblyview_anchor",
                          pos=array_to_string([-0.22, 0.0, 0.94]))
        anchor.append(new_geom(
            name="assemblyview_anchor_geom", type="sphere",
            size=array_to_string([0.001]),
            rgba="0 0 0 0", group="2", conaffinity="0", contype="0",
        ))
        arena.worldbody.append(anchor)
        arena.worldbody.append(ET.Element("camera", attrib={
            "name": "assemblyview",
            "pos": array_to_string([0.44, 0.0, 1.27]),
            "mode": "targetbody",
            "target": "assemblyview_anchor",
            "fovy": "50",
        }))
        # `peg_focus_view` — the same pose as `assemblyview` above, but named
        # to match InsertPegVision's data-collection camera (so datasets built
        # from this env carry a `peg_focus_view_image` obs key).
        arena.worldbody.append(ET.Element("camera", attrib={
            "name": "peg_focus_view",
            "pos": array_to_string([0.44, 0.0, 1.27]),
            "mode": "targetbody",
            "target": "assemblyview_anchor",
            "fovy": "50",
        }))

        add_shared_cameras(arena)

    # ------------------------------------------------------------------
    # References
    # ------------------------------------------------------------------
    def _setup_references(self):
        super()._setup_references()

        self._base_body_id = self.sim.model.body_name2id("base_plate")

        self._brick_body_ids = [
            self.sim.model.body_name2id(b.root_body) for b in self.bricks
        ]
        self._brick_qvel_adrs = [
            self.sim.model.jnt_dofadr[
                self.sim.model.joint_name2id(b.joints[0])]
            for b in self.bricks
        ]

        # Geom ids for each brick (excluding decorative dark markers).
        n_body = self.sim.model.nbody
        self._brick_geom_ids = [[] for _ in range(2)]
        for bi in range(2):
            in_sub = np.zeros(n_body, dtype=bool)
            in_sub[self._brick_body_ids[bi]] = True
            for bid in range(self._brick_body_ids[bi], n_body):
                if in_sub[self.sim.model.body_parentid[bid]]:
                    in_sub[bid] = True
            for gid in range(self.sim.model.ngeom):
                if in_sub[self.sim.model.geom_bodyid[gid]]:
                    gname = self.sim.model.geom_id2name(gid) or ""
                    if ("star_arm" in gname or "star_hub" in gname
                            or "bottom_anti_stud" in gname):
                        continue
                    self._brick_geom_ids[bi].append(gid)

    def _setup_observables(self):
        return super()._setup_observables()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def _reset_internal(self):
        super()._reset_internal()

        if not self.deterministic_reset:
            # Full randomisation + placement (normal episode start).
            cp = np.arange(2, dtype=np.int8)
            self.rng.shuffle(cp)
            self.color_perm = cp
            sp = np.arange(2, dtype=np.int8)
            self.rng.shuffle(sp)
            self.slot_perm = sp

            # Paint bricks.
            self._apply_colors()

            # Place bricks and settle.
            self._place_bricks()

            # Cache the settled qpos so soft resets can restore them instantly.
            self._start_qpos = [
                self.sim.data.get_joint_qpos(b.joints[0]).copy()
                for b in self.bricks
            ]

            star_y   = float(self._start_qpos[0][1])
            normal_y = float(self._start_qpos[1][1])
            print(
                f"[RESET] color_perm={self.color_perm.tolist()}  "
                f"slot_perm={self.slot_perm.tolist()}  "
                f"Star={_COLOR_NAMES[int(self.color_perm[0])]}@y={star_y:.3f}  "
                f"Normal={_COLOR_NAMES[int(self.color_perm[1])]}@y={normal_y:.3f}"
            )
        # else: deterministic_reset=True means DataCollectionWrapper is doing an
        # XML-string reload to make the episode replayable.  The wrapper will
        # call sim.set_state_from_flattened() right after to restore the correct
        # physics state, so we must NOT re-randomise or re-place bricks here —
        # just fall through to reset the counters below.

        # Reset counters (always, including during deterministic restores).
        self.task_phase          = 0
        self.failed              = False
        self.failure_reason      = None
        self.num_attempts        = 0
        self._settled_steps[:]   = 0
        self.brick_in_slot[:]    = -1
        self._success_hold_count = 0

    def _apply_colors(self):
        """Paint each brick according to the current color_perm."""
        for bi in range(2):
            rgba = np.array(_COLOR_RGBA[int(self.color_perm[bi])], dtype=np.float32)
            for gid in self._brick_geom_ids[bi]:
                self.sim.model.geom_rgba[gid] = rgba

    def _place_bricks(self):
        """Teleport both bricks to their fixed start positions and settle."""
        from robosuite.utils.transform_utils import axisangle2quat

        table_z = 0.80
        identity_q = axisangle2quat(np.array([0.0, 0.0, 0.0]))
        wxyz = np.array([identity_q[3], identity_q[0],
                          identity_q[1], identity_q[2]])

        for bi in range(2):
            x = self._BRICK_START_X
            y = self._BRICK_START_Y[int(self.slot_perm[bi])]
            z = table_z + 0.001
            self.sim.data.set_joint_qpos(
                self.bricks[bi].joints[0],
                np.concatenate([[x, y, z], wxyz]))
            self.sim.data.set_joint_qvel(
                self.bricks[bi].joints[0], np.zeros(6))

        self.sim.forward()

        for _ in range(120):
            self.sim.step()
        for bi in range(2):
            self.sim.data.set_joint_qvel(self.bricks[bi].joints[0], np.zeros(6))
        self.sim.forward()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def reward(self, action=None):
        return 1.0 if self._check_success() else 0.0

    def _base_top_z(self):
        return (float(self.sim.data.body_xpos[self._base_body_id][2])
                + 2 * self._BASE_HALF_Z)

    def _base_world_xy(self):
        bx = self.sim.data.body_xpos[self._base_body_id]
        return np.array([bx[0], bx[1]])

    def _brick_xyz(self, bi):
        return self.sim.data.body_xpos[self._brick_body_ids[bi]].copy()

    def _brick_speed(self, bi):
        adr = self._brick_qvel_adrs[bi]
        v_lin = float(np.linalg.norm(self.sim.data.qvel[adr:adr + 3]))
        v_ang = float(np.linalg.norm(self.sim.data.qvel[adr + 3:adr + 6]))
        return v_lin, v_ang

    def _is_settled(self, bi):
        return self._settled_steps[bi] >= self._SETTLE_STEPS

    def _panda_gripper_open_qpos(self, robot, arm):
        """Fully-open finger positions (matches position-actuator ctrl targets)."""
        aids = np.asarray(robot._ref_joint_gripper_actuator_indexes[arm], dtype=int)
        cr   = self.sim.model.actuator_ctrlrange[aids]
        # finger1 opens at max ctrl; finger2 opens at min ctrl (see panda_gripper.xml).
        return np.array([cr[0, 1], cr[1, 0]], dtype=np.float64)

    def _sync_gripper_open(self, robot, arm):
        """Snap fingers open and reset Panda gripper + controller state so the
        next env.step() does not pull the gripper closed from a stale goal."""
        gname  = robot.get_gripper_name(arm)
        gmodel = robot.gripper[arm]
        # User teleop feeds 1-D deltas into format_action, which accumulates
        # this 2-vector — [1, -1] is fully open for the dual position actuators.
        gmodel.current_action = np.array([1.0, -1.0])
        gpart = robot.composite_controller.part_controllers[gname]
        gpart.set_goal(np.array([1.0, -1.0]))
        applied = np.asarray(gpart.run_controller(), dtype=np.float64).ravel()
        aids    = np.asarray(robot._ref_joint_gripper_actuator_indexes[arm], dtype=int)
        low, high = self.sim.model.actuator_ctrlrange[aids, 0], self.sim.model.actuator_ctrlrange[aids, 1]
        self.sim.data.ctrl[aids] = np.clip(applied, low, high)

    def _slot_z_centers(self):
        bt = self._base_top_z()
        return np.array([bt, bt + self._BRICK_BODY_H])

    def _classify_brick_slot(self, bi):
        xyz     = self._brick_xyz(bi)
        bxy     = self._base_world_xy()
        dxy     = float(np.linalg.norm(xyz[:2] - bxy))
        if dxy > self._XY_SLOT_TOL:
            return -1
        slot_zs = self._slot_z_centers()
        dz      = np.abs(slot_zs - xyz[2])
        slot    = int(np.argmin(dz))
        if dz[slot] > self._Z_SLOT_TOL:
            return -1
        return slot

    def _fail(self, reason):
        if self.failed:
            return
        self.failed         = True
        self.failure_reason = reason
        print(f"[FAIL] {reason}")

    # ------------------------------------------------------------------
    # Wrong-order detection & soft reset
    # ------------------------------------------------------------------
    def _check_wrong_order(self):
        """Star (bricks[0]) settled in slot 1, normal (bricks[1]) in slot 0."""
        slots = self.brick_in_slot
        if slots[0] < 0 or slots[1] < 0:
            return False
        if not (self._is_settled(0) and self._is_settled(1)):
            return False
        arm          = self.robots[0].arms[0]
        gripper_qpos = self.sim.data.qpos[8]
        open_qpos    = self.robots[0].gripper[arm].init_qpos[0] * 2
        if np.abs(np.abs(open_qpos) - np.abs(gripper_qpos)) >= 0.005:
            return False
        return int(slots[0]) == 1 and int(slots[1]) == 0

    def _do_soft_reset(self):
        """Restore bricks to their fixed start positions and repaint
        with the same colours.  Episode continues uninterrupted."""
        # Restore exact settled qpos from episode start.
        for bi, brick in enumerate(self.bricks):
            self.sim.data.set_joint_qpos(brick.joints[0], self._start_qpos[bi])
            self.sim.data.set_joint_qvel(brick.joints[0], np.zeros(6))

        # Fully open gripper: init_qpos is only ~half-open; use actuator limits.
        robot   = self.robots[0]
        arm     = robot.arms[0]
        open_q  = self._panda_gripper_open_qpos(robot, arm)
        self.sim.data.qpos[robot._ref_gripper_joint_pos_indexes[arm]] = open_q
        self.sim.data.qvel[robot._ref_gripper_joint_vel_indexes[arm]] = 0
        self._sync_gripper_open(robot, arm)
        self._apply_colors()
        self.sim.forward()
        # Reset per-step trackers.
        self._settled_steps[:]   = 0
        self.brick_in_slot[:]    = -1
        self.task_phase          = 0
        self.num_attempts       += 1
        self._success_hold_count = 0

        star_y   = float(self._start_qpos[0][1])
        normal_y = float(self._start_qpos[1][1])
        star_side   = "LEFT"  if star_y   < 0 else "RIGHT"
        normal_side = "LEFT"  if normal_y < 0 else "RIGHT"
        print(
            f"[Wrong order] Bricks respawned (attempt {self.num_attempts}). "
            f"Star={_COLOR_NAMES[int(self.color_perm[0])]}@{star_side}(y={star_y:.3f})  "
            f"Normal={_COLOR_NAMES[int(self.color_perm[1])]}@{normal_side}(y={normal_y:.3f})"
        )

    # ------------------------------------------------------------------
    # Success / failure / done
    # ------------------------------------------------------------------
    def _check_success(self):
        """Star (bricks[0]) settled in slot 0, normal (bricks[1]) in slot 1,
        gripper open."""
        slots = self.brick_in_slot
        if slots[0] != 0 or slots[1] != 1:
            return False
        if not (self._is_settled(0) and self._is_settled(1)):
            return False
        arm          = self.robots[0].arms[0]
        gripper_qpos = self.sim.data.qpos[8]
        open_qpos    = self.robots[0].gripper[arm].init_qpos[0] * 2
        if np.abs(np.abs(open_qpos) - np.abs(gripper_qpos)) >= 0.005:
            return False
        return True

    def _check_failure(self):
        return bool(self.failed)

    def is_done(self):
        return (self._success_hold_count >= self._SUCCESS_HOLD_STEPS
                or self._check_failure())

    def _post_action(self, action):
        reward, done, info = super()._post_action(action)

        # 1. Update per-brick settle counters.
        for bi in range(2):
            v_lin, v_ang = self._brick_speed(bi)
            if v_lin < self._SETTLE_LIN_SPEED and v_ang < self._SETTLE_ANG_SPEED:
                self._settled_steps[bi] = min(
                    self._settled_steps[bi] + 1, self._SETTLE_STEPS)
            else:
                self._settled_steps[bi] = 0

        # 2. Classify each brick's stack slot.
        for bi in range(2):
            self.brick_in_slot[bi] = self._classify_brick_slot(bi)

        # 3. Phase 0 → 1 once any brick reaches the pad.
        if self.task_phase == 0 and (self.brick_in_slot >= 0).any():
            self.task_phase = 1

        # 4. Wrong-order detection → soft reset (episode continues).
        if not done and not self.failed and self._check_wrong_order():
            self._do_soft_reset()
            done = False

        # 5. Success detection (must hold for several steps).
        if self._check_success():
            self._success_hold_count = min(
                self._success_hold_count + 1, self._SUCCESS_HOLD_STEPS)
            if self.task_phase < 2:
                self.task_phase = 2
                print(
                    f"[SUCCESS] Star ({_COLOR_NAMES[int(self.color_perm[0])]}) "
                    f"at bottom, normal ({_COLOR_NAMES[int(self.color_perm[1])]}) "
                    f"on top. Attempts before success: {self.num_attempts}."
                )
        else:
            self._success_hold_count = 0

        # 6. Horizon failure.
        if done and not self._check_success() and not self.failed:
            self._fail("horizon reached without completing the tower")

        if self.failed or self._success_hold_count >= self._SUCCESS_HOLD_STEPS:
            done      = True
            self.done = True

        info = dict(info) if info is not None else {}
        info.update(self.task_info())
        return reward, done, info

    def task_info(self):
        return {
            "color_perm":       np.asarray(self.color_perm, dtype=np.int8).copy(),
            "slot_perm":        np.asarray(self.slot_perm,  dtype=np.int8).copy(),
            "star_color_idx":   int(self.color_perm[0]),
            "normal_color_idx": int(self.color_perm[1]),
            "brick_in_slot":    np.asarray(self.brick_in_slot,
                                            dtype=np.int8).copy(),
            "task_phase":       int(self.task_phase),
            "num_attempts":     int(self.num_attempts),
            "failed":           bool(self.failed),
            "failure_reason":   self.failure_reason or "",
        }
