"""
OpenDoorsVision - 3-door "find the push-openable one" task.

Setup:
    A 3-door cabinet sits on a riser pedestal at the side of the table.
    Each door is hinged on its LEFT edge. Per episode, exactly ONE door
    is openable (by PUSHING) and the other TWO are fully locked (rigid,
    do not move at all). Which door is openable is sampled
    deterministically from the env seed - the operator is not told.

Goal:
    Open the single openable door by pushing it past `_OPEN_THRESHOLD`.
    The operator probes the doors one by one to discover which one
    opens. Locked doors simply don't budge.

No-repeat rule:
    The operator may approach each door at most ONCE. An "attempt" on
    door i is registered as a rising edge of gripper-to-handle
    proximity (distance crosses below `_PROX_ENTER`); the gripper has
    to back off past `_PROX_EXIT` before another rising edge could
    fire. Touching the same door a second time hard-fails the
    episode, forcing the operator to commit to a guess.

Phase machine:
    Phase 0 (initial)  : no doors approached yet.
    Phase 1 (probing)  : at least one door has been approached.
    Phase 2 (success)  : the openable door is past `_OPEN_THRESHOLD`.

Sampled randomness (seed-deterministic via numpy global RNG):
    - which of the 3 doors is openable (uniform over {0, 1, 2})
    - small XY+yaw cabinet pose noise

The env exposes `task_info()` so the runner / dataset / teleop can
report which door was the openable one and the current hinge angles.
"""

import os
import xml.etree.ElementTree as ET

import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from memory_manip_bench.arena import MemoryManipTableArena
from robosuite.models.objects import MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import (
    array_to_string, new_body, new_geom, new_site,
)
from memory_manip_bench.envs._shared_cameras import add_shared_cameras
from memory_manip_bench.assets import asset_path


_DOOR_NAMES = {0: "LEFT", 1: "MIDDLE", 2: "RIGHT"}

_DOOR_CABINET_XML = os.path.normpath(asset_path("objects",
    "door", "three_door_cabinet.xml"))


class _ThreeDoorCabinet(MujocoXMLObject):
    def __init__(self, name="doorcab"):
        super().__init__(_DOOR_CABINET_XML, name=name, joints=None,
                         obj_type="all", duplicate_collision_geoms=False)


class OpenDoorsVision(ManipulationEnv):
    # ---- Geometry constants (must match three_door_cabinet.xml) ----
    _CABINET_W = 0.432            # half-extent X (cabinet exterior — 86.4 cm wide)
    _CABINET_D = 0.030            # half-extent Y (depth — 6 cm, frame only, no back)
    _CABINET_HALF_HEIGHT = 0.350  # half-height (70 cm tall)
    _DOOR_HALF_W = 0.130          # half-width of one door panel (26 cm wide)

    # ---- Task thresholds ----
    # The locked doors are clamped to a near-zero hinge range so they
    # cannot move at all. The openable door swings only in the PUSH
    # direction (positive hinge), with the same one-way hard stop in
    # the pull direction.
    _TRIED_THRESHOLD = np.deg2rad(5.0)   # >= this hinge angle (abs) counts as "moved"
    _OPEN_THRESHOLD = np.deg2rad(30.0)   # >= this counts as "open" — moderate swing
    _CLOSED_THRESHOLD = np.deg2rad(8.0)  # < this counts as "closed"
    _CORRECT_RANGE = np.deg2rad(95.0)    # max hinge magnitude for the openable door

    # ---- Per-door proximity / attempt tracking ----
    # An attempt on door i is a rising edge of gripper proximity to
    # door i's handle site. Hysteresis: enter at < _PROX_ENTER, latch
    # released only after distance exceeds _PROX_EXIT.
    _PROX_ENTER = 0.08   # 8 cm
    _PROX_EXIT = 0.15    # 15 cm — must back off before another attempt counts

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
        horizon=2000,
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
        cabinet_pose_noise=0.05,   # +/- 5 cm XY jitter (clamped per-axis)
        cabinet_yaw_noise=0.175,   # +/- 0.175 rad ~= +/- 10 deg yaw jitter
        seed=None,
        reward_shaping=False
    ):
        # Per-episode random state (filled in `_reset_internal`).
        # `openable_door_idx` is the index (0, 1, or 2) of the single
        # door that can be pushed open this episode. The other two
        # doors are locked (rigid).
        self.openable_door_idx = None  # int in {0, 1, 2}
        self.cabinet_pos = None        # (2,) world XY
        self.cabinet_yaw = 0.0
        # Phase machine.
        self.task_phase = 0
        self.tried_mask = None         # (3,) bool — doors ever moved past _TRIED_THRESHOLD
        self.opened_mask = None        # (3,) bool — doors currently above _OPEN_THRESHOLD
        # Per-door attempt counts (rising-edge of gripper proximity to
        # the handle site). Hysteresis is tracked in `_near_latch`.
        self.door_attempt_count = None  # (3,) int
        self._near_latch = None         # (3,) bool — True while gripper still in proximity
        self.total_attempts = 0
        self.failed = False
        self.failure_reason = None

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

        # custom_start_angles = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785] 
        # self.robots[0].init_qpos = np.array(custom_start_angles)

        self.arena = MemoryManipTableArena(
            table_full_size=(1.0, 1.0, 0.05),
            table_friction=(1.0, 5e-3, 1e-4),
            table_offset=(0.0, 0.0, 0.8),
        )

        self.cabinet = _ThreeDoorCabinet(name="doorcab")
        self._build_static_extras(self.arena)

        self.model = ManipulationTask(
            mujoco_arena=self.arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.cabinet],
        )

    def _build_static_extras(self, arena):
        """Add a custom doorview camera looking at the cabinet from above
        and to one side. The cabinet is rotated -90 deg so the doors
        face world -X (toward the robot); the camera sits on the +Y side
        of the cabinet so it can frame all three doors at once.
        """
        cam = ET.Element("camera", attrib={
            "name": "doorview",
            "pos": "-0.7 1.20 1.70",
            "mode": "targetbody",
            "target": "doorcab_main",
        })
        arena.worldbody.append(cam)

        # Standard cross-task cameras (agentview / frontview /
        # sideview / birdview) — identical poses across every pomdp
        # task. The custom `doorview` above remains as a task-specific
        # convenience camera.
        add_shared_cameras(arena)

    # ------------------------------------------------------------------
    # References
    # ------------------------------------------------------------------
    def _setup_references(self):
        super()._setup_references()
        # Door hinge joints — qpos is a single scalar, qvel the same.
        self._door_joint_ids = []
        self._door_joint_qposadr = []
        self._door_joint_dofadr = []
        for i in range(3):
            jid = self.sim.model.joint_name2id(f"doorcab_door_{i}_hinge")
            self._door_joint_ids.append(jid)
            self._door_joint_qposadr.append(self.sim.model.jnt_qposadr[jid])
            self._door_joint_dofadr.append(self.sim.model.jnt_dofadr[jid])
        self._door_body_ids = [
            self.sim.model.body_name2id(f"doorcab_door_{i}_link")
            for i in range(3)
        ]
        self._door_handle_site_ids = [
            self.sim.model.site_name2id(f"doorcab_door_{i}_handle_site")
            for i in range(3)
        ]
        self._cabinet_body_id = self.sim.model.body_name2id("doorcab_main")
        # End-effector site for measuring gripper-to-handle distance.
        self._eef_site_id = list(self.robots[0].eef_site_id.values())[0]

    def _setup_observables(self):
        return super()._setup_observables()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def _reset_internal(self):
        super()._reset_internal()

        # 1. Resolve per-episode random state.
        #    Priority: explicit `_ep_meta` (set by robomimic's reset_to
        #    during dataset replay) > fresh sample > previous values
        #    (deterministic_reset path, e.g. inside reset_from_xml_string).
        #    Storing these in ep_meta lets `dataset_states_to_obs.py`
        #    rebuild the exact same cabinet pose + openable door for
        #    each demo when converting state→image datasets.
        meta = getattr(self, "_ep_meta", None) or {}
        meta_openable = meta.get("openable_door_idx")
        meta_cab_pos = meta.get("cabinet_pos")
        meta_cab_yaw = meta.get("cabinet_yaw")
        has_meta = (
            meta_openable is not None
            and meta_cab_pos is not None
            and meta_cab_yaw is not None
        )

        if has_meta:
            self.openable_door_idx = int(meta_openable)
            self.cabinet_pos = np.asarray(meta_cab_pos, dtype=np.float64)
            self.cabinet_yaw = float(meta_cab_yaw)
        elif not self.deterministic_reset:
            self.openable_door_idx = int(np.random.randint(3))
            dx = np.random.uniform(-self._cabinet_pose_noise,
                                   self._cabinet_pose_noise)
            dy = np.random.uniform(-self._cabinet_pose_noise,
                                   self._cabinet_pose_noise)
            dyaw = np.random.uniform(-self._cabinet_yaw_noise,
                                     self._cabinet_yaw_noise)
            # Cabinet center sits at the middle of the table along X
            # (cx = 0.0) so the robot has room to extend forward into
            # the handles without the gripper starting on top of them.
            # With cx = 0, the cabinet front face lands at world x
            # ~0.012 and the sphere knobs at world x ~-0.098, putting
            # the handles ~0.56 m from the robot base (-0.66, 0) —
            # comfortably inside reach but not crowded.
            # Cabinet was previously moved to cx = -0.12 (which was
            # too close — the gripper had no clearance behind the
            # door's swing arc when the door was opened by pushing).
            # Pull it halfway back to cx = -0.04: front face at world
            # x ≈ -0.028, knobs at x ≈ -0.138, ~0.52 m from the robot
            # base. Comfortable reach + clean swing room.
            # cx = float(np.clip(-0.04 + dx, -0.08, +0.00))
            # cy = float(np.clip(0.00 + dy, -0.04, +0.04))
            cx = float(np.clip(-0.05 + dx, 0.05, 0.15))

            cy = float(np.clip(0.00 + dy, -0.04, +0.04))
            self.cabinet_pos = np.array([cx, cy])
            self.cabinet_yaw = float(dyaw)

        # 2. Place cabinet directly on the table (no riser). The asset's
        #    -Y is its FRONT face; we rotate the cabinet -90 deg about Z
        #    so the front faces world -X (toward the robot) and the row
        #    of three doors lines up along world Y.
        table_z = self.arena.table_top_abs[2]
        cabinet_center_z = table_z + self._CABINET_HALF_HEIGHT

        from robosuite.utils.transform_utils import axisangle2quat, quat_multiply
        q_face_robot = axisangle2quat(np.array([0.0, 0.0, -np.pi / 2.0]))
        q_noise = axisangle2quat(np.array([0.0, 0.0, self.cabinet_yaw]))
        q_total = quat_multiply(q_noise, q_face_robot)
        wxyz_total = np.array([q_total[3], q_total[0], q_total[1], q_total[2]])

        self.sim.model.body_pos[self._cabinet_body_id] = np.array(
            [self.cabinet_pos[0], self.cabinet_pos[1], cabinet_center_z])
        self.sim.model.body_quat[self._cabinet_body_id] = wxyz_total

        # 3. Set per-door hinge ranges. Sign convention (set by the
        #    cabinet's -90 deg rotation):
        #       negative hinge -> free edge swings TOWARD robot (PULL)
        #       positive hinge -> free edge swings AWAY into cabinet  (PUSH)
        #    The openable door's range is [0, +CORRECT_RANGE] so it can
        #    only be pushed open. The other two doors get a tiny
        #    epsilon range around 0 (MuJoCo requires range[0] strictly
        #    less than range[1]) so they are effectively rigid -
        #    1e-4 rad is ~0.006 deg, far below any visible motion.
        for i in range(3):
            jid = self._door_joint_ids[i]
            if i == self.openable_door_idx:
                lo, hi = 0.0, self._CORRECT_RANGE
            else:
                lo, hi = -1e-4, 1e-4
            self.sim.model.jnt_range[jid] = np.array([lo, hi])
            self.sim.data.qpos[self._door_joint_qposadr[i]] = 0.0
            self.sim.data.qvel[self._door_joint_dofadr[i]] = 0.0
        self.sim.forward()

        # 4. Reset phase machine.
        self.task_phase = 0
        self.tried_mask = np.zeros(3, dtype=bool)
        self.opened_mask = np.zeros(3, dtype=bool)
        self.door_attempt_count = np.zeros(3, dtype=np.int32)
        self._near_latch = np.zeros(3, dtype=bool)
        self.total_attempts = 0
        self.failed = False
        self.failure_reason = None

    # ------------------------------------------------------------------
    # Phase / reward / done
    # ------------------------------------------------------------------
    def reward(self, action=None):
        return 1.0 if self._check_success() else 0.0

    def _door_angle(self, i):
        return float(self.sim.data.qpos[self._door_joint_qposadr[i]])

    def _door_is_tried(self, i):
        return abs(self._door_angle(i)) >= self._TRIED_THRESHOLD

    def _door_is_open(self, i):
        return abs(self._door_angle(i)) >= self._OPEN_THRESHOLD

    def _fail(self, reason):
        if self.failed:
            return
        self.failed = True
        self.failure_reason = reason
        print(f"[FAIL] {reason}")

    def _post_action(self, action):
        reward, done, info = super()._post_action(action)

        # Update per-door opened/tried masks (hinge-motion based —
        # only the openable door can flip these).
        for i in range(3):
            now_tried = self._door_is_tried(i)
            if now_tried and not self.tried_mask[i]:
                self.tried_mask[i] = True
                print(f"[MOVE] {_DOOR_NAMES[i]} door moved.")
            self.opened_mask[i] = self._door_is_open(i)

        # Proximity-based attempt counter with hysteresis. Each
        # rising edge of "gripper is near handle i" is one attempt
        # on door i; the latch only releases once the gripper backs
        # off past _PROX_EXIT, so brief jitter doesn't double-count.
        eef_pos = self.sim.data.site_xpos[self._eef_site_id]
        for i in range(3):
            handle_pos = self.sim.data.site_xpos[self._door_handle_site_ids[i]]
            dist = float(np.linalg.norm(eef_pos - handle_pos))
            if (not self._near_latch[i]) and dist < self._PROX_ENTER:
                self._near_latch[i] = True
                self.door_attempt_count[i] += 1
                self.total_attempts += 1
                print(f"[ATTEMPT {self.door_attempt_count[i]}] "
                      f"{_DOOR_NAMES[i]} door (total attempts: "
                      f"{self.total_attempts}).")
            elif self._near_latch[i] and dist > self._PROX_EXIT:
                self._near_latch[i] = False

        # Phase update.
        n_tried = int(self.tried_mask.sum())
        if self.task_phase == 0 and n_tried >= 1:
            self.task_phase = 1
        if self.task_phase < 2 and self._openable_door_is_open():
            self.task_phase = 2
            print(f"Phase 2 complete: {_DOOR_NAMES[self.openable_door_idx]} "
                  f"door is open. SUCCESS.")

        # Failure: any door attempted more than once.
        if (not self.failed) and bool((self.door_attempt_count > 1).any()):
            repeats = [_DOOR_NAMES[i] for i in range(3)
                       if self.door_attempt_count[i] > 1]
            self._fail(f"repeat attempt on door(s): {', '.join(repeats)}")

        if self.failed or self._check_success():
            done = True
            self.done = True

        info = dict(info) if info is not None else {}
        info.update(self.task_info())
        return reward, done, info

    def _openable_door_is_open(self):
        if self.openable_door_idx is None or self.opened_mask is None:
            return False
        return bool(self.opened_mask[self.openable_door_idx])

    def _check_success(self):
        # Success requires the openable door to be open AND no door
        # to have been attempted more than once.
        if self.door_attempt_count is not None and bool(
                (self.door_attempt_count > 1).any()):
            return False
        return self._openable_door_is_open()

    def _check_failure(self):
        return bool(self.failed)

    def is_done(self):
        return self._check_success() or self._check_failure()

    # ------------------------------------------------------------------
    # Episode metadata (for dataset replay)
    # ------------------------------------------------------------------
    def get_ep_meta(self):
        """Persist the per-episode randomization so dataset replay
        (`robomimic.scripts.dataset_states_to_obs`) regenerates the
        identical cabinet pose and openable-door choice via
        `set_ep_meta` → `_reset_internal`.
        """
        meta = super().get_ep_meta()
        meta["openable_door_idx"] = (
            int(self.openable_door_idx)
            if self.openable_door_idx is not None
            else None
        )
        meta["cabinet_pos"] = (
            [float(x) for x in np.asarray(self.cabinet_pos).tolist()]
            if self.cabinet_pos is not None
            else None
        )
        meta["cabinet_yaw"] = float(self.cabinet_yaw)
        return meta

    def task_info(self):
        return {
            "openable_door_idx": (int(self.openable_door_idx)
                                  if self.openable_door_idx is not None
                                  else -1),
            "task_phase": int(self.task_phase),
            "door_angle": np.array(
                [self._door_angle(i) for i in range(3)], dtype=np.float32),
            "tried_mask": (self.tried_mask.astype(np.int8).copy()
                           if self.tried_mask is not None
                           else np.zeros(3, dtype=np.int8)),
            "opened_mask": (self.opened_mask.astype(np.int8).copy()
                            if self.opened_mask is not None
                            else np.zeros(3, dtype=np.int8)),
            "door_attempt_count": (self.door_attempt_count.astype(np.int32).copy()
                                   if self.door_attempt_count is not None
                                   else np.zeros(3, dtype=np.int32)),
            "total_attempts": int(self.total_attempts),
            "failed": bool(self.failed),
            "failure_reason": self.failure_reason if self.failure_reason else "",
        }
