"""
Uncover-Blocks — four-cover hidden-block memory task (UncoverBlockVisionHard).

Setup:
    N identical mushroom-style covers (large teal hemispherical
    domes with brown knob handles) sit in a row on the table at
        slot i : (cover_x, y = (i - (N-1)/2) * OFFSET),  i = 0..N-1
    with small per-episode XY pose noise. Exactly ONE of the N
    covers conceals a small red cube on the table; the other N-1
    cover empty floor. Which slot hides the block is sampled per
    episode and is invisible from any camera (the dome is opaque).

Goal:
    Lift the cover that hides the block (so the red cube is exposed),
    using AT MOST N cover-lifts. Re-lifting a cover that has already
    been lifted-and-set-down is a memory failure.

Failure (latched, terminates the episode):
    * Re-lift: a cover previously lifted (and re-settled on the table)
      is lifted again.
    * Budget: more than N distinct cover-lifts without revealing the
      block. (With only N covers and the no-re-lift rule, this is
      essentially the same condition.)
    * Horizon reached.

Phase machine:
    Phase 0 (initial): no cover lifted yet.
    Phase 1: at least one cover has been lifted.
    Phase 2 (success): the cover hiding the block has been lifted.

Sampled randomness (seed-deterministic via numpy global RNG):
    - hidden block slot ∈ {0, ..., N-1} (uniform)
    - small XY pose noise on each cover slot
    - small XY pose noise on the block (within its cover's interior)
"""

import os
import xml.etree.ElementTree as ET

import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from memory_manip_bench.arena import MemoryManipTableArena
from robosuite.models.objects import MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import (
    array_to_string, find_elements, new_body, new_geom, new_site,
)
from memory_manip_bench.envs._shared_cameras import add_shared_cameras
from memory_manip_bench.assets import asset_path


# Module-level slot-name dict for callers (e.g. teleop scripts).
# For variants with a different cover count, prefer `env.slot_names`.


def _make_slot_names(n):
    """Return a {slot_idx: human_name} dict for an N-cover row."""
    if n == 3:
        return {0: "LEFT", 1: "MIDDLE", 2: "RIGHT"}
    if n == 4:
        return {0: "LEFT", 1: "MID_LEFT", 2: "MID_RIGHT", 3: "RIGHT"}
    return {i: f"SLOT{i}" for i in range(n)}


_SLOT_NAMES = _make_slot_names(4)

_COVER_XML = os.path.normpath(asset_path("objects",
    "uncover_block", "cover.xml"))
_BLOCK_XML = os.path.normpath(asset_path("objects",
    "uncover_block", "block.xml"))


class _CoverObject(MujocoXMLObject):
    """Loader for a teal cover (free-joint so the gripper can lift it)."""
    def __init__(self, name):
        super().__init__(
            _COVER_XML, name=name,
            joints=[dict(type="free", damping="0.005")],
            obj_type="all", duplicate_collision_geoms=True)


class _BlockObject(MujocoXMLObject):
    """Loader for the small red cube."""
    def __init__(self, name):
        super().__init__(
            _BLOCK_XML, name=name,
            joints=[dict(type="free", damping="0.005")],
            obj_type="all", duplicate_collision_geoms=True)


class UncoverBlockVisionHard(ManipulationEnv):
    # ---- Cover geometry (matches cover.xml) ----
    _COVER_OUTER_R   = 0.060
    _COVER_INNER_R   = 0.052
    _COVER_HEIGHT    = 0.148     # rim → top of knob
    _COVER_DOME_H    = 0.090     # rim → apex (without stem/knob)
    _KNOB_TOP_Z      = 0.148

    # ---- Block geometry (matches block.xml) ----
    _BLOCK_HALF      = 0.0225    # 45 mm cube

    # ---- Slot layout ----
    _COVER_X         = -0.05
    _COVER_Y_OFFSET  = 0.20      # |y| of slots 0 and 2

    # ---- Lift detection ----
    # Cover body origin sits at the rim, so a settled cover has
    # body_xpos.z ≈ table_top. We say a cover is "LIFTED" once its
    # body z exceeds table_top + LIFT_THRESHOLD. At 15 cm the rim
    # is well above the dome's full height (14.8 cm), so the cover
    # is unambiguously off the table and the block beneath is fully
    # exposed.
    _LIFT_THRESHOLD  = 0.15
    # A cover is "SETTLED-DOWN" again once its body z drops back
    # below SETTLE_Z_THRESHOLD AND its translational+angular speed
    # has been below the settle thresholds for SETTLE_STEPS frames.
    _SETTLE_Z_THRESHOLD = 0.020
    _SETTLE_LIN_SPEED   = 0.015
    _SETTLE_ANG_SPEED   = 0.20
    _SETTLE_STEPS       = 5

    # ---- Failure rules / cover count defaults ----
    # If `max_attempts` is not passed to __init__, the budget is set
    # to `num_covers` (i.e. the agent may lift each cover at most once
    # before failing). The benchmark task uses four covers.
    _DEFAULT_NUM_COVERS = 4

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
        # Task knobs. cover_pose_noise widened from 0.012 → 0.040 m
        # so each cover spawns within an 8 × 8 cm square around its
        # nominal slot — the agent must localise three independently-
        # placed covers per episode rather than treating them as
        # near-fixed.
        cover_pose_noise=0.040,
        block_pose_noise=0.012,
        num_covers=None,
        max_attempts=None,
        seed=None,
    ):
        # Cover count + per-episode budget.
        self._num_covers = int(num_covers) if num_covers is not None else self._DEFAULT_NUM_COVERS
        if self._num_covers < 2:
            raise ValueError(f"num_covers must be >= 2 (got {self._num_covers})")
        self._max_attempts = int(max_attempts) if max_attempts is not None else self._num_covers
        self.slot_names = _make_slot_names(self._num_covers)

        # Per-episode state.
        self.block_slot       = self._num_covers // 2    # which slot hides the block
        # Per-cover state machine bookkeeping.
        self.cover_lifted     = None         # bool[N] — currently above lift threshold
        self.cover_was_lifted = None         # bool[N] — previous-step value
        # `cover_attempt_count[i]` — number of distinct lift events for
        # cover i (rising-edge from settled-down → lifted).
        self.cover_attempt_count = None
        # `cover_resettled[i]` — True once cover i has been lifted and
        # then settled back down on the table. A subsequent rising
        # edge from this state is a re-lift (memory failure).
        self.cover_resettled  = None
        # `cover_settle_steps[i]` — # consecutive control steps with
        # cover i below the settle z threshold and at rest.
        self._cover_settle_steps = None

        self.task_phase       = 0
        self.failed           = False
        self.failure_reason   = None
        self.discovered_cover_idx = None

        self._cover_pose_noise = float(cover_pose_noise)
        self._block_pose_noise = float(block_pose_noise)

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

        self.covers = [
            _CoverObject(name=f"cover_{i}") for i in range(self._num_covers)
        ]
        self.block = _BlockObject(name="hidden_block")

        self._build_static_extras(self.arena)

        self.model = ManipulationTask(
            mujoco_arena=self.arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.covers + [self.block],
        )

    # ------------------------------------------------------------------
    # Static asset construction (cameras only — no extra geometry)
    # ------------------------------------------------------------------
    def _build_static_extras(self, arena):
        """Add a custom uncover-view camera + override `agentview` so
        the policy sees the row of three covers cleanly from over the
        robot's shoulder."""

        anchor = new_body(name="uncoverview_anchor", pos="0.05 0.0 0.86")
        anchor.append(new_geom(
            name="uncoverview_anchor_geom", type="sphere",
            size=array_to_string([0.001]),
            rgba="0 0 0 0",
            group="2", conaffinity="0", contype="0",
        ))
        arena.worldbody.append(anchor)
        # Front-left elevated 3/4 view (NOT looking down the row of
        # covers — that would project all three covers onto the same
        # image column).
        arena.worldbody.append(ET.Element("camera", attrib={
            "name": "uncoverview",
            "pos": "-0.55 0.95 1.45",
            "mode": "targetbody",
            "target": "uncoverview_anchor",
        }))

        # Standard cross-task cameras (agentview / frontview /
        # sideview / birdview) — identical poses across every pomdp
        # task. The custom `uncoverview` above remains as a
        # task-specific convenience camera.
        add_shared_cameras(arena)

    # ------------------------------------------------------------------
    # References
    # ------------------------------------------------------------------
    def _setup_references(self):
        super()._setup_references()

        self._cover_body_ids = [
            self.sim.model.body_name2id(c.root_body) for c in self.covers
        ]
        self._cover_qvel_adrs = [
            self.sim.model.jnt_dofadr[
                self.sim.model.joint_name2id(c.joints[0])]
            for c in self.covers
        ]
        self._block_body_id = self.sim.model.body_name2id(self.block.root_body)

    def _setup_observables(self):
        return super()._setup_observables()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def _reset_internal(self):
        super()._reset_internal()

        table_z = self._table_top_z()

        n = self._num_covers
        # 1. Sample hidden block slot + per-cover XY noise.
        if not self.deterministic_reset:
            self.block_slot = int(self.rng.integers(0, n))
            cover_offsets = self.rng.uniform(
                -self._cover_pose_noise, self._cover_pose_noise, size=(n, 2))
            block_offset = self.rng.uniform(
                -self._block_pose_noise, self._block_pose_noise, size=2)
        else:
            self.block_slot = n // 2
            cover_offsets = np.zeros((n, 2), dtype=np.float64)
            block_offset = np.zeros(2, dtype=np.float64)

        # 2. Place each cover at its slot, sitting on the table with
        #    the rim at z = table_top.
        slot_center = (n - 1) / 2.0
        cover_world_xy = np.zeros((n, 2), dtype=np.float64)
        for i in range(n):
            slot_y = (i - slot_center) * self._COVER_Y_OFFSET
            x = self._COVER_X + cover_offsets[i, 0]
            y = slot_y + cover_offsets[i, 1]
            cover_world_xy[i] = np.array([x, y])
            # Spawn 1 mm above the table so the cover settles onto its
            # rim under gravity.
            z = table_z + 0.001
            self.sim.data.set_joint_qpos(
                self.covers[i].joints[0],
                np.concatenate([[x, y, z], [1.0, 0.0, 0.0, 0.0]]))
            self.sim.data.set_joint_qvel(
                self.covers[i].joints[0], np.zeros(6))

        # 3. Place the block under the chosen cover. Block centre lies
        #    inside the cover's interior (radius 52 mm) with small
        #    pose noise.
        block_x = float(cover_world_xy[self.block_slot, 0]) + float(block_offset[0])
        block_y = float(cover_world_xy[self.block_slot, 1]) + float(block_offset[1])
        block_z = table_z + 0.0005     # 0.5 mm above table
        self.sim.data.set_joint_qpos(
            self.block.joints[0],
            np.concatenate([[block_x, block_y, block_z], [1.0, 0.0, 0.0, 0.0]]))
        self.sim.data.set_joint_qvel(self.block.joints[0], np.zeros(6))

        self.sim.forward()

        # 4. Settle covers + block under gravity.
        for _ in range(120):
            self.sim.step()
        for i in range(n):
            self.sim.data.set_joint_qvel(self.covers[i].joints[0], np.zeros(6))
        self.sim.data.set_joint_qvel(self.block.joints[0], np.zeros(6))
        self.sim.forward()

        # 5. Reset phase machine + counters.
        self.task_phase            = 0
        self.failed                = False
        self.failure_reason        = None
        self.discovered_cover_idx  = None
        self.cover_lifted          = np.zeros(n, dtype=bool)
        self.cover_was_lifted      = np.zeros(n, dtype=bool)
        self.cover_attempt_count   = np.zeros(n, dtype=np.int32)
        # A cover starts in the "settled" state; the first lift counts
        # as attempt 1, but a re-lift requires a return to the settled
        # state AFTER having been lifted at least once.
        self.cover_resettled       = np.zeros(n, dtype=bool)
        self._cover_settle_steps   = np.full(n, self._SETTLE_STEPS, dtype=np.int32)

    # ------------------------------------------------------------------
    # Helpers + phase / reward / done
    # ------------------------------------------------------------------
    def reward(self, action=None):
        return 1.0 if self._check_success() else 0.0

    def _table_top_z(self):
        if hasattr(self, "arena") and self.arena is not None:
            return float(self.arena.table_top_abs[2])
        return 0.80

    def _cover_z(self, i):
        return float(self.sim.data.body_xpos[self._cover_body_ids[i]][2])

    def _cover_xy(self, i):
        return self.sim.data.body_xpos[self._cover_body_ids[i]][:2]

    def _block_xy(self):
        return self.sim.data.body_xpos[self._block_body_id][:2]

    def _closest_cover_to_block(self):
        block_xy = self._block_xy()
        cover_dists = [np.linalg.norm(self._cover_xy(i) - block_xy)
                       for i in range(self._num_covers)]
        closest = int(np.argmin(cover_dists))
        return closest, float(cover_dists[closest])

    def _cover_speed(self, i):
        adr = self._cover_qvel_adrs[i]
        v_lin = float(np.linalg.norm(self.sim.data.qvel[adr:adr + 3]))
        v_ang = float(np.linalg.norm(self.sim.data.qvel[adr + 3:adr + 6]))
        return v_lin, v_ang

    def _is_cover_lifted(self, i):
        return self._cover_z(i) > self._table_top_z() + self._LIFT_THRESHOLD

    def _is_cover_settled(self, i):
        z = self._cover_z(i)
        if z > self._table_top_z() + self._SETTLE_Z_THRESHOLD:
            return False
        return self._cover_settle_steps[i] >= self._SETTLE_STEPS

    def _block_is_exposed(self):
        """Return True if no cover is currently shielding the block."""
        closest, closest_dist = self._closest_cover_to_block()
        if closest_dist > self._COVER_OUTER_R:
            return True
        return self._is_cover_lifted(closest)

    def _fail(self, reason):
        if self.failed:
            return
        self.failed = True
        self.failure_reason = reason
        print(f"[FAIL] {reason}")

    def _post_action(self, action):
        reward, done, info = super()._post_action(action)

        # 1. Update per-cover settle counters.
        for i in range(self._num_covers):
            v_lin, v_ang = self._cover_speed(i)
            z = self._cover_z(i)
            settled_now = (z < self._table_top_z() + self._SETTLE_Z_THRESHOLD
                           and v_lin < self._SETTLE_LIN_SPEED
                           and v_ang < self._SETTLE_ANG_SPEED)
            if settled_now:
                self._cover_settle_steps[i] = min(
                    self._cover_settle_steps[i] + 1, self._SETTLE_STEPS)
            else:
                self._cover_settle_steps[i] = 0

        # 2. Detect rising edges of "lifted" — these are the ATTEMPT
        #    events. Distinguish first-lift vs re-lift via the
        #    cover_resettled flag.
        for i in range(self._num_covers):
            self.cover_lifted[i] = self._is_cover_lifted(i)
            if self.cover_lifted[i] and not self.cover_was_lifted[i]:
                # Rising edge: a fresh "lift" event.
                if self.cover_attempt_count[i] >= 1 and not self.cover_resettled[i]:
                    # Cover has been lifted before and HASN'T returned
                    # to a settled-on-table state yet — this is just a
                    # bounce/up-down within the same lift, not a new
                    # attempt. Don't count.
                    pass
                else:
                    self.cover_attempt_count[i] += 1
                    is_re_lift = (self.cover_attempt_count[i] > 1)
                    is_block_slot = (i == self.block_slot)
                    tag = "BLOCK" if is_block_slot else "EMPTY"
                    print(f"[LIFT] cover {self.slot_names[i]} ({tag}) "
                          f"attempt #{int(self.cover_attempt_count[i])} "
                          f"(total_lifts={int(self.cover_attempt_count.sum())}).")
                    self.cover_resettled[i] = False
                    if is_re_lift:
                        self._fail(
                            f"re-lifted cover {self.slot_names[i]} after it had "
                            f"already been put back down")

            self.cover_was_lifted[i] = self.cover_lifted[i]

            # Track when a cover has returned to a settled-down state
            # AFTER having been lifted at least once. Subsequent rising
            # edges from this state are real re-lift attempts.
            if (self.cover_attempt_count[i] >= 1
                    and self._is_cover_settled(i)
                    and not self.cover_lifted[i]):
                self.cover_resettled[i] = True

        # 3. Phase update.
        if self.task_phase == 0 and self.cover_attempt_count.sum() >= 1:
            self.task_phase = 1
        if self.task_phase < 2 and self._check_success():
            if self.discovered_cover_idx is None:
                closest, _ = self._closest_cover_to_block()
                self.discovered_cover_idx = closest
            self.task_phase = 2
            discovered_name = self.slot_names[self.discovered_cover_idx]
            print(f"Phase 2 complete: cover {discovered_name} lifted, "
                  f"block exposed. SUCCESS.")

        # 4. Budget failure: more than _max_attempts distinct lifts.
        if (not self.failed and not self._check_success()
                and int(self.cover_attempt_count.sum()) > self._max_attempts):
            self._fail(
                f"exceeded the {self._max_attempts}-lift budget without "
                f"finding the block")

        # 5. Horizon failure.
        if (done and not self._check_success() and not self.failed):
            self._fail("horizon reached without finding the block")

        if self.failed or self._check_success():
            done = True
            self.done = True

        info = dict(info) if info is not None else {}
        info.update(self.task_info())
        return reward, done, info

    def _check_success(self):
        if self.cover_attempt_count is None:
            return False
        # Success means the block is actually exposed (no cover shielding it),
        # and we've made at least one lift attempt this episode.
        return bool(self.cover_attempt_count.sum() >= 1 and self._block_is_exposed())

    def _check_failure(self):
        return bool(self.failed)

    def is_done(self):
        return self._check_success() or self._check_failure()

    def task_info(self):
        if self.cover_attempt_count is None:
            ac = np.zeros(self._num_covers, dtype=np.int32)
            cl = np.zeros(self._num_covers, dtype=np.int8)
        else:
            ac = self.cover_attempt_count.copy()
            cl = self.cover_lifted.astype(np.int8).copy()
        return {
            "block_slot":           int(self.block_slot),
            "discovered_cover_idx": int(self.discovered_cover_idx)
            if self.discovered_cover_idx is not None else -1,
            "cover_attempt_count":  ac,
            "cover_lifted":         cl,
            "total_lifts":          int(ac.sum()),
            "task_phase":           int(self.task_phase),
            "failed":               bool(self.failed),
            "failure_reason":       self.failure_reason if self.failure_reason else "",
        }
