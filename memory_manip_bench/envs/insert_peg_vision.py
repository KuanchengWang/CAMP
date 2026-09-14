"""
InsertPeg — three-hole memory peg insertion task.

Setup:
    A short row of three visually-IDENTICAL circular cavities, drilled
    top-down into stubby towers, sits a short reach in front of the
    peg-stand (centres along y):
        * hole 0 (FRONT, world y = -0.12)
        * hole 1 (MIDDLE, world y =  0.00)
        * hole 2 (BACK,  world y = +0.12)
    Two of the holes are SHORT — the peg bottoms out early and sticks
    visibly ~5 cm above the rim. The remaining "CORRECT" hole is deep
    enough that the peg's shaft drops fully in and its handle comes to
    rest on the rim. Which hole is correct is sampled per episode, so
    the agent must REMEMBER which holes it has already tried and
    proven not-fit.

    An open-top cylindrical cup ("peg stand") closer to the robot
    holds the peg vertical at reset; the agent grasps the exposed
    handle and tries each hole.

Goal:
    Drop the peg into the CORRECT hole (peg top <= rim + 8 mm).

Failure (latched, terminates the episode):
    * The peg is inserted past the entry threshold into the SAME
      hole more than once (i.e. the agent re-tried a hole it had
      already proven not-fit).
    * The horizon is reached without success.

Phase machine:
    Phase 0 (initial): peg in stand, no hole tried.
    Phase 1: at least one hole has been tried.
    Phase 2 (success): peg seated in correct hole.

Sampled randomness (seed-deterministic via numpy global RNG):
    - which hole is the "correct" one (uniform over {0, 1, 2})
    - small XY pose noise on the peg-stand (the agent must localise it)

Implementation note — DataCollectionWrapper compatibility:
    Per-episode geometry that varies (peg-stand XY, which hole is the
    deep one) is expressed via JOINTS (peg-stand on a free joint, each
    hole's depth "filler" on a vertical slide joint) and set through
    ``set_joint_qpos`` rather than by mutating ``model.body_pos``.
    ``DataCollectionWrapper`` re-creates the sim from a captured XML +
    flattened state every reset; ``qpos`` survives that round-trip but
    runtime ``body_pos`` edits do NOT — doing it the body_pos way left
    the peg sitting *next to* an un-moved stand, and all holes at full
    depth. The hole-board itself is static (no per-episode noise).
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


_HOLE_NAMES = {0: "FRONT", 1: "MIDDLE", 2: "BACK"}

_PEG_XML = os.path.normpath(asset_path("objects",
    "insert_peg", "peg.xml"))


class _PegObject(MujocoXMLObject):
    """Loader for the peg asset (free-joint so it can be picked up)."""
    def __init__(self, name):
        super().__init__(
            _PEG_XML, name=name,
            joints=[dict(type="free", damping="0.005")],
            obj_type="all", duplicate_collision_geoms=True)


class InsertPegVision(ManipulationEnv):
    # ---- Peg ----
    # Two-piece: thin shaft (insertion end) + wide handle (grasp end).
    _SHAFT_RADIUS  = 0.010
    _SHAFT_LENGTH  = 0.080
    _HANDLE_RADIUS = 0.020          # > _HOLE_RADIUS so it can't enter a hole
    _HANDLE_LENGTH = 0.040           # cosmetic length; handle rests on rim
    _PEG_LENGTH    = 0.126           # total bottom-of-shaft → top-of-knob
    # Body-frame z of the wide band's BOTTOM face (band center 0.080,
    # half-height 0.0025 in peg.xml). When the peg rests in the stand
    # this face bottoms out on the cup rim — used to compute the exact
    # resting height so the peg spawns already seated (no drop / no
    # settling impulse that could nudge it sideways out of the cup).
    _PEG_BAND_BOTTOM_Z = 0.0775

    # ---- Hole towers ----
    # Each tower: solid cylinder base + annular wall of N wedges.
    # 32 facets at 1.10× tangential overlap → near-cylindrical
    # appearance from any reasonable distance.
    _HOLE_RADIUS    = 0.016          # 6 mm clearance vs shaft (r=0.010) — roomy, easy insert
    _TOWER_RADIUS   = 0.024          # outer post radius (10 mm wall)
    _BLOCK_HEIGHT   = 0.110
    _CORRECT_DEPTH  = 0.080          # = SHAFT_LENGTH (handle stops on rim when seated)
    _SHORT_DEPTH    = 0.030          # peg ends up ~90 mm above the rim — clearly wrong
    _BASE_THICKNESS = _BLOCK_HEIGHT - _CORRECT_DEPTH   # 0.030 m
    _N_WEDGES       = 32             # wall facets per post (high-overlap → smooth)
    _HOLE_Y_OFFSET  = 0.12           # |y| of FRONT and BACK posts (12 cm spacing)
    _BOARD_X        = -0.13          # row of holes a short reach in front of the peg-stand
    _BOARD_Y        = 0.00
    # Per-hole depth "filler": a stubby cylinder on a vertical SLIDE
    # joint. slide qpos 0 → it sits on the cavity floor, raising the
    # effective floor to SHORT_DEPTH below the rim (hole is SHORT);
    # slide qpos _FILLER_PARKED_DISP → it is dropped far below the
    # table, leaving the cavity at full CORRECT_DEPTH (hole is deep).
    _FILLER_HALF_Z       = (_CORRECT_DEPTH - _SHORT_DEPTH) / 2.0   # 0.025 m
    _FILLER_CENTER_Z     = _BASE_THICKNESS + _FILLER_HALF_Z        # board-frame z, slide=0
    _FILLER_PARKED_DISP  = -0.70     # slide displacement that hides it under the table
    _STAND_JOINT  = "peg_stand_joint"
    _FILLER_JOINTS = ("hole_filler_0_joint", "hole_filler_1_joint", "hole_filler_2_joint")

    # ---- Peg stand (cylindrical wood cup) ----
    # Cup is now as tall as the peg shaft so the wider band (r=0.0185)
    # rests directly on the cup rim — mechanical stop. CG of the peg
    # sits below this support, so the peg is genuinely stable instead
    # of balancing on its tip and tipping out during settle.
    _STAND_X            = -0.31      # peg-stand x (whole workspace nudged a bit off the robot)
    _STAND_Y            =  0.00
    _STAND_INNER_HALF   = 0.013      # 3 mm radial clearance vs shaft (r=0.010)
    _STAND_OUTER_HALF   = 0.030      # wider rim → bigger band-contact area
    _STAND_HEIGHT       = 0.085      # cup depth = shaft length, band sits on rim
    _STAND_FLOOR_THICK  = 0.005

    # ---- Detection thresholds ----
    _ENTRY_DEPTH        = 0.020      # shaft bottom 2 cm below rim → counts as "in hole"
    _SUCCESS_BOTTOM_TOL = 0.008      # shaft bottom within 8 mm of correct floor → seated
    _XY_TOLERANCE       = 0.012      # peg-bottom XY within 1.2 cm of hole centre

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
        render_camera="peg_focus_view",   # close over-shoulder view of peg + holes
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        lite_physics=True,
        horizon=2500,
        ignore_done=False,
        hard_reset=True,
        camera_names=("peg_focus_view", "robot0_eye_in_hand"),
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mjviewer",
        renderer_config=None,
        # Task knobs — peg_pose_noise sets the half-extent of the
        # square region the peg-stand spawns within (the agent must
        # localise the peg every episode). board_pose_noise is kept for
        # backwards compatibility but is now a no-op (the hole-board is
        # static — its pose can't be carried through DataCollection-
        # Wrapper's XML+state reset, so it's no longer randomised).
        board_pose_noise=0.020,
        peg_pose_noise=0.050,
        seed=None,
    ):
        # Per-episode state. NOTE: correct_hole_idx is a read-only
        # PROPERTY derived from the sim (which hole's depth-filler is
        # parked) — not a cached attribute — so it stays consistent
        # after DataCollectionWrapper's XML+state reset round-trip.
        self.peg_in_hole       = None    # bool[3]
        self.peg_was_in_hole   = None    # bool[3]
        self.peg_cleared_rim   = None    # bool[3] — peg has been above rim
                                         # since the last counted attempt on
                                         # hole i (gate for re-attempt logic)
        self.attempt_count     = None    # int[3]
        self.task_phase        = 0
        self.failed            = False
        self.failure_reason    = None

        self._board_pose_noise = float(board_pose_noise)
        self._peg_pose_noise   = float(peg_pose_noise)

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
    # Derived per-episode state
    # ------------------------------------------------------------------
    @property
    def correct_hole_idx(self):
        """Index (0/1/2) of the deep "correct" hole, READ from the sim:
        it is the hole whose depth-filler slide-joint is parked far
        below the table. Deriving it from the live sim state (rather
        than caching the sampled value) keeps it in sync with the
        filler positions after DataCollectionWrapper reloads the sim
        from a captured XML + flattened state — that reload re-runs a
        deterministic reset (which would otherwise reset the cached
        value to the default) and then restores qpos on top."""
        try:
            zs = [float(np.atleast_1d(self.sim.data.get_joint_qpos(j))[0])
                  for j in self._FILLER_JOINTS]
        except Exception:
            return 1
        return int(np.argmin(zs))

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

        self.peg = _PegObject(name="peg")

        self._build_static_extras(self.arena)

        self.model = ManipulationTask(
            mujoco_arena=self.arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.peg],
        )

    # ------------------------------------------------------------------
    # Static asset construction (board + stand + cameras)
    # ------------------------------------------------------------------
    def _build_static_extras(self, arena):
        """Build three SEPARATE cylindrical hole-towers and a matching
        peg-stand directly in the arena worldbody. Each tower is a
        solid disc base + an annular ring of N wedge boxes, leaving a
        clearly visible CIRCULAR cavity drilled into the top. Per-hole
        "filler" bodies are positioned at reset so their height
        controls each hole's effective depth.

        Also overrides `agentview` so the policy sees the workspace
        over the robot's shoulder rather than the steep close-up that
        TableArena's default produces here."""

        table_z = 0.80                                # = arena.table_top_abs[2]

        # --- Materials (rgba on geom; arena merge plays nicest with
        #     bare rgba rather than additional <asset> blocks). ---
        BASE_RGBA   = "0.22 0.24 0.28 1"   # dark steel base
        WALL_RGBA   = "0.74 0.76 0.80 1"   # brushed steel wall
        RIM_RGBA    = "0.90 0.92 0.95 1"   # polished rim
        CAVITY_RGBA = "0.06 0.07 0.09 1"   # nearly-black cavity floor / filler
        WOOD_RGBA   = "0.62 0.42 0.22 1"   # warm wood
        WOOD_DARK_RGBA = "0.42 0.27 0.12 1"

        hole_y = [-self._HOLE_Y_OFFSET, 0.0, +self._HOLE_Y_OFFSET]

        wall_half_z   = (self._BLOCK_HEIGHT - self._BASE_THICKNESS) / 2.0
        wall_center_z = (self._BLOCK_HEIGHT + self._BASE_THICKNESS) / 2.0
        r_mid = (self._TOWER_RADIUS + self._HOLE_RADIUS) / 2.0
        radial_half = (self._TOWER_RADIUS - self._HOLE_RADIUS) / 2.0
        # Tangential half-width with 5% overlap so adjacent wedges fuse
        # visually rather than leaving thin cracks.
        tangential_half = r_mid * np.tan(np.pi / self._N_WEDGES) * 1.05

        def _make_tower(parent, ti, cx, cy):
            # 1) Solid disc base — gives the cavity a clean dark floor
            #    and visually "anchors" the post to the table.
            parent.append(new_geom(
                name=f"hole_post_{ti}_base",
                type="cylinder",
                size=array_to_string([
                    self._TOWER_RADIUS, self._BASE_THICKNESS / 2.0]),
                pos=array_to_string(
                    [cx, cy, self._BASE_THICKNESS / 2.0]),
                rgba=BASE_RGBA, group="1",
                friction="1.0 0.005 0.0001", solref="0.005 1",
            ))
            # 2) A nearly-black "cavity bottom" thin disc, sitting just
            #    above the base, so when you peer into the hole you see
            #    a dark drilled floor (the brushed-steel base would
            #    otherwise reflect light and read as "shallow").
            parent.append(new_geom(
                name=f"hole_post_{ti}_floor_dark",
                type="cylinder",
                size=array_to_string([
                    self._HOLE_RADIUS - 0.0005, 0.0008]),
                pos=array_to_string([
                    cx, cy, self._BASE_THICKNESS + 0.0008]),
                rgba=CAVITY_RGBA, group="1",
                conaffinity="0", contype="0",
            ))
            # 3) Annular wall — N wedge boxes around the cavity.
            for w in range(self._N_WEDGES):
                theta = 2.0 * np.pi * w / self._N_WEDGES
                wx = cx + r_mid * np.cos(theta)
                wy = cy + r_mid * np.sin(theta)
                # MuJoCo Z-axis Euler to align the box's X-axis with
                # the radial direction.
                parent.append(new_geom(
                    name=f"hole_post_{ti}_wall_{w:02d}",
                    type="box",
                    size=array_to_string([
                        radial_half, tangential_half, wall_half_z]),
                    pos=array_to_string([wx, wy, wall_center_z]),
                    euler=array_to_string([0.0, 0.0, theta]),
                    rgba=WALL_RGBA, group="1",
                    friction="1.0 0.005 0.0001", solref="0.005 1",
                ))
            # 4) Polished rim — thin annular ring at the very top so
            #    the round hole is clearly visible from above (16 thin
            #    wedge facets, no collision).
            rim_outer = self._TOWER_RADIUS + 0.0008
            rim_inner = self._HOLE_RADIUS + 0.0010
            rim_r_mid = (rim_outer + rim_inner) / 2.0
            rim_radial_half = (rim_outer - rim_inner) / 2.0
            rim_tangential_half = rim_r_mid * np.tan(np.pi / self._N_WEDGES) * 1.05
            for w in range(self._N_WEDGES):
                theta = 2.0 * np.pi * w / self._N_WEDGES
                wx = cx + rim_r_mid * np.cos(theta)
                wy = cy + rim_r_mid * np.sin(theta)
                parent.append(new_geom(
                    name=f"hole_post_{ti}_rim_{w:02d}",
                    type="box",
                    size=array_to_string([
                        rim_radial_half, rim_tangential_half, 0.0010]),
                    pos=array_to_string([
                        wx, wy, self._BLOCK_HEIGHT + 0.0010]),
                    euler=array_to_string([0.0, 0.0, theta]),
                    rgba=RIM_RGBA, group="1",
                    conaffinity="0", contype="0",
                ))

        # ---- Hole board (parent of the three posts) ----
        # Body sits AT the table top so all child geoms use body-frame
        # z (0 = table top, _BLOCK_HEIGHT = top of post). The board is
        # STATIC (no per-episode pose noise) so it does not need a joint.
        board = new_body(name="hole_board",
                         pos=array_to_string([self._BOARD_X, self._BOARD_Y, table_z]))
        for ti, hy in enumerate(hole_y):
            _make_tower(board, ti, 0.0, hy)

        # ---- Per-hole filler bodies (depth selectors) ----
        # CHILDREN of `hole_board`, each on a vertical SLIDE joint so a
        # later set_joint_qpos either leaves it on the cavity floor
        # (slide 0 → hole SHORT) or drops it under the table (slide
        # _FILLER_PARKED_DISP → hole at full depth). A joint qpos
        # survives DataCollectionWrapper's state round-trip; a runtime
        # model.body_pos edit would not.
        for hi, hy in enumerate(hole_y):
            f = new_body(
                name=f"hole_filler_{hi}",
                pos=array_to_string([0.0, hy, self._FILLER_CENTER_Z]))
            # Explicit inertial — a body with a joint must have mass; the
            # merged arena doesn't necessarily run inertia-from-geom.
            f.append(ET.Element("inertial", attrib={
                "pos": "0 0 0", "mass": "0.03",
                "diaginertia": "7.6e-6 7.6e-6 2.6e-6"}))
            f.append(new_joint(
                name=f"hole_filler_{hi}_joint", type="slide", axis="0 0 1",
                pos="0 0 0", damping="2", range="-0.75 0.05", limited="true"))
            # Stubby cylinder, dark "cavity" colour so it reads as the
            # bottom of the hole rather than a foreign object.
            f.append(new_geom(
                name=f"hole_filler_{hi}_geom",
                type="cylinder",
                size=array_to_string([
                    self._HOLE_RADIUS - 0.0008, self._FILLER_HALF_Z]),
                pos="0 0 0",
                rgba=CAVITY_RGBA, group="1",
                friction="1.0 0.005 0.0001", solref="0.005 1",
            ))
            board.append(f)
        arena.worldbody.append(board)

        # ---- Peg stand (cylindrical wood holder, same wedge style) ----
        # On a FREE joint so its per-episode XY noise is carried in qpos
        # (survives DataCollectionWrapper); the peg is then placed at the
        # same qpos XY, so it always spawns seated inside the cup.
        stand = new_body(name="peg_stand",
                         pos=array_to_string([self._STAND_X, self._STAND_Y, table_z]))
        # Explicit inertial (free-joint body needs mass). A widish, low
        # wooden cup — heavy enough to sit put while the agent works the
        # peg, CG low so the peg resting on its rim can't tip it.
        stand.append(ET.Element("inertial", attrib={
            "pos": "0 0 0.03", "mass": "0.30",
            "diaginertia": "3.0e-4 3.0e-4 2.5e-4"}))
        stand.append(new_joint(name="peg_stand_joint", type="free", damping="1.0"))
        stand.append(new_geom(
            name="peg_stand_base",
            type="cylinder",
            size=array_to_string([
                self._STAND_OUTER_HALF,
                self._STAND_FLOOR_THICK / 2.0]),
            pos=array_to_string([0.0, 0.0, self._STAND_FLOOR_THICK / 2.0]),
            rgba=WOOD_DARK_RGBA, group="1",
            friction="0.9 0.05 0.001", solref="0.005 1",
        ))
        s_r_mid = (self._STAND_OUTER_HALF + self._STAND_INNER_HALF) / 2.0
        s_radial_half = (self._STAND_OUTER_HALF - self._STAND_INNER_HALF) / 2.0
        s_n_wedges = 24
        s_tang_half = s_r_mid * np.tan(np.pi / s_n_wedges) * 1.10
        s_wall_h_half = (self._STAND_HEIGHT - self._STAND_FLOOR_THICK) / 2.0
        s_wall_z      = self._STAND_FLOOR_THICK + s_wall_h_half
        for w in range(s_n_wedges):
            theta = 2.0 * np.pi * w / s_n_wedges
            wx = s_r_mid * np.cos(theta)
            wy = s_r_mid * np.sin(theta)
            stand.append(new_geom(
                name=f"peg_stand_wall_{w:02d}",
                type="box",
                size=array_to_string([
                    s_radial_half, s_tang_half, s_wall_h_half]),
                pos=array_to_string([wx, wy, s_wall_z]),
                euler=array_to_string([0.0, 0.0, theta]),
                rgba=WOOD_RGBA, group="1",
                friction="0.9 0.05 0.001", solref="0.005 1",
            ))
        arena.worldbody.append(stand)

        # ---- Custom task cameras ----
        # Both anchors sit at the workspace centre — midway between the
        # peg-stand and the row of holes — at roughly grasp height, so
        # the `targetbody` cameras stay framed regardless of layout.
        mid_x = 0.5 * (self._STAND_X + self._BOARD_X)

        def _anchor(name, pos):
            b = new_body(name=name, pos=array_to_string(pos))
            b.append(new_geom(
                name=f"{name}_geom", type="sphere", size=array_to_string([0.001]),
                rgba="0 0 0 0", group="2", conaffinity="0", contype="0"))
            arena.worldbody.append(b)

        # `pegview` — wide-ish side/front convenience camera.
        _anchor("pegview_anchor", [mid_x, 0.0, 0.90])
        arena.worldbody.append(ET.Element("camera", attrib={
            "name": "pegview",
            "pos": array_to_string([mid_x, 0.55, 1.04]),
            "mode": "targetbody",
            "target": "pegview_anchor",
        }))

        # `peg_focus_view` — the data-collection camera. Same kind of
        # over-the-robot-shoulder angle as `agentview` but pulled in on
        # the peg, the peg-stand and the row of holes, so the objects
        # AND the gripper's actions on them stay fully in frame.
        # Camera and anchor share y = 0 so the view direction lies in
        # the world x-z plane: the image's horizontal axis is then the
        # world y-axis, i.e. the table edge renders perfectly level
        # (no roll). Camera kept far enough back that all three holes
        # plus the cup fit comfortably.
        _anchor("peg_focus_anchor", [mid_x, 0.0, 0.94])
        arena.worldbody.append(ET.Element("camera", attrib={
            "name": "peg_focus_view",
            "pos": array_to_string([mid_x + 0.66, 0.0, 1.27]),
            "mode": "targetbody",
            "target": "peg_focus_anchor",
            "fovy": "50",
        }))

        # ---- Standard cross-task cameras (agentview / frontview /
        #      sideview / birdview) — identical poses across every
        #      pomdp task. The custom `pegview` above remains as a
        #      task-specific convenience camera. ----
        add_shared_cameras(arena)

    # ------------------------------------------------------------------
    # References
    # ------------------------------------------------------------------
    def _setup_references(self):
        super()._setup_references()

        self._board_body_id = self.sim.model.body_name2id("hole_board")
        self._stand_body_id = self.sim.model.body_name2id("peg_stand")
        self._peg_body_id = self.sim.model.body_name2id(self.peg.root_body)
        self._peg_bottom_site_id = self.sim.model.site_name2id(
            f"{self.peg.naming_prefix}bottom_site")
        self._peg_shaft_top_site_id = self.sim.model.site_name2id(
            f"{self.peg.naming_prefix}shaft_top_site")
        self._peg_top_site_id = self.sim.model.site_name2id(
            f"{self.peg.naming_prefix}top_site")

    def _setup_observables(self):
        return super()._setup_observables()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def _pin_scene(self, correct, stand_x, stand_y, table_z, peg_z):
        """Set the peg-stand free joint, the peg free joint and the
        three depth-filler slide joints to their canonical per-episode
        poses (zero velocity). ``correct`` is the deep hole's index:
        its filler is parked far below the table, the other two sit on
        their cavity floors (those holes SHORT). Called both to lay the
        scene out and to re-pin it after the settle so the
        DataCollectionWrapper-captured start state is exactly the
        resting configuration."""
        self.sim.data.set_joint_qpos(
            self._STAND_JOINT,
            np.array([stand_x, stand_y, table_z, 1.0, 0.0, 0.0, 0.0]))
        self.sim.data.set_joint_qvel(self._STAND_JOINT, np.zeros(6))
        self.sim.data.set_joint_qpos(
            self.peg.joints[0],
            np.array([stand_x, stand_y, peg_z, 1.0, 0.0, 0.0, 0.0]))
        self.sim.data.set_joint_qvel(self.peg.joints[0], np.zeros(6))
        for i in range(3):
            disp = self._FILLER_PARKED_DISP if i == correct else 0.0
            self.sim.data.set_joint_qpos(self._FILLER_JOINTS[i], np.array([disp]))
            self.sim.data.set_joint_qvel(self._FILLER_JOINTS[i], np.zeros(1))

    def _reset_internal(self):
        super()._reset_internal()

        table_z = 0.80

        # 1. Sample the hidden hole + the peg-stand XY noise. The board
        #    is static this task; the agent localises the peg-stand.
        #    The stand only ever spawns AT or BEHIND its nominal x (i.e.
        #    further from the robot's home eef, which sits ~12 cm in
        #    front of it) — never forward — so the peg and the cup can
        #    never overlap the gripper at episode start.
        #    (Under deterministic_reset — e.g. the reload inside
        #    DataCollectionWrapper — we use fixed values here; the
        #    wrapper then restores the captured qpos on top, and
        #    correct_hole_idx is re-derived from those filler positions.)
        if not self.deterministic_reset:
            correct  = int(self.rng.integers(0, 3))
            stand_dx = float(self.rng.uniform(-self._peg_pose_noise, 0.0))
            stand_dy = float(self.rng.uniform(-self._peg_pose_noise,
                                              self._peg_pose_noise))
        else:
            correct = 1
            stand_dx = stand_dy = 0.0

        stand_x = self._STAND_X + stand_dx
        stand_y = self._STAND_Y + stand_dy

        # 2. Lay out the scene via JOINTS only (survives DataCollection-
        #    Wrapper). The peg is placed at its EXACT resting pose: the
        #    wide band bottoms out on the cup rim, so ~78 of the 80 mm
        #    shaft sits inside the cup with the handle exposed for the
        #    gripper — no drop, no settling impulse, the stand always
        #    genuinely holds the peg, dead-centre and upright.
        # 0.3 mm gap above the rim so the band starts un-penetrated;
        # on the first sim step the peg settles gently onto the rim.
        peg_z = table_z + self._STAND_HEIGHT - self._PEG_BAND_BOTTOM_Z + 0.0003
        self._pin_scene(correct, stand_x, stand_y, table_z, peg_z)
        self.sim.forward()

        # 3. Short settle (robot controller reaches its reset pose, the
        #    band / cup-on-table contacts bed in), then RE-PIN the peg,
        #    stand and fillers — keeping the now-settled peg height — so
        #    every episode starts with the peg verifiably seated in the
        #    stand regardless of any transient contact during settle.
        for _ in range(60):
            self.sim.step()
        settled_peg_z = float(self.sim.data.get_joint_qpos(self.peg.joints[0])[2])
        self._pin_scene(correct, stand_x, stand_y, table_z, settled_peg_z)
        self.sim.forward()

        # 4. Reset phase machine + counters. peg_cleared_rim starts True
        # (the peg spawns seated in the stand, well above the hole-board
        # rim), so the FIRST descent into a hole counts as the first
        # attempt rather than being suppressed by the hysteresis gate.
        self.task_phase     = 0
        self.peg_in_hole    = np.zeros(3, dtype=bool)
        self.peg_was_in_hole = np.zeros(3, dtype=bool)
        self.peg_cleared_rim = np.ones(3, dtype=bool)
        self.attempt_count  = np.zeros(3, dtype=np.int32)
        self.failed         = False
        self.failure_reason = None

    # ------------------------------------------------------------------
    # Helpers + phase / reward / done
    # ------------------------------------------------------------------
    def reward(self, action=None):
        return 1.0 if self._check_success() else 0.0

    def _hole_world_xy(self, i):
        """Centre XY (world) of hole i (the hole-board is static)."""
        bx = self.sim.data.body_xpos[self._board_body_id]
        hole_y_local = [-self._HOLE_Y_OFFSET, 0.0, +self._HOLE_Y_OFFSET][i]
        return np.array([bx[0], bx[1] + hole_y_local])

    def _block_top_z(self):
        return float(self.sim.data.body_xpos[self._board_body_id][2]) + \
               self._BLOCK_HEIGHT

    def _peg_bottom_xyz(self):
        return self.sim.data.site_xpos[self._peg_bottom_site_id].copy()

    def _peg_top_xyz(self):
        return self.sim.data.site_xpos[self._peg_top_site_id].copy()

    def _peg_in_hole(self, i):
        """True iff the peg's bottom face is inside hole i past the
        entry threshold AND the peg is roughly aligned with the
        cavity (XY within tolerance)."""
        peg_b = self._peg_bottom_xyz()
        hole_xy = self._hole_world_xy(i)
        dxy = float(np.linalg.norm(peg_b[:2] - hole_xy))
        rim_z = self._block_top_z()
        return (dxy < self._XY_TOLERANCE) and (peg_b[2] < rim_z - self._ENTRY_DEPTH)

    def _peg_seated_in(self, i):
        """True iff the peg's SHAFT is fully inserted in hole i.

        The handle (radius 0.018 m) is wider than the cavity (radius
        0.014 m) so it physically can't enter — when the shaft seats
        on a hole's floor, the handle naturally rests on the rim.
        Detect that condition by checking the shaft bottom is at the
        floor of the requested hole (only the CORRECT hole has a
        deep-enough floor for this to occur)."""
        if not self._peg_in_hole(i):
            return False
        rim_z = self._block_top_z()
        floor_z = rim_z - self._CORRECT_DEPTH if i == self.correct_hole_idx \
            else rim_z - self._SHORT_DEPTH
        peg_b = self._peg_bottom_xyz()
        return abs(peg_b[2] - floor_z) <= self._SUCCESS_BOTTOM_TOL \
            and i == self.correct_hole_idx

    def _fail(self, reason):
        if self.failed:
            return
        self.failed = True
        self.failure_reason = reason
        print(f"[FAIL] {reason}")

    def _post_action(self, action):
        reward, done, info = super()._post_action(action)

        # Per-hole rising-edge attempt count, gated by "cleared the rim
        # since the last attempt". A bare rising edge of `peg_in_hole`
        # is too sensitive — when the agent jitters / glances the peg
        # past the entry threshold during transit between holes,
        # peg_in_hole[i] can flicker False->True and latch a re-try
        # failure even though the agent never really "left" and
        # "re-entered" the hole. We instead require the peg's bottom
        # to have come back at or above the rim (symmetric to the
        # entry rule `peg_b[2] < rim_z - ENTRY_DEPTH`) before a fresh
        # descent past the entry threshold counts as a new attempt.
        peg_b_z = float(self._peg_bottom_xyz()[2])
        rim_z = self._block_top_z()
        peg_above_rim = peg_b_z >= rim_z
        for i in range(3):
            self.peg_in_hole[i] = self._peg_in_hole(i)
            if peg_above_rim:
                self.peg_cleared_rim[i] = True
            if (self.peg_in_hole[i] and not self.peg_was_in_hole[i]
                    and self.peg_cleared_rim[i]):
                self.attempt_count[i] += 1
                self.peg_cleared_rim[i] = False
                kind = "CORRECT" if i == self.correct_hole_idx else "SHORT"
                print(f"[ATTEMPT] tried {_HOLE_NAMES[i]} ({kind}) hole "
                      f"(attempt_count={self.attempt_count[i]}).")
                if self.attempt_count[i] > 1:
                    self._fail(f"re-tried {_HOLE_NAMES[i]} hole "
                               f"after it had already been tried")
            self.peg_was_in_hole[i] = self.peg_in_hole[i]

        # Phase update
        if self.task_phase == 0 and self.attempt_count.sum() >= 1:
            self.task_phase = 1
        if self.task_phase < 2 and self._check_success():
            self.task_phase = 2
            print(f"Phase 2 complete: peg seated in {_HOLE_NAMES[self.correct_hole_idx]} "
                  f"(correct) hole. SUCCESS.")

        # Horizon failure: ran out of time without solving.
        if (done and not self._check_success() and not self.failed):
            self._fail("horizon reached without inserting in correct hole")

        if self.failed or self._check_success():
            done = True
            # Honour ignore_done: with it set (e.g. teleop, which keeps
            # stepping a few frames after success to "hold" the pose),
            # don't latch self.done — that would make the next step()
            # raise "executing action in terminated episode".
            if not self.ignore_done:
                self.done = True

        info = dict(info) if info is not None else {}
        info.update(self.task_info())
        return reward, done, info

    def _check_success(self):
        if self.attempt_count is None:
            return False
        return bool(self._peg_seated_in(self.correct_hole_idx))

    def _check_failure(self):
        return bool(self.failed)

    def is_done(self):
        return self._check_success() or self._check_failure()

    def task_info(self):
        if self.attempt_count is None:
            ac = np.zeros(3, dtype=np.int32)
            pin = np.zeros(3, dtype=np.int8)
        else:
            ac = self.attempt_count.copy()
            pin = self.peg_in_hole.astype(np.int8).copy()
        return {
            "correct_hole_idx": int(self.correct_hole_idx),
            "attempt_count":    ac,
            "peg_in_hole":      pin,
            "task_phase":       int(self.task_phase),
            "failed":           bool(self.failed),
            "failure_reason":   self.failure_reason if self.failure_reason else "",
        }
