"""
ButtonLightbulb: A partial-observability benchmark task for MemoryDP.

N buttons and N lightbulbs are placed on a table. A random bijective mapping
from buttons to bulbs is generated each episode (and hidden from the robot).
Pressing button i TOGGLES the bulb secretly connected to it.

The goal: make exactly the target bulb lit, all other bulbs off.

To succeed, the robot must:
  1. Press buttons one by one, observing which bulb changes state each time.
  2. Remember which button connects to which bulb (hidden mapping).
  3. Once the target button is found, turn off any non-target bulbs
     that were accidentally lit during exploration by pressing those buttons again (toggle off).

Memory challenge: the robot should remember which buttons it already pressed
and what each one connects to. Re-pressing a known wrong button wastes a step
and signals a failure of working memory.

Arena layout (n=4, viewed from above, robot sits at +x side):

    +--------------------------------------------------------+
    | [btn_0]  [btn_1]  [btn_2]  [btn_3]   ← far side (-x)  |
    |                                                        |
    | [bulb_0] [bulb_1] [bulb_2] [bulb_3]  ← near robot (+x)|
    +--------------------------------------------------------+

    Robot reaches forward (-x direction) to press buttons.
    Bulbs are on the near side so the human operator can see them.

Partial observability: the button→bulb mapping is randomized and hidden.
Observable signals: which bulbs are currently lit, target bulb index.
"""
import xml.etree.ElementTree as ET

import numpy as np
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from memory_manip_bench.arena import MemoryManipTableArena
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import (
    array_to_string,
    new_body,
    new_geom,
    new_joint,
    new_site,
)
from robosuite.utils.observables import Observable, sensor
from memory_manip_bench.envs._shared_cameras import add_shared_cameras


class ButtonLightbulbVision(ManipulationEnv):
    """
    Press N buttons to toggle N lightbulbs via a hidden random mapping.

    Each episode a random permutation assigns each button to exactly one
    bulb. The robot must discover the correct button for the target bulb
    through trial-and-error, then restore all other bulbs to off.

    Success condition (default, require_exclusive=True):
        target bulb ON  AND  all other bulbs OFF.

    If require_exclusive=False:
        only the target bulb needs to be ON (easier variant).

    Args:
        robots (str or list of str): Robot specification.
        n_buttons (int): Number of buttons (= number of bulbs).
        button_spacing (float): Center-to-center spacing between buttons (m).
        button_x_offset (float): X offset of button row from table center (m).
        bulb_x_offset (float): X offset of bulb row from table center (m).
        button_press_threshold (float): Joint depression depth (m) to count as pressed.
        require_exclusive (bool): If True, all non-target bulbs must be OFF
            for success. If False, only target bulb needs to be ON.
        table_full_size (3-tuple): Full table dimensions (L, W, H).
        table_friction (3-tuple): Table friction coefficients.
        **kwargs: Additional ManipulationEnv arguments.
    """

    # Colors for bulbs.
    # The lit/unlit values are stored as full RGBA but we ALSO write to
    # geom_emission via _update_bulb_visuals so the lit bulb really glows
    # (not just changes color). Tungsten-warm whites picked to read well
    # against the gray plaster table.
    # Glass-envelope appearance is driven by MJCF materials registered in
    # the arena's <asset> block (see _load_model). Materials carry their
    # own rgba + emission, so we MUST NOT also set geom_rgba on the
    # envelope — explicit geom_rgba overrides the material. Material swap
    # alone changes the look. We additionally fade a "halo" sphere in/out
    # so the lit state is unmistakable even on renderers that under-bake
    # material emission (e.g. some EGL drivers).
    # Both materials use alpha=1.0 so the bulb is a solid opaque object
    # whether it is lit or unlit — its silhouette stays the same size and
    # shape; only its color and brightness change.
    _BULB_LIT_EMISSION   = 6.0
    _BULB_UNLIT_EMISSION = 0.0
    _BULB_LIT_GLASS_RGBA   = (1.00, 0.95, 0.05, 1.00)   # saturated yellow
    _BULB_UNLIT_GLASS_RGBA = (0.93, 0.93, 0.90, 1.00)   # opaque frosted white
    # Halo only barely overflows the envelope so the bulb does NOT appear
    # to "grow" when it lights up — it just gains a faint yellow glow.
    _HALO_LIT_RGBA   = np.array([1.00, 0.85, 0.05, 0.55])  # subtle yellow rim
    _HALO_UNLIT_RGBA = np.array([1.00, 0.85, 0.05, 0.02])  # ~invisible, but compiled in

    _SOCKET_BRASS_RGBA  = np.array([0.78, 0.62, 0.22, 1.0])    # brass threads
    _SOCKET_INSUL_RGBA  = np.array([0.10, 0.10, 0.10, 1.0])    # black insulator
    _SOCKET_TIP_RGBA    = np.array([0.80, 0.80, 0.80, 1.0])    # solder tip
    # Physical bulb-holder base sitting on the table.
    _BASE_TARGET_RGBA   = np.array([0.85, 0.10, 0.10, 1.0])    # red socket = target
    _BASE_NONTARGET_RGBA = np.array([0.18, 0.18, 0.20, 1.0])   # dark fixture
    _BASE_RIM_RGBA      = np.array([0.45, 0.45, 0.48, 1.0])    # metal trim ring
    # Kept for back-compat with anything that referenced the old name.
    _IND_TARGET_RGBA    = _BASE_TARGET_RGBA
    _IND_NONTARGET_RGBA = _BASE_NONTARGET_RGBA

    def __init__(
        self,
        robots,
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        base_types="default",
        initialization_noise="default",
        n_buttons=3,
        button_spacing=0.18,
        button_x_offset=-0.10,
        bulb_x_offset=0.18,
        button_press_threshold=0.005,
        require_exclusive=True,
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
        horizon=1000,
        ignore_done=False,
        hard_reset=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mjviewer",
        renderer_config=None,
        seed=None,
        reward_shaping=False,
    ):
        assert n_buttons >= 2, "n_buttons must be at least 2"

        if controller_configs is None:
            robot_name = robots if isinstance(robots, str) else robots[0]
            controller_configs = load_composite_controller_config(robot=robot_name)
        if isinstance(controller_configs, dict) and "body_parts" in controller_configs:
            for arm_cfg in controller_configs["body_parts"].get("arms", {}).values():
                arm_cfg["type"] = "OSC_POSE"
                arm_cfg["input_type"] = "delta"

        self.n_buttons = n_buttons
        self.button_spacing = button_spacing
        self.button_x_offset = button_x_offset
        self.bulb_x_offset = bulb_x_offset
        self.button_press_threshold = button_press_threshold
        self.require_exclusive = require_exclusive

        self.table_full_size = table_full_size
        self.table_friction = table_friction
        self.table_offset = np.array((0, 0, 0.8))

        self.use_object_obs = use_object_obs

        # Geometry constants
        self._housing_radius = 0.038
        self._housing_height = 0.010
        self._btn_radius     = 0.033
        self._btn_cap_height = 0.008
        self._btn_dome_r     = 0.035
        # Realistic A19-ish bulb proportions (scaled down ~40%).
        # All dimensions below are MuJoCo "size" half-extents.
        self._bulb_envelope_r   = 0.024   # widest radius of the glass envelope
        self._bulb_envelope_rz  = 0.028   # vertical semi-axis (squat ellipsoid)
        self._bulb_neck_r       = 0.012   # narrow neck below the envelope
        self._bulb_neck_h       = 0.004
        self._bulb_socket_r     = 0.013   # brass screw base radius
        self._bulb_thread_h     = 0.004   # half-height of a single thread cylinder
        self._bulb_n_threads    = 3
        self._bulb_insul_h      = 0.003
        self._bulb_tip_h        = 0.0025
        # Physical socket / holder dimensions.
        self._base_outer_r      = 0.022   # outer cylinder of the holder
        self._base_h            = 0.010   # half-height of the main pedestal
        self._base_rim_r        = 0.024
        self._base_rim_h        = 0.0015  # thin trim ring sitting on top
        self._base_cap_r        = 0.018
        self._base_cap_h        = 0.004   # collar that grips the screw-base
        # Halo just barely overflows the envelope (≈3 mm bloom). Larger
        # values make the lit bulb visually grow, which looks unphysical.
        self._halo_r            = 0.027

        # Internal state — reset in _reset_internal
        self.mapping = list(range(n_buttons))   # mapping[i] = bulb index
        self.target_bulb_idx = 0
        self.bulb_states = [False] * n_buttons  # True = lit
        self._button_prev_pressed = [False] * n_buttons
        self._button_armed = [True] * n_buttons  # must release (spring relax) before next trigger
        self._bulb_toggle_counts = [0] * n_buttons  # how many times each bulb was toggled
        self._button_release_threshold = -self.button_press_threshold * 0.3  # near rest position
        self._memory_failure_latched = False   # latched when a clear memory failure is detected
        self._is_success = False
        self._is_done = False

        # Cached positions (world coords), filled in _reset_internal
        self._button_positions = []   # list of np.array([x, y, z])
        self._bulb_positions = []     # list of np.array([x, y, z])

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
        """Load arena, N spring-loaded buttons, N visual lightbulbs."""
        super()._load_model()

        xpos = self.robots[0].robot_model.base_xpos_offset["table"](
            self.table_full_size[0]
        )
        self.robots[0].robot_model.set_base_xpos(xpos)

        mujoco_arena = MemoryManipTableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0, 0, 0])

        # Standard cross-task cameras (agentview / frontview /
        # sideview / birdview) — identical poses across every pomdp
        # task.
        add_shared_cameras(mujoco_arena)

        # Compute row center positions (table surface z)
        table_surface_z = self.table_offset[2] + self.table_full_size[2] / 2.0
        total_width = (self.n_buttons - 1) * self.button_spacing
        y_start = -total_width / 2.0

        self._button_positions = []
        self._bulb_positions = []

        for i in range(self.n_buttons):
            y = self.table_offset[1] + y_start + i * self.button_spacing

            btn_center = np.array([
                self.table_offset[0] + self.button_x_offset, y, table_surface_z
            ])
            bulb_center = np.array([
                self.table_offset[0] + self.bulb_x_offset, y, table_surface_z
            ])
            self._button_positions.append(btn_center)
            self._bulb_positions.append(bulb_center)

            self._add_single_button(mujoco_arena, i, btn_center)
            self._add_single_bulb(mujoco_arena, i, bulb_center)

        # Register the two bulb-envelope materials in the arena's <asset>
        # block. `emission` makes the lit material self-illuminate.
        # IMPORTANT: the geom must NOT have an explicit rgba override —
        # explicit rgba on a geom suppresses the material's color AND its
        # emission. We therefore omit rgba on the envelope geom (only set
        # `material="..."`) and never write geom_rgba on it at runtime.
        asset_root = mujoco_arena.asset
        lr, lg, lb, la = self._BULB_LIT_GLASS_RGBA
        ur, ug, ub, ua = self._BULB_UNLIT_GLASS_RGBA
        asset_root.append(ET.fromstring(
            f'<material name="bulb_lit_mat" '
            f'rgba="{lr:.3f} {lg:.3f} {lb:.3f} {la:.3f}" '
            f'emission="{self._BULB_LIT_EMISSION:.2f}" '
            f'specular="0.3" shininess="0.5"/>'
        ))
        asset_root.append(ET.fromstring(
            f'<material name="bulb_unlit_mat" '
            f'rgba="{ur:.3f} {ug:.3f} {ub:.3f} {ua:.3f}" '
            f'emission="0.0" specular="0.7" shininess="0.85"/>'
        ))

        # No movable MuJoCo objects needed (buttons and bulbs live in arena)
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[],
        )

    def _add_single_button(self, arena, idx, center):
        """Add one spring-loaded "industrial pushbutton" at `center`.

        Visual look (modeled after a flush momentary pushbutton):

            ┌─────────────────┐
            │  blue cap top   │  ← colored cap (the part you actually press)
            ├─────────────────┤
            │ brushed bezel   │  ← polished metal ring around the cap
            ├─────────────────┤
            │ black housing   │  ← squat dark cylinder mounted on table
            └─────────────────┘

        Physics is unchanged (slide joint + stiff spring + same press
        threshold), so the existing rising-edge detection in
        `_post_action` and the teleop press feel both keep working.
        """
        hr = 0.040          # cap top lateral radius
        bezel_r = hr + 0.005  # polished bezel slightly wider than the cap
        cap_hh = 0.005      # half-height of the colored cap top
        bezel_hh = 0.0035   # half-height of the metal bezel
        hh = 0.014          # housing half-height (taller, more pro look)

        # --- Static housing (dark cylinder mounted to the table) ---
        # Housing + bezel must be COLLIDABLE so the gripper cannot drop
        # past the button's outer rim. Without this the cap (a small disk)
        # was the only solid surface around the press zone, and a finger
        # tracking sideways off the cap would pass straight through the
        # housing into the table. Cap-housing self-collision (the cap
        # geom ranges deeper than the housing top once depressed) is
        # excluded explicitly via arena.contact below.
        housing = new_body(name=f"button_{idx}_housing", pos=array_to_string(center))
        housing.append(new_geom(
            name=f"button_{idx}_housing_geom", type="cylinder",
            size=array_to_string([bezel_r + 0.002, hh]),
            pos=array_to_string([0, 0, hh]),
            rgba="0.18 0.18 0.20 1", group="1",
        ))
        # Polished brushed-metal bezel (ring around the cap)
        housing.append(new_geom(
            name=f"button_{idx}_bezel", type="cylinder",
            size=array_to_string([bezel_r, bezel_hh]),
            pos=array_to_string([0, 0, 2 * hh + bezel_hh]),
            rgba="0.78 0.78 0.82 1", group="1",
        ))
        arena.worldbody.append(housing)
        arena.contact.append(ET.fromstring(
            f'<exclude body1="button_{idx}_cap" body2="button_{idx}_housing"/>'
        ))

        # --- Movable cap: short colored cylinder (flush, not domed) ---
        # cap rest position: top face just above the bezel
        cap_rest_z = 2 * hh + 2 * bezel_hh + cap_hh
        cap = new_body(
            name=f"button_{idx}_cap",
            pos=array_to_string(center + np.array([0, 0, cap_rest_z])),
        )
        cap.append(ET.Element("inertial", attrib={
            "pos": "0 0 0", "mass": "0.08",
            "diaginertia": "1e-5 1e-5 1e-5",
        }))
        # Stiff spring with tight range: prevents over-depression (穿模)
        cap.append(new_joint(
            name=f"button_{idx}_joint",
            type="slide", axis="0 0 1",
            stiffness="800", damping="30",
            limited="true",
            range=array_to_string([-(self.button_press_threshold + 0.003), 0.001]),
        ))
        # Recessed colored cap face — saturated industrial blue
        cap.append(new_geom(
            name=f"button_{idx}_dome", type="cylinder",
            size=array_to_string([hr, cap_hh]),
            pos="0 0 0",
            rgba="0.10 0.40 0.85 1", group="1",
            density="600", friction="0.5 0.005 0.0001",
        ))
        # Slim darker "lip" just under the colored face for visual depth.
        cap.append(new_geom(
            name=f"button_{idx}_base", type="cylinder",
            size=array_to_string([hr - 0.002, 0.0015]),
            pos=array_to_string([0, 0, -cap_hh - 0.0015]),
            rgba="0.05 0.20 0.45 1", group="1",
            conaffinity="0", contype="0",
        ))
        # Site at top face center (used by observations + gripper-distance sensors)
        cap.append(new_site(
            name=f"button_{idx}_top_site",
            pos=array_to_string([0, 0, cap_hh]),
            size="0.002", rgba="0 0 0 0",
        ))
        arena.worldbody.append(cap)

    def _add_single_bulb(self, arena, idx, center):
        """Add one static lightbulb visual at `center` (table surface level).

        Layout (bottom -> top):

            [ glass envelope (squat ellipsoid) + halo sphere ]  <- "bulb_{i}_sphere"
                          ⬡                                     (material swap on lit/unlit)
            [ glass neck                                     ]
            [ black insulator collar                         ]
            [ brass thread cylinders (×N)                    ]
            [ solder tip cylinder                            ]
            [ socket cap collar  (grips the screw-base)      ]
            [ small metal trim ring                          ]
            [ pedestal cylinder (red if target, gray else)   ]  <- "bulb_{i}_indicator"
            ===================== table =====================

        All geoms are visual-only (group=1, conaffinity=0, contype=0) so
        the gripper passes straight through them. The pedestal is named
        "bulb_{i}_indicator" so the existing geom-id lookup still works
        and `_update_indicator_visuals()` repaints it red on the target.
        """
        envR = self._bulb_envelope_r
        envZ = self._bulb_envelope_rz
        neckR = self._bulb_neck_r
        neckH = self._bulb_neck_h
        sockR = self._bulb_socket_r
        thrH  = self._bulb_thread_h
        nThr  = self._bulb_n_threads
        insH  = self._bulb_insul_h
        tipH  = self._bulb_tip_h
        baseR = self._base_outer_r
        baseH = self._base_h
        rimR  = self._base_rim_r
        rimH  = self._base_rim_h
        capR  = self._base_cap_r
        capH  = self._base_cap_h
        haloR = self._halo_r

        bulb_body = new_body(
            name=f"bulb_{idx}_body",
            pos=array_to_string(center),
        )

        # 1. Pedestal (the small physical bulb-holder). Painted red when
        #    this is the target bulb (set in _update_indicator_visuals).
        z = baseH
        bulb_body.append(new_geom(
            name=f"bulb_{idx}_indicator", type="cylinder",
            size=array_to_string([baseR, baseH]),
            pos=array_to_string([0, 0, z]),
            rgba=array_to_string([*self._BASE_NONTARGET_RGBA]),
            group="1", conaffinity="0", contype="0",
        ))
        z += baseH

        # 2. Trim ring (thin metal collar on top of the pedestal)
        z += rimH
        bulb_body.append(new_geom(
            name=f"bulb_{idx}_base_rim", type="cylinder",
            size=array_to_string([rimR, rimH]),
            pos=array_to_string([0, 0, z]),
            rgba=array_to_string([*self._BASE_RIM_RGBA]),
            group="1", conaffinity="0", contype="0",
        ))
        z += rimH

        # 3. Socket cap — narrow dark collar that "grips" the screw-base.
        z += capH
        bulb_body.append(new_geom(
            name=f"bulb_{idx}_base_cap", type="cylinder",
            size=array_to_string([capR, capH]),
            pos=array_to_string([0, 0, z]),
            rgba=array_to_string([*self._SOCKET_INSUL_RGBA]),
            group="1", conaffinity="0", contype="0",
        ))
        z += capH

        # 4. Solder tip (bright cylinder at bottom of the screw-base).
        z += tipH
        bulb_body.append(new_geom(
            name=f"bulb_{idx}_tip", type="cylinder",
            size=array_to_string([0.45 * sockR, tipH]),
            pos=array_to_string([0, 0, z]),
            rgba=array_to_string([*self._SOCKET_TIP_RGBA]),
            group="1", conaffinity="0", contype="0",
        ))
        z += tipH

        # 5. Black insulator collar
        z += insH
        bulb_body.append(new_geom(
            name=f"bulb_{idx}_insul", type="cylinder",
            size=array_to_string([0.85 * sockR, insH]),
            pos=array_to_string([0, 0, z]),
            rgba=array_to_string([*self._SOCKET_INSUL_RGBA]),
            group="1", conaffinity="0", contype="0",
        ))
        z += insH

        # 6. Brass thread tower — N short cylinders (alternating radius).
        for t in range(nThr):
            r = sockR * (1.0 - 0.06 * (t % 2))
            z += thrH
            bulb_body.append(new_geom(
                name=f"bulb_{idx}_thread_{t}", type="cylinder",
                size=array_to_string([r, thrH]),
                pos=array_to_string([0, 0, z]),
                rgba=array_to_string([*self._SOCKET_BRASS_RGBA]),
                group="1", conaffinity="0", contype="0",
            ))
            z += thrH

        # 7. Glass neck. Uses the unlit material so it picks up some glow
        #    when the bulb is on (we do NOT swap the neck's material; this
        #    is intentional — only the envelope is the bright source).
        z += neckH
        neck = new_geom(
            name=f"bulb_{idx}_neck", type="cylinder",
            size=array_to_string([neckR, neckH]),
            pos=array_to_string([0, 0, z]),
            group="1", conaffinity="0", contype="0",
        )
        neck.set("material", "bulb_unlit_mat")
        bulb_body.append(neck)
        z += neckH

        # 8. Glass envelope — the actual "bulb". Material-driven; NO rgba
        #    override here so the material's emission can take effect.
        z_envelope_center = z + envZ
        envelope = new_geom(
            name=f"bulb_{idx}_sphere", type="ellipsoid",
            size=array_to_string([envR, envR, envZ]),
            pos=array_to_string([0, 0, z_envelope_center]),
            group="1", conaffinity="0", contype="0",
        )
        envelope.set("material", "bulb_unlit_mat")
        bulb_body.append(envelope)

        # 9. Halo sphere — slightly larger sphere whose alpha is 0 by
        #    default and ramps up to translucent yellow when the bulb is
        #    lit. This guarantees a visible glow even on backends where
        #    material emission is under-rendered.
        bulb_body.append(new_geom(
            name=f"bulb_{idx}_halo", type="sphere",
            size=array_to_string([haloR]),
            pos=array_to_string([0, 0, z_envelope_center]),
            rgba=array_to_string([*self._HALO_UNLIT_RGBA]),
            group="1", conaffinity="0", contype="0",
        ))

        # Site for observations (apex of the envelope)
        bulb_body.append(new_site(
            name=f"bulb_{idx}_site",
            pos=array_to_string([0, 0, z_envelope_center + envZ]),
            size="0.002", rgba="0 0 0 0",
        ))

        arena.worldbody.append(bulb_body)

    # ------------------------------------------------------------------
    # References & observables
    # ------------------------------------------------------------------

    def _setup_references(self):
        """Cache joint IDs for buttons and geom IDs for bulb spheres/indicators."""
        super()._setup_references()

        self._button_joint_ids = [
            self.sim.model.joint_name2id(f"button_{i}_joint")
            for i in range(self.n_buttons)
        ]
        self._button_body_ids = [
            self.sim.model.body_name2id(f"button_{i}_cap")
            for i in range(self.n_buttons)
        ]
        self._eef_site_id = list(self.robots[0].eef_site_id.values())[0]
        self._bulb_sphere_geom_ids = [
            self.sim.model.geom_name2id(f"bulb_{i}_sphere")
            for i in range(self.n_buttons)
        ]
        # All three socket geoms (pedestal, trim ring, cap collar) are
        # recolored together so the entire target base reads as a single
        # red fixture instead of a red bottom + dark top.
        self._bulb_indicator_geom_ids = [
            [
                self.sim.model.geom_name2id(f"bulb_{i}_indicator"),
                self.sim.model.geom_name2id(f"bulb_{i}_base_rim"),
                self.sim.model.geom_name2id(f"bulb_{i}_base_cap"),
            ]
            for i in range(self.n_buttons)
        ]
        self._bulb_site_ids = [
            self.sim.model.site_name2id(f"bulb_{i}_site")
            for i in range(self.n_buttons)
        ]
        self._button_site_ids = [
            self.sim.model.site_name2id(f"button_{i}_top_site")
            for i in range(self.n_buttons)
        ]
        # Material IDs for swapping bulb envelope appearance.
        try:
            import mujoco
            self._bulb_lit_matid = mujoco.mj_name2id(
                self.sim.model._model, mujoco.mjtObj.mjOBJ_MATERIAL, "bulb_lit_mat")
            self._bulb_unlit_matid = mujoco.mj_name2id(
                self.sim.model._model, mujoco.mjtObj.mjOBJ_MATERIAL, "bulb_unlit_mat")
        except Exception:
            self._bulb_lit_matid = -1
            self._bulb_unlit_matid = -1
        # Halo geoms — independent of material emission, used as a robust
        # visual "the bulb is on" cue.
        self._bulb_halo_geom_ids = [
            self.sim.model.geom_name2id(f"bulb_{i}_halo")
            for i in range(self.n_buttons)
        ]

    def _setup_observables(self):
        """
        Observable:
            - button_positions: all N button top-site positions (N×3 flattened).
            - bulb_positions: all N bulb site positions (N×3 flattened).
            - bulb_states: binary array (N,) — which bulbs are currently lit.
            - target_bulb_idx: index of the goal bulb (scalar).
            - gripper_to_button_{i}: per-button gripper distance.

        NOT observable:
            - mapping (button i → bulb j) — the hidden state each episode.
        """
        observables = super()._setup_observables()

        if self.use_object_obs:
            modality = "object"

            @sensor(modality=modality)
            def button_positions(obs_cache):
                return np.array([
                    self.sim.data.site_xpos[sid].copy()
                    for sid in self._button_site_ids
                ]).flatten()

            @sensor(modality=modality)
            def bulb_positions(obs_cache):
                return np.array([
                    self.sim.data.site_xpos[sid].copy()
                    for sid in self._bulb_site_ids
                ]).flatten()

            @sensor(modality=modality)
            def bulb_states(obs_cache):
                return np.array(self.bulb_states, dtype=np.float64)

            @sensor(modality=modality)
            def target_bulb_idx(obs_cache):
                return np.array([self.target_bulb_idx], dtype=np.float64)

            sensors = [button_positions, bulb_positions, bulb_states, target_bulb_idx]
            names = ["button_positions", "bulb_positions", "bulb_states", "target_bulb_idx"]

            # Per-button gripper-distance sensors
            arm_prefixes = self._get_arm_prefixes(self.robots[0], include_robot_name=False)
            full_prefixes = self._get_arm_prefixes(self.robots[0])
            for i in range(self.n_buttons):
                btn_key = f"button_{i}_pos"

                @sensor(modality=modality)
                def _btn_pos(obs_cache, _i=i):
                    return self.sim.data.site_xpos[self._button_site_ids[_i]].copy()

                _btn_pos.__name__ = btn_key
                sensors.append(_btn_pos)

                for arm_pf, full_pf in zip(arm_prefixes, full_prefixes):
                    sensors.append(
                        self._get_obj_eef_sensor(
                            full_pf, btn_key,
                            f"{arm_pf}gripper_to_button_{i}",
                            modality,
                        )
                    )

            names = [s.__name__ for s in sensors]
            for name, s in zip(names, sensors):
                observables[name] = Observable(
                    name=name,
                    sensor=s,
                    sampling_rate=self.control_freq,
                )

        return observables

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def _reset_internal(self):
        """
        Randomize the button→bulb mapping and target bulb.
        Reset all bulb states to OFF, update visual colors.
        """
        super()._reset_internal()

        # ep_meta lets dataset replay restore the exact button→bulb mapping
        # and target chosen at collection time. When absent (standalone
        # rollouts, or demos collected before ep_meta was wired up), fall
        # back to fresh randomization so the env still works.
        meta = getattr(self, "_ep_meta", None) or {}
        meta_mapping = meta.get("mapping")
        meta_target = meta.get("target_bulb_idx")

        if meta_mapping is not None:
            assert len(meta_mapping) == self.n_buttons, (
                f"ep_meta.mapping length {len(meta_mapping)} != n_buttons {self.n_buttons}")
            self.mapping = [int(x) for x in meta_mapping]
        else:
            self.mapping = list(self.rng.permutation(self.n_buttons))

        if meta_target is not None:
            assert 0 <= int(meta_target) < self.n_buttons
            self.target_bulb_idx = int(meta_target)
        else:
            self.target_bulb_idx = int(self.rng.integers(self.n_buttons))

        # Reset state
        self.bulb_states = [False] * self.n_buttons
        self._button_prev_pressed = [False] * self.n_buttons
        self._button_armed = [True] * self.n_buttons
        self._bulb_toggle_counts = [0] * self.n_buttons
        self._memory_failure_latched = False
        self._is_success = False
        self._is_done = False

        # Update visuals
        self._update_bulb_visuals()
        self._update_indicator_visuals()

    # ------------------------------------------------------------------
    # Action hooks
    # ------------------------------------------------------------------

    def _pre_action(self, action, policy_step=False):
        """Zero out rotation so gripper stays perpendicular to table."""
        action = np.array(action, dtype=np.float64)
        action[3:6] = 0.0
        return super()._pre_action(action, policy_step)

    def reward(self, action=None):
        return 0.0

    def _post_action(self, policy_step):
        ret = super()._post_action(policy_step)
        self._apply_button_press_edges()
        return ret

    def _apply_button_press_edges(self):
        # WHY: this loop is invoked from both _post_action (action-stepped
        # rollout) AND _get_observations (state-replay during dataset
        # post-processing). State replay restores sim qpos but never calls
        # _post_action, so without this hook the bulbs would stay off
        # forever in rendered datasets. Idempotent within a single step:
        # _button_prev_pressed tracks the last-observed press state, so
        # a second call after _post_action sees no edges.
        if not hasattr(self, "_button_joint_ids"):
            return
        changed = False
        for i in range(self.n_buttons):
            joint_pos = self.sim.data.qpos[self._button_joint_ids[i]]
            currently_pressed = joint_pos < -self.button_press_threshold

            if not self._button_armed[i]:
                # Button was fired — wait for spring to relax before re-arming
                if joint_pos >= self._button_release_threshold:
                    self._button_armed[i] = True

            if self._button_armed[i] and currently_pressed and not self._button_prev_pressed[i]:
                # Armed + rising edge → fire
                bulb_idx = self.mapping[i]
                self.bulb_states[bulb_idx] = not self.bulb_states[bulb_idx]
                self._bulb_toggle_counts[bulb_idx] += 1
                self._button_armed[i] = False  # disarm until spring relaxes
                changed = True

            self._button_prev_pressed[i] = currently_pressed

        if changed:
            self._update_bulb_visuals()

    def _get_observations(self, force_update=False):
        self._apply_button_press_edges()
        return super()._get_observations(force_update=force_update)

    # ------------------------------------------------------------------
    # Visual updates
    # ------------------------------------------------------------------

    def _update_bulb_visuals(self):
        """Toggle each bulb's envelope material AND its halo sphere.

        Two independent visual signals are flipped so the bulb visibly
        changes regardless of which one the renderer honours best:

          - The envelope's MATERIAL is swapped between bulb_lit_mat and
            bulb_unlit_mat. The lit material carries `emission` in MJCF,
            so it self-illuminates. We must NOT also write geom_rgba on
            the envelope — explicit rgba on a geom suppresses both the
            material color AND its emission (MuJoCo doc).
          - The halo SPHERE's rgba alpha ramps from 0 (off) to a
            translucent yellow (on), giving an unambiguous bloom around
            the lit bulb.
        """
        for j in range(self.n_buttons):
            lit = self.bulb_states[j]

            if self._bulb_lit_matid >= 0 and self._bulb_unlit_matid >= 0:
                self.sim.model.geom_matid[self._bulb_sphere_geom_ids[j]] = (
                    self._bulb_lit_matid if lit else self._bulb_unlit_matid)

            self.sim.model.geom_rgba[self._bulb_halo_geom_ids[j]] = (
                self._HALO_LIT_RGBA if lit else self._HALO_UNLIT_RGBA)

    def _update_indicator_visuals(self):
        """Repaint the entire holder fixture (pedestal + rim + cap collar).

        For the target bulb all three geoms become saturated red so the
        whole base reads as one unambiguous red socket. Non-target bases
        get the dark fixture color top-to-bottom.
        """
        for j in range(self.n_buttons):
            is_target = (j == self.target_bulb_idx)
            rgba = self._BASE_TARGET_RGBA if is_target else self._BASE_NONTARGET_RGBA
            for gid in self._bulb_indicator_geom_ids[j]:
                self.sim.model.geom_rgba[gid] = rgba

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def visualize(self, vis_settings):
        """Visualize gripper proximity to nearest button."""
        super().visualize(vis_settings=vis_settings)

        if vis_settings["grippers"]:
            nearest = self._nearest_button_idx()
            if nearest is not None:
                self._visualize_gripper_to_target(
                    gripper=self.robots[0].gripper,
                    target=f"button_{nearest}_cap",
                    target_type="body",
                )

    # ------------------------------------------------------------------
    # Success / done
    # ------------------------------------------------------------------

    def _check_success(self):
        """
        Checks if the task was completed perfectly under EXHAUSTIVE EXPLORATION rules.
        Success ONLY happens if:
          1. ALL buttons have been pressed at least once.
          2. The target bulb is ON.
          3. All other bulbs are OFF.
          4. NO memory failures have occurred.
        """
        self.target_bulb_lit = self.bulb_states[self.target_bulb_idx]

        # NEW: Check if every single bulb has been toggled at least once
        self.all_explored = all(count >= 1 for count in self._bulb_toggle_counts)

        if self.require_exclusive:
            self.all_others_off = all(
                not state for j, state in enumerate(self.bulb_states)
                if j != self.target_bulb_idx
            )
        else:
            self.all_others_off = True

        # Ensure no failure has occurred before declaring success
        has_failed = self._check_failure()

        self._is_success = (not has_failed) and self.target_bulb_lit and self.all_others_off and self.all_explored
        return self._is_success

    def _check_failure(self):
        """
        Explicit failure conditions for the task (Memory Failure).
        Returns True if the user/policy makes an irreversible memory mistake.
        """
        self.memory_failure = False
        
        for j in range(self.n_buttons):
            if j == self.target_bulb_idx:
                # FAILURE 1: Target turned off after being lit (pressed goal button twice)
                if self._bulb_toggle_counts[j] >= 2:   
                    self.memory_failure = True
                    break
            else:
                # FAILURE 2: Non-target toggled too many times (on -> off -> on again)
                # (1=explored, 2=turned off correctly, 3=forgot and pressed again)
                if self._bulb_toggle_counts[j] >= 3:   
                    self.memory_failure = True
                    break
                    
        self._is_failure = self.memory_failure
        return self._is_failure

    def is_done(self):
        """
        Episode should terminate if the task succeeds OR fails.
        Robosuite automatically calls this inside env.step() to return the `done` flag.
        """
        success = self._check_success()
        failure = self._check_failure()
        
        self._is_done = success or failure
        return self._is_done

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _nearest_button_idx(self):
        """Return the index of the button nearest to the gripper."""
        gripper_pos = self.sim.data.site_xpos[self._eef_site_id]
        dists = [
            np.linalg.norm(
                gripper_pos - self.sim.data.site_xpos[self._button_site_ids[i]]
            )
            for i in range(self.n_buttons)
        ]
        return int(np.argmin(dists))