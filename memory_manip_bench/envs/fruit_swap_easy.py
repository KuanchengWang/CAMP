"""
Fruit-Swap (easy) — three-patch buffer swap, GREEN is always the buffer.

This is a strictly easier sibling of `FruitSwapVision`. The geometry,
objects, and 3-phase protocol are identical, but the per-reset
randomisation surface is cut in half:

    * The GREEN patch is *always* the empty buffer.
    * The magenta + cyan cubes spawn on the RED and BLUE patches in
      either order (2 distinct configurations per task).

Operator-facing behaviour and downstream consumers (teleop, dataset
post-processing) remain compatible: `swap_info()` exposes the same keys
and the phase machine is inherited unchanged from `FruitSwapVision`.
"""

import xml.etree.ElementTree as ET

import numpy as np

from memory_manip_bench.envs.fruit_swap_vision import FruitSwapVision
from robosuite.utils.mjcf_utils import array_to_string, new_body, new_geom


GREEN_IDX = 2  # index into (red, blue, green) — matches FruitSwapVision layout.


class FruitSwapEasy(FruitSwapVision):
    """FruitSwapVision with green pinned as the empty buffer.

    Only the swap-assignment sampler is overridden; everything else
    (model loading, phase machine, reward, success, swap_info) is
    inherited from `FruitSwapVision`.
    """

    # Shift the three-patch cluster toward the robot (negative X) so the
    # Panda doesn't have to stretch to reach the far patches.
    _patch_center_x = -0.15

    def _load_model(self):
        super()._load_model()

        # `peg_focus_view` — borrowed from InsertPegVision / LegoStackingVision
        # using the same pose so existing rendering scripts can swap cameras
        # without learning a new pose. Anchor at (-0.22, 0, 0.94), camera
        # pulled back 0.66 in +x and up to z=1.27, fovy 50.
        # super() finalizes self.model = ManipulationTask(arena, ...) — so
        # any arena edits made here would arrive too late. Append directly
        # to self.model.worldbody, which is what mjcf compilation reads.
        anchor = new_body(name="peg_focus_anchor", pos="-0.22 0 0.94")
        anchor.append(new_geom(
            name="peg_focus_anchor_geom", type="sphere",
            size=array_to_string([0.001]),
            rgba="0 0 0 0",
            group="2", conaffinity="0", contype="0",
        ))
        self.model.worldbody.append(anchor)
        self.model.worldbody.append(ET.Element("camera", attrib={
            "name": "peg_focus_view",
            "pos": "0.44 0 1.27",
            "mode": "targetbody",
            "target": "peg_focus_anchor",
            "fovy": "50",
        }))

    def _sample_swap_assignment(self):
        """Return (empty_idx, magenta_start_idx, cyan_start_idx).

        Green is always the buffer; magenta / cyan flip between
        (red, blue) and (blue, red) with equal probability. Uses the
        numpy global RNG so callers can seed via `np.random.seed()`,
        matching the rest of robosuite.
        """
        empty_idx = GREEN_IDX
        non_empty = [i for i in range(3) if i != empty_idx]  # [0, 1] = red, blue
        if np.random.rand() < 0.5:
            magenta_start_idx, cyan_start_idx = non_empty[0], non_empty[1]
        else:
            magenta_start_idx, cyan_start_idx = non_empty[1], non_empty[0]
        return empty_idx, magenta_start_idx, cyan_start_idx
