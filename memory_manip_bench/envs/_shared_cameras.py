"""
Shared camera setup for ALL pomdp tasks.

Each pomdp env loads a `TableArena`. By default the arena ships with
its own `agentview` / `frontview` / `sideview` / `birdview` cameras
whose positions depend on the table dimensions, and individual tasks
have historically overridden `agentview` to point at their own custom
anchor body — so the four "standard" cameras have not been comparable
across tasks.

`add_shared_cameras(arena)` (called from every pomdp env's
`_build_static_extras`) replaces all four of those standard cameras
with identical absolute poses targeting a single shared anchor body
at world (0, 0, 0.85), so the four named views render the same scene
geometry regardless of which task is loaded. Per-task convenience
cameras (e.g. `pegview`, `assemblyview`, `microview`) are NOT touched.
"""
import xml.etree.ElementTree as ET

from robosuite.utils.mjcf_utils import (
    array_to_string, find_elements, new_body, new_geom,
)


SHARED_ANCHOR_NAME = "shared_view_anchor"
SHARED_ANCHOR_POS  = "0.0 0.0 0.85"

# Camera world positions — chosen so the entire workspace (table top
# at z = 0.85, robot base at world origin) is visible in every view.
SHARED_CAM_POSES = {
    # over-the-robot-shoulder view (the standard policy camera).
    "agentview":  ("1.00  0.00 1.40", "targetbody", SHARED_ANCHOR_NAME),
    # straight-on view from the operator side, slightly elevated.
    "frontview":  ("1.50  0.00 1.45", "targetbody", SHARED_ANCHOR_NAME),
    # side view — works either way; we pick +Y.
    "sideview":   ("0.00  1.50 1.45", "targetbody", SHARED_ANCHOR_NAME),
    # top-down. `targetbody` would be degenerate for a co-axial
    # camera-target line (no well-defined up vector), so we use a
    # fixed quaternion. Identity (1 0 0 0) makes the camera's +Z
    # axis equal world +Z and the view direction (-cam_Z) equal
    # world -Z — i.e. straight down.
    # NB: the previous value "0 1 0 0" is a 180° rotation about
    # world +X, which flips the camera so its view direction points
    # to world +Z (UP at the skybox). That's why every task's
    # birdview rendered as a flat blue gradient.
    "birdview":   ("0.00  0.00 1.80", "quat", "1 0 0 0"),
    # far-left-shoulder view: high-angle from the +Y side of the
    # workspace, looking back-inward at the table. Defined in WORLD
    # coords (not parented to the robot) so framing is identical
    # across tasks regardless of table size or robot base offset.
    "farleftshoulderview": ("-0.61 1.45 2.012", "targetbody", SHARED_ANCHOR_NAME),
}

# Per-camera fovy overrides. Cameras not listed use the MuJoCo default
# (45°).
CAM_FOVY_OVERRIDES = {
    "birdview": "60",
    "farleftshoulderview": "55",
}

STANDARD_CAMERAS = tuple(SHARED_CAM_POSES.keys())


def add_shared_cameras(arena):
    """Install the shared anchor body + 4 standard cameras on `arena`.
    Any pre-existing cameras with the same names are removed first so
    the shared definitions are authoritative."""
    # 1. Anchor body (idempotent — only added if not already present).
    existing_anchor = find_elements(
        root=arena.worldbody, tags="body",
        attribs={"name": SHARED_ANCHOR_NAME}, return_first=True)
    if existing_anchor is None:
        anchor = new_body(name=SHARED_ANCHOR_NAME, pos=SHARED_ANCHOR_POS)
        anchor.append(new_geom(
            name=f"{SHARED_ANCHOR_NAME}_geom", type="sphere",
            size=array_to_string([0.001]),
            rgba="0 0 0 0",
            group="2", conaffinity="0", contype="0",
        ))
        arena.worldbody.append(anchor)

    # 2. Drop any pre-existing standard cameras.
    for cam_name in STANDARD_CAMERAS:
        existing = find_elements(
            root=arena.worldbody, tags="camera",
            attribs={"name": cam_name}, return_first=True)
        if existing is not None:
            arena.worldbody.remove(existing)

    # 3. Re-add the standard cameras with identical absolute poses.
    for cam_name, (pos, mode, ref) in SHARED_CAM_POSES.items():
        attrib = {"name": cam_name, "pos": pos}
        if mode == "targetbody":
            attrib["mode"] = "targetbody"
            attrib["target"] = ref
        elif mode == "quat":
            attrib["quat"] = ref
        else:
            raise ValueError(f"Unknown camera mode {mode!r}")
        # Per-camera fovy overrides (e.g. birdview needs a wider FOV
        # for the full 1×1 m table top; farleftshoulderview is wider
        # than 45° so the table comfortably fits in frame).
        if cam_name in CAM_FOVY_OVERRIDES:
            attrib["fovy"] = CAM_FOVY_OVERRIDES[cam_name]
        arena.worldbody.append(ET.Element("camera", attrib=attrib))
