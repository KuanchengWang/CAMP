"""MuJoCo assets (objects, fixtures) of the Memory-Manip-Bench tasks."""
import os

ASSETS_ROOT = os.path.dirname(os.path.abspath(__file__))


def asset_path(*parts: str) -> str:
    """Absolute path of an asset shipped with the benchmark, e.g.
    ``asset_path("objects", "drawer", "three_drawer_cabinet.xml")``."""
    return os.path.join(ASSETS_ROOT, *parts)

# ``objects/meshes/can.msh`` and ``textures/*.png`` are copied verbatim from
# robosuite (MIT) because the cabinet / can XMLs reference them relatively.
