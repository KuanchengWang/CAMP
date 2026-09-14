"""Every module under camp/, memory_t_bench/ and memory_manip_bench/ imports, and the
bundled upstream Diffusion Policy package resolves."""
import importlib
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG_DIRS = [ROOT / "camp", ROOT / "memory_t_bench", ROOT / "memory_manip_bench"]
# teleoperation devices need ROS 2 / hidapi; they are exercised on the robot, not here
SKIP_PREFIXES = ("memory_manip_bench.teleop.teleop_node_utils", "memory_manip_bench.teleop.phantom",
                 "memory_manip_bench.teleop.dualsense_edge")


def _walk_modules():
    for pkg_dir in PKG_DIRS:
        for py in sorted(pkg_dir.rglob("*.py")):
            if py.name == "__init__.py":
                continue
            rel = py.relative_to(ROOT).with_suffix("")
            mod = ".".join(rel.parts)
            if mod.startswith(SKIP_PREFIXES):
                continue
            yield mod


MODULES = list(_walk_modules())


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    importlib.import_module(module)


def test_upstream_diffusion_policy_importable():
    importlib.import_module("diffusion_policy.workspace.base_workspace")
    importlib.import_module("diffusion_policy.common.replay_buffer")
    importlib.import_module("diffusion_policy.policy.diffusion_unet_hybrid_image_policy")


def test_entry_points_run():
    import subprocess
    import sys
    for script, flag in [("train.py", "--help"), ("eval.py", "--help")]:
        res = subprocess.run([sys.executable, str(ROOT / script), flag], capture_output=True, text=True, timeout=300)
        assert res.returncode == 0, res.stderr[-2000:]
    import eval as eval_script  # importable without side effects on stdout
    assert callable(eval_script.execute_rollout)


def test_memory_manip_bench_registers_envs():
    pytest.importorskip("robosuite")
    import memory_manip_bench  # noqa: F401  (registration happens on import)
    from robosuite.environments.base import REGISTERED_ENVS
    for name in ["UncoverBlockVisionHard", "FruitSwapVision", "FruitSwapEasy", "InsertPegVision",
                 "ButtonLightbulbVision", "LegoStackingVision", "FindSodaVision", "OpenDoorsVision"]:
        assert name in REGISTERED_ENVS, name
