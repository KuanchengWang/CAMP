"""Shared test configuration.

* headless MuJoCo rendering (EGL) for the Memory-Manip-Bench tests;
* a `device` fixture (cuda:0 when available, else cpu; override with
  CAMP_TEST_DEVICE);
* the repo root on sys.path so `train.py` / `eval.py` are importable.
"""
import os
import pathlib
import sys
import warnings

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("WANDB_MODE", "disabled")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*")
warnings.filterwarnings("ignore", message=r".*Overriding environment.*")


@pytest.fixture(scope="session")
def repo_root() -> pathlib.Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def device() -> str:
    dev = os.environ.get("CAMP_TEST_DEVICE")
    if dev:
        return dev
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"


def robosuite_available() -> bool:
    try:
        import robosuite  # noqa: F401
        import mujoco  # noqa: F401
        return True
    except Exception:
        return False


requires_robosuite = pytest.mark.skipif(
    not robosuite_available(), reason="robosuite / mujoco not installed (pip install -e memory_manip_bench)")
