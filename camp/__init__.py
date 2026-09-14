"""CAMP: memory-augmented Diffusion Policy for partially observable manipulation."""
import importlib.util as _ilu
import pathlib as _pathlib
import sys as _sys

# Upstream Diffusion Policy is consumed verbatim from the git submodule. If it
# is not pip-installed, make the checkout importable.
if _ilu.find_spec("diffusion_policy") is None:
    _dp = _pathlib.Path(__file__).resolve().parents[1] / "third_party" / "diffusion_policy"
    if (_dp / "diffusion_policy").is_dir() and str(_dp) not in _sys.path:
        _sys.path.append(str(_dp))

from camp.common.legacy import install_legacy_import_aliases as _install_legacy_import_aliases

__version__ = "1.0.0"

# Let checkpoints written by the pre-release code base (package name
# ``memory_diffusion_policy``) unpickle against the CAMP modules.
_install_legacy_import_aliases()
