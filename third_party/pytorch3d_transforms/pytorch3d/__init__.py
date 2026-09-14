"""pytorch3d-transforms-lite: the rotation-conversion subset of PyTorch3D.

Upstream Diffusion Policy's ``RotationTransformer`` imports
``pytorch3d.transforms``; the full PyTorch3D package has no pip wheels for
recent PyTorch/CUDA versions and takes a long time to compile. This package
ships only ``pytorch3d/transforms/rotation_conversions.py`` (pure PyTorch,
copied verbatim from PyTorch3D v0.7.8, BSD-3 license) under the same import
path. If you install the real PyTorch3D, uninstall this shim first.
"""
__version__ = "0.7.8+lite"
