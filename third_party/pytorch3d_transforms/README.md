# pytorch3d-transforms-lite

Upstream Diffusion Policy (`third_party/diffusion_policy`) imports
`pytorch3d.transforms` for rotation conversions (axis-angle / quaternion /
rotation-6d / matrix). Full PyTorch3D has no pip wheels for current
PyTorch + CUDA combinations and needs a long CUDA build, so this directory
provides just `pytorch3d/transforms/rotation_conversions.py` (pure PyTorch,
copied verbatim from PyTorch3D v0.7.8, BSD-3 license — see `LICENSE`) under
the same import path.

Installed by `install_env.sh` / the Dockerfile with

    pip install --no-deps -e third_party/pytorch3d_transforms

If you prefer the real PyTorch3D, uninstall this package first
(`pip uninstall pytorch3d-transforms-lite`).
