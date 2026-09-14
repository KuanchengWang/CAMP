from setuptools import setup

setup(
    name="pytorch3d-transforms-lite",
    version="0.7.8+lite",
    description="Rotation-conversion subset of PyTorch3D (pure PyTorch), providing pytorch3d.transforms",
    packages=["pytorch3d", "pytorch3d.transforms"],
    install_requires=["torch>=1.13"],
    license="BSD-3-Clause",
)
