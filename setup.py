"""Install CAMP.

``pip install -e .`` installs three packages: ``camp`` (the method),
``memory_t_bench`` and ``memory_manip_bench`` (the two benchmarks).  Upstream
Diffusion Policy is consumed verbatim from the git submodule and installed
separately with ``pip install --no-deps -e third_party/diffusion_policy`` (the
Dockerfile does this); ``camp/__init__.py`` also falls back to the submodule
directory when ``diffusion_policy`` is not installed.

The verified environment is the Docker image (``Dockerfile`` +
``requirements.txt``): CUDA PyTorch, gym 0.21, MuJoCo 3.2.3 and robosuite 1.5.1.
``install_requires`` lists only pure-Python deps so that
``pip install -e . --no-deps`` stays the path used inside that image.
"""
from setuptools import find_namespace_packages, setup

setup(
    name="camp",
    version="1.0.0",
    description="CAMP: memory-augmented Diffusion Policy for partially observable manipulation",
    packages=find_namespace_packages(include=["camp", "camp.*", "memory_t_bench", "memory_t_bench.*",
                                             "memory_manip_bench", "memory_manip_bench.*"]),
    include_package_data=True,
    package_data={"camp": ["config/**/*.yaml"],
                  "memory_manip_bench": ["assets/**/*.xml", "assets/**/*.obj", "assets/**/*.stl", "assets/**/*.msh", "assets/**/*.png"]},
    python_requires=">=3.9",
    install_requires=[
        "numpy<2",
        "scipy",
        "numba>=0.56",
        "torch>=2.0",
        "torchvision>=0.15",
        "einops>=0.4",
        "diffusers==0.27.2",
        "huggingface_hub<0.26",
        "hydra-core>=1.2",
        "omegaconf>=2.2",
        "wandb>=0.13",
        "tensorboard",
        "tqdm",
        "zarr>=2.12,<3",
        "numcodecs>=0.10,<0.13",
        "dill>=0.3",
        "h5py>=3.7",
        "av",
        "imageio>=2.22",
        "imageio-ffmpeg>=0.4",
        "imagecodecs",
        "opencv-python>=4.6",
        "PyYAML>=6.0",
        "filelock",
        "click>=8",
        "matplotlib>=3.6,<3.9",
        "scikit-image>=0.19",
        "threadpoolctl>=3.1",
        "robomimic==0.2.0",
        "pymunk>=6.2,<7",
        "pygame>=2.1",
        "shapely>=1.8,<2",
        "mujoco==3.2.3",
        "robosuite==1.5.1",
    ],
)
