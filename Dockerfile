# =============================================================================
# CAMP — training / evaluation image
#   base: PyTorch 2.8 + CUDA 12.8 (Python 3.11)
#   adds: gym 0.21, MuJoCo 3.2.3 (EGL headless rendering), the Memory-Manip-Bench
#         robosuite fork, upstream Diffusion Policy and the camp package.
#
#   docker compose build            # or: ./docker_run.sh build
#   docker compose run --rm dev     # interactive shell, repo live-mounted at /workspace
# =============================================================================
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# System libraries: OpenGL/EGL for headless MuJoCo rendering, ffmpeg for videos.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git wget curl ca-certificates build-essential pkg-config \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
        libegl1 libgles2 libglfw3 libosmesa6 \
        ffmpeg tmux less vim-tiny \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Python dependencies (torch comes from the base image).
COPY requirements.txt /workspace/requirements.txt
RUN CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install -r requirements.txt \
    && pip install "pip<24.1" "setuptools==65.5.0" "wheel<0.40" \
    && pip install "gym==0.21.0"

# CAMP + bundled upstream Diffusion Policy (git submodule) + the pure-PyTorch
# pytorch3d.transforms subset upstream DP needs for rotation conversions.
COPY setup.py train.py eval.py README.md /workspace/
COPY third_party/ /workspace/third_party/
COPY camp/ /workspace/camp/
COPY memory_t_bench/ /workspace/memory_t_bench/
COPY memory_manip_bench/ /workspace/memory_manip_bench/
COPY scripts/ /workspace/scripts/
COPY tests/ /workspace/tests/
RUN pip install --no-deps -e /workspace/third_party/pytorch3d_transforms \
    && pip install --no-deps -e /workspace/third_party/diffusion_policy \
    && pip install --no-deps -e /workspace \
    && git config --global --add safe.directory '*'

CMD ["bash"]
