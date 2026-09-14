"""Hydra entry point for every CAMP training stage.

    python train.py --config-name=<config> [key=value ...]

Stage 1 - memory pretraining
    python train.py --config-name=pretrain_memory_image    memory_task=memory_t_bench/multi_goals
    python train.py --config-name=pretrain_memory_image_3d memory_task=memory_manip_bench/uncover_blocks

Stage 2 - Diffusion Policy conditioned on the pretrained memory
    python train.py --config-name=train_camp_image_frozen   task=memory_t_bench/multi_goals_image_camp_frozen \
        lstm_checkpoint_path=data/outputs/<stage1_run>/best_model.pt
    python train.py --config-name=train_camp_image_finetune task=memory_t_bench/multi_goals_image_camp_finetune \
        lstm_checkpoint_path=data/outputs/<stage1_run>/best_model.pt
    python train.py --config-name=train_camp_image_3d_finetune task=memory_manip_bench/uncover_blocks_image_camp_finetune \
        lstm_checkpoint_path=data/outputs/<stage1_run>/best_model.pt

Baselines (vanilla Diffusion Policy)
    python train.py --config-name=train_dp_image    task=memory_t_bench/multi_goals_image
    python train.py --config-name=train_dp_image_3d task=memory_manip_bench/uncover_blocks_image

Common overrides: training.device=cuda:0 training.seed=42 training.debug=true
logging.mode=offline rollout_mode=local hydra.run.dir=<dir>. Configs live in
camp/config/; see README.md for the full procedure.
"""

import os
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
# Pin every native thread pool BEFORE any import — numpy/cv2/imagecodecs read
# these once at import time. Late setting (e.g. in DataLoader's worker_init_fn)
# is ignored with forkserver because the forkserver pre-imports the libs.
# Without this, fork-time thread races silently corrupt shared-memory tensors
# (e.g. a 2^60 garbage value in `lengths`, surfacing as an IndexError deep
# inside build_past_chunk_targets several hundred epochs in).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLOSC_NTHREADS"):
    os.environ.setdefault(_v, "1")

import sys
# use line-buffering for both stdout and stderr
if __name__ == '__main__':
    # line-buffer the console streams so progress shows up promptly in logs
    sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
    sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import hydra
from omegaconf import OmegaConf
import pathlib
from diffusion_policy.workspace.base_workspace import BaseWorkspace

# allows arbitrary python code execution in configs using the ${eval:''} resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath(
        'camp','config'))
)
def main(cfg: OmegaConf):
    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)

    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
