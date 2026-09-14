"""Compatibility shims for checkpoints produced by the pre-release code base.

CAMP was developed under the working name ``memory_diffusion_policy`` and the
memory module was called ``ObsActionChunkLSTM``.  Checkpoints written by that
code embed the old names:

* Diffusion-Policy ``.ckpt`` payloads carry the full Hydra config, whose
  ``_target_`` strings point at the old module / class names;
* memory-pretraining ``best_model.pt`` payloads store ``args.dataset_class``
  as an old dotted path;
* ``normalizer.pt`` files were pickled with the old module path of
  ``LinearNormalizer``.

Checkpoints from before the ``memory_diffusion_policy`` rename are older
still: the fork lived *inside* the upstream package, so their targets read
``diffusion_policy.workspace.train_diffusion_unet_hybrid_lstm_finetune_workspace``
etc.  Those are recognised by the fact that the module does not exist in
upstream Diffusion Policy and are mapped the same way.

This module rewrites the strings (:func:`remap_legacy_target`,
:func:`remap_legacy_cfg`) and installs import aliases so that pickles which
reference ``memory_diffusion_policy.*`` unpickle against the CAMP modules
(:func:`install_legacy_import_aliases`, called once from ``camp/__init__``).
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import types
from typing import Any

LEGACY_PKG = "memory_diffusion_policy"
_UP = "diffusion_policy"

# old dotted module -> new dotted module (longest keys are applied first)
LEGACY_MODULE_MAP = {
    # verbatim copies of upstream Diffusion Policy modules -> upstream
    f"{LEGACY_PKG}.common.normalize_util": f"{_UP}.common.normalize_util",
    f"{LEGACY_PKG}.common.sampler": f"{_UP}.common.sampler",
    f"{LEGACY_PKG}.model.common.normalizer": f"{_UP}.model.common.normalizer",
    f"{LEGACY_PKG}.model.diffusion.mask_generator": f"{_UP}.model.diffusion.mask_generator",
    f"{LEGACY_PKG}.model.diffusion.transformer_for_diffusion": f"{_UP}.model.diffusion.transformer_for_diffusion",
    f"{LEGACY_PKG}.model.diffusion.conditional_unet1d": f"{_UP}.model.diffusion.conditional_unet1d",
    f"{LEGACY_PKG}.model.vision.crop_randomizer": f"{_UP}.model.vision.crop_randomizer",
    f"{LEGACY_PKG}.model.vision.multi_image_obs_encoder": f"{_UP}.model.vision.multi_image_obs_encoder",
    f"{LEGACY_PKG}.dataset.base_dataset": f"{_UP}.dataset.base_dataset",
    f"{LEGACY_PKG}.policy.base_image_policy": f"{_UP}.policy.base_image_policy",
    f"{LEGACY_PKG}.policy.base_lowdim_policy": f"{_UP}.policy.base_lowdim_policy",
    f"{LEGACY_PKG}.policy.diffusion_unet_hybrid_image_policy": f"{_UP}.policy.diffusion_unet_hybrid_image_policy",
    f"{LEGACY_PKG}.env_runner.base_image_runner": f"{_UP}.env_runner.base_image_runner",
    f"{LEGACY_PKG}.env_runner.base_lowdim_runner": f"{_UP}.env_runner.base_lowdim_runner",
    f"{LEGACY_PKG}.real_world.video_recorder": f"{_UP}.real_world.video_recorder",
    f"{LEGACY_PKG}.env.pusht.pymunk_keypoint_manager": f"{_UP}.env.pusht.pymunk_keypoint_manager",
    # renamed CAMP modules
    f"{LEGACY_PKG}.common.checkpoint_util": "camp.common.checkpoint_util",
    f"{LEGACY_PKG}.model.obs_action_chunk_lstm_image_3d": "camp.model.memory.camp_memory_image_3d",
    f"{LEGACY_PKG}.model.obs_action_chunk_lstm_image": "camp.model.memory.camp_memory_image",
    f"{LEGACY_PKG}.model.obs_action_chunk_lstm": "camp.model.memory.camp_memory",
    f"{LEGACY_PKG}.policy.diffusion_unet_hybrid_image_policy_with_obs_action_chunk_lstm_3d_finetune": "camp.policy.camp_image_3d_finetune_policy",
    f"{LEGACY_PKG}.policy.diffusion_unet_hybrid_image_policy_with_obs_action_chunk_lstm_finetune": "camp.policy.camp_image_finetune_policy",
    f"{LEGACY_PKG}.policy.diffusion_unet_hybrid_image_policy_with_obs_action_chunk_lstm": "camp.policy.camp_image_policy",
    f"{LEGACY_PKG}.workspace.train_diffusion_unet_hybrid_lstm_finetune_workspace": "camp.workspace.train_camp_image_finetune_workspace",
    f"{LEGACY_PKG}.workspace.train_diffusion_unet_hybrid_lstm_workspace": "camp.workspace.train_camp_image_workspace",
    f"{LEGACY_PKG}.workspace.train_diffusion_unet_hybrid_workspace": "camp.workspace.train_dp_image_workspace",
    f"{LEGACY_PKG}.workspace.train_obs_action_chunk_lstm_image_3d_workspace": "camp.workspace.pretrain_memory_image_3d_workspace",
    f"{LEGACY_PKG}.workspace.train_obs_action_chunk_lstm_image_workspace": "camp.workspace.pretrain_memory_image_workspace",
    f"{LEGACY_PKG}.dataset.memory_tbench_obs_action_chunk_lstm_image_dataset": "camp.dataset.memory_t_camp_image_dataset",
    f"{LEGACY_PKG}.dataset.memory_tbench_lstm_image_dataset": "camp.dataset.memory_t_memory_pretrain_dataset",
    f"{LEGACY_PKG}.dataset.memory_tbench_image_dataset": "camp.dataset.memory_t_image_dataset",
    f"{LEGACY_PKG}.dataset.obs_action_chunk_lstm_image_chunked_latent_dataset": "camp.dataset.camp_image_chunked_latent_dataset",
    f"{LEGACY_PKG}.dataset.obs_action_chunk_lstm_image_finetune_dataset": "camp.dataset.camp_image_finetune_dataset",
    f"{LEGACY_PKG}.dataset.pusht_three_goals_lstm_image_dataset": "camp.dataset.memory_t_memory_pretrain_dataset",
    f"{LEGACY_PKG}.dataset.robomimic_3d_replay_image_dataset": "camp.dataset.memory_manip_image_dataset",
    f"{LEGACY_PKG}.dataset.robomimic_3d_lstm_image_finetune_dataset": "camp.dataset.memory_manip_camp_finetune_dataset",
    f"{LEGACY_PKG}.dataset.robomimic_3d_lstm_image_dataset": "camp.dataset.memory_manip_memory_pretrain_dataset",
    f"{LEGACY_PKG}.env.robosuite.robosuite_pomdp_image_wrapper": "camp.env.memory_manip_image_wrapper",
    f"{LEGACY_PKG}.env.pusht": "memory_t_bench.envs",
    f"{LEGACY_PKG}.env_runner.robosuite_pomdp_image_runner": "camp.env_runner.memory_manip_image_runner",
    f"{LEGACY_PKG}.scripts.eval_obs_action_chunk_lstm_image_3d": "camp.scripts.eval_memory_image_3d",
    f"{LEGACY_PKG}.scripts.eval_obs_action_chunk_lstm_image": "camp.scripts.eval_memory_image",
    f"{LEGACY_PKG}.visualization.lstm_pretrain_viz_3d": "camp.visualization.memory_pretrain_viz_3d",
    f"{LEGACY_PKG}.visualization.lstm_env_replay_viz_3d": "camp.visualization.memory_env_replay_viz_3d",
    f"{LEGACY_PKG}.visualization.lstm_rollout_viz_3d": "camp.visualization.memory_rollout_viz_3d",
}

# old class / function name -> new name (longest keys are applied first)
LEGACY_CLASS_MAP = {
    "TrainObsActionChunkLSTMImage3DWorkspace": "PretrainMemoryImage3DWorkspace",
    "TrainObsActionChunkLSTMImageWorkspace": "PretrainMemoryImageWorkspace",
    "TrainDiffusionUnetHybridLSTMFinetuneWorkspace": "TrainCAMPImageFinetuneWorkspace",
    "TrainDiffusionUnetHybridLSTMWorkspace": "TrainCAMPImageWorkspace",
    "TrainDiffusionUnetHybridWorkspace": "TrainDPImageWorkspace",
    "DiffusionUnetHybridImagePolicyWithObsActionChunkLSTM3DFinetune": "CAMPImage3DFinetunePolicy",
    "DiffusionUnetHybridImagePolicyWithObsActionChunkLSTMFinetune": "CAMPImageFinetunePolicy",
    "DiffusionUnetHybridImagePolicyWithObsActionChunkLSTM": "CAMPImagePolicy",
    "MemoryTBenchObsActionChunkLSTMImageDataset": "MemoryTCAMPImageDataset",
    "MemoryTBenchLSTMImageDataset": "MemoryTMemoryPretrainDataset",
    "MemoryTBenchImageDataset": "MemoryTImageDataset",
    "ObsActionChunkLSTMImageChunkedLatentDataset": "CAMPImageChunkedLatentDataset",
    "ObsActionChunkLSTMImageFinetuneDataset": "CAMPImageFinetuneDataset",
    "PushTThreeGoalsLSTMImageDataset": "MemoryTMemoryPretrainDataset",
    "Robomimic3DLSTMImageFinetuneDataset": "MemoryManipCAMPFinetuneDataset",
    "Robomimic3DLSTMImageDataset": "MemoryManipMemoryPretrainDataset",
    "Robomimic3DReplayImageDataset": "MemoryManipImageDataset",
    "RobosuitePomdpImageRunner": "MemoryManipImageRunner",
    "RobosuitePomdpImageWrapper": "MemoryManipImageWrapper",
    "ObsActionChunkLSTMImage3D": "CAMPMemoryImage3D",
    "ObsActionChunkLSTMImage": "CAMPMemoryImage",
    "ObsActionChunkLSTM": "CAMPMemory",
    "compute_obs_action_chunk_loss_3d": "compute_memory_loss_3d",
    "compute_obs_action_chunk_loss": "compute_memory_loss",
}

_MODULE_ITEMS = sorted(LEGACY_MODULE_MAP.items(), key=lambda kv: -len(kv[0]))
_CLASS_ITEMS = sorted(LEGACY_CLASS_MAP.items(), key=lambda kv: -len(kv[0]))
# The same fork modules as they were named before the package rename (they sat
# inside the upstream ``diffusion_policy`` package); only the entries that do
# not point back at upstream.
_FORK_MODULE_ITEMS = [(_UP + old[len(LEGACY_PKG):], new)
                      for old, new in _MODULE_ITEMS if not new.startswith(_UP + ".")]


def _module_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def remap_legacy_module(name: str) -> str:
    """Map an old ``memory_diffusion_policy.*`` module path (or a pre-rename
    ``diffusion_policy.*`` fork module that upstream does not have) to its CAMP
    module. Genuine upstream modules are returned unchanged."""
    for old, new in _MODULE_ITEMS:
        if name == old or name.startswith(old + "."):
            return new + name[len(old):]
    if name == LEGACY_PKG or name.startswith(LEGACY_PKG + "."):
        return "camp" + name[len(LEGACY_PKG):]
    if name.startswith(_UP + ".") and not _module_exists(name):
        for old, new in _FORK_MODULE_ITEMS:
            if name == old or name.startswith(old + "."):
                return new + name[len(old):]
        return "camp" + name[len(_UP):]
    return name


def remap_legacy_target(value: Any) -> Any:
    """Rewrite a dotted ``module.Class`` string (Hydra ``_target_`` or
    ``dataset_class``) from the old naming to the CAMP naming. Non-strings,
    strings that do not reference the old package and genuine upstream
    Diffusion Policy targets are returned unchanged."""
    if not isinstance(value, str) or not (LEGACY_PKG in value or value.startswith(_UP + ".")):
        return value
    module, _, attr = value.rpartition(".")
    if attr and (attr[0].isupper() or attr in LEGACY_CLASS_MAP):
        new_module = remap_legacy_module(module)
        if new_module == module and LEGACY_PKG not in value:
            return value  # upstream target such as diffusion_policy.policy.diffusion_unet_hybrid_image_policy.X
        return f"{new_module}.{LEGACY_CLASS_MAP.get(attr, attr)}"
    return remap_legacy_module(value)


def remap_legacy_cfg(cfg):
    """Return a copy of ``cfg`` (OmegaConf container, dict or list) with every
    string value rewritten by :func:`remap_legacy_target`."""
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf
    except ImportError:  # pragma: no cover
        DictConfig = ListConfig = OmegaConf = None

    def _walk(node):
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(v) for v in node]
        return remap_legacy_target(node)

    if OmegaConf is not None and isinstance(cfg, (DictConfig, ListConfig)):
        container = OmegaConf.to_container(cfg, resolve=False)
        return OmegaConf.create(_walk(container))
    return _walk(cfg)


# ---------------------------------------------------------------------------
# Import aliases so pickles referencing the old package resolve
# ---------------------------------------------------------------------------
class _LegacyLoader(importlib.abc.Loader):
    def __init__(self, fullname: str):
        self.fullname = fullname

    def create_module(self, spec):
        target_name = remap_legacy_module(self.fullname)
        module = types.ModuleType(self.fullname)
        module.__path__ = []  # behave like a package so sub-imports keep going
        if target_name != self.fullname:
            try:
                target = importlib.import_module(target_name)
            except ImportError:
                target = None
            if target is not None:
                module.__dict__["__getattr__"] = (
                    lambda name, _t=target: getattr(_t, LEGACY_CLASS_MAP.get(name, name)))
                module.__path__ = list(getattr(target, "__path__", []))
        return module

    def exec_module(self, module):
        pass


class _LegacyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != LEGACY_PKG and not fullname.startswith(LEGACY_PKG + "."):
            return None
        return importlib.util.spec_from_loader(fullname, _LegacyLoader(fullname), is_package=True)


_installed = False


def install_legacy_import_aliases() -> None:
    """Make ``import memory_diffusion_policy.<x>`` resolve to the CAMP module
    (with old class names aliased), so that pickled objects saved by the
    pre-release code base can be loaded."""
    global _installed
    if _installed:
        return
    sys.meta_path.append(_LegacyFinder())
    _installed = True
