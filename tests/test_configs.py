"""Hydra-compose every workspace config against every task it supports.

Catches stale `_target_` strings, missing interpolation keys and task /
workspace mismatches without running any training.
"""
import pathlib

import hydra
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG_DIR = str(ROOT / "camp" / "config")

OmegaConf.register_new_resolver("eval", eval, replace=True)

MEMORY_T = ["multi_goals", "swap_direct", "swap_shuffle", "find_track"]
MANIP = ["uncover_blocks", "swap_block", "probe_insert", "button_lightbulb", "stack_lego", "find_soda", "open_door"]
RMBENCH = ["observe_and_pickup", "put_back_block", "rearrange_blocks", "swap_blocks", "swap_T",
           "battery_try", "blocks_ranking_try", "cover_blocks", "press_button"]

STAGE2 = {
    "train_dp_image": [f"memory_t_bench/{t}_image" for t in MEMORY_T],
    "train_dp_image_3d": [f"memory_manip_bench/{t}_image" for t in MANIP],
    "train_camp_image_frozen": [f"memory_t_bench/{t}_image_camp_frozen" for t in MEMORY_T],
    "train_camp_image_finetune": [f"memory_t_bench/{t}_image_camp_finetune" for t in MEMORY_T],
    "train_camp_image_3d_finetune": [f"memory_manip_bench/{t}_image_camp_finetune" for t in MANIP],
    "train_dp_rmbench": [f"rmbench/{t}_image" for t in RMBENCH],
    "train_camp_rmbench_finetune": [f"rmbench/{t}_image_camp_finetune" for t in RMBENCH],
}
STAGE1 = {
    "pretrain_memory_image": [f"memory_t_bench/{t}" for t in MEMORY_T],
    "pretrain_memory_image_3d": [f"memory_manip_bench/{t}" for t in MANIP],
    "pretrain_memory_rmbench": [f"rmbench/{t}" for t in RMBENCH],
}


def _compose(config_name, overrides):
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(config_name=config_name, overrides=overrides)
    OmegaConf.resolve(cfg)
    return cfg


@pytest.mark.parametrize("config_name,task", [(w, t) for w, ts in STAGE2.items() for t in ts])
def test_stage2_config_composes(config_name, task):
    overrides = [f"task={task}"]
    if "camp" in config_name:
        overrides.append("lstm_checkpoint_path=/nonexistent/best_model.pt")
    cfg = _compose(config_name, overrides)
    assert cfg._target_.startswith("camp."), cfg._target_
    for target in [cfg._target_, cfg.policy._target_, cfg.task.dataset._target_, cfg.task.env_runner._target_]:
        assert callable(hydra.utils.get_class(target)), target
    assert cfg.task.name == task.split("/")[-1]
    if "camp" in config_name:
        assert cfg.lstm_checkpoint_path == "/nonexistent/best_model.pt"
        assert cfg.policy.lstm_checkpoint_path == "/nonexistent/best_model.pt"


@pytest.mark.parametrize("config_name,memory_task", [(w, t) for w, ts in STAGE1.items() for t in ts])
def test_stage1_config_composes(config_name, memory_task):
    overrides = [f"memory_task={memory_task}"] if memory_task else []
    cfg = _compose(config_name, overrides)
    assert callable(hydra.utils.get_class(cfg._target_)), cfg._target_
    params = OmegaConf.to_container(cfg.memory_pretrain, resolve=True)
    assert isinstance(params, dict) and "hidden_size" in params and "past_chunk_H" in params
    if "dataset_class" in params:
        assert callable(hydra.utils.get_class(params["dataset_class"]))
    if memory_task and memory_task.startswith("memory_manip_bench"):
        assert params["hdf5_path"].endswith(".hdf5")
        assert "obs" in params["shape_meta"]


def test_every_task_yaml_is_covered():
    covered = {t for ts in STAGE2.values() for t in ts}
    on_disk = {str(p.relative_to(ROOT / "camp/config/task").with_suffix("")).replace("\\", "/")
               for p in (ROOT / "camp/config/task").rglob("*.yaml")}
    assert on_disk == covered, on_disk ^ covered
    covered1 = {t for ts in STAGE1.values() for t in ts if t}
    on_disk1 = {str(p.relative_to(ROOT / "camp/config/memory_task").with_suffix("")).replace("\\", "/")
                for p in (ROOT / "camp/config/memory_task").rglob("*.yaml")}
    assert on_disk1 == covered1, on_disk1 ^ covered1
