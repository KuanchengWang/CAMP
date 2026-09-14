"""End-to-end Memory-Manip-Bench procedure on a tiny synthetic hdf5 (UncoverBlockVisionHard = Uncover-Blocks).

  1. dataset classes read the robomimic-style hdf5 (DP + memory pretraining)
  2. pretrain_memory_image_3d  (Stage 1)
  3. train_camp_image_3d_finetune  (Stage 2, debug mode with a short rollout in
     the real robosuite env rebuilt from the hdf5's env_args)
  4. train_dp_image_3d  (baseline)
"""
import os
import pathlib
import subprocess
import sys

import pytest

from conftest import requires_robosuite
from synthetic_data import make_memory_manip_hdf5

ROOT = pathlib.Path(__file__).resolve().parents[1]
TIMEOUT = 2400
ENV_NAME, CAMERA = "UncoverBlockVisionHard", "agentview"
MEMORY_TASK, TASK = "memory_manip_bench/uncover_blocks", "uncover_blocks"


def run_train(args, cwd):
    cmd = [sys.executable, str(ROOT / "train.py")] + args
    env = dict(os.environ, WANDB_MODE="disabled", HYDRA_FULL_ERROR="1", MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
    res = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=TIMEOUT)
    if res.returncode != 0:
        raise AssertionError(f"train.py failed ({res.returncode}):\n{' '.join(args)}\n"
                             f"--- stdout tail ---\n{res.stdout[-4000:]}\n--- stderr tail ---\n{res.stderr[-6000:]}")
    return res


def run_eval(ckpt, out_dir, device, max_steps):
    """Roll the checkpoint out with eval.py (exercises checkpoint reloading)."""
    cmd = [sys.executable, str(ROOT / "eval.py"), "--checkpoint", str(ckpt), "--output_dir", str(out_dir),
           "--device", device, "--rollout_mode", "local",
           "--override", "task.env_runner.n_train=0", "--override", "task.env_runner.n_test=1",
           "--override", "task.env_runner.n_test_vis=1", "--override", f"task.env_runner.max_steps={max_steps}"]
    env = dict(os.environ, WANDB_MODE="disabled", MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=TIMEOUT)
    if res.returncode != 0:
        raise AssertionError(f"eval.py failed ({res.returncode}):\n--- stderr tail ---\n{res.stderr[-6000:]}")
    assert (pathlib.Path(out_dir) / "eval_summary.json").exists()


STAGE2_DEBUG = [
    "training.debug=true", "logging.mode=disabled", "training.resume=false",
    "dataloader.batch_size=2", "dataloader.num_workers=0", "dataloader.persistent_workers=false",
    "val_dataloader.batch_size=2", "val_dataloader.num_workers=0", "val_dataloader.persistent_workers=false",
    "rollout_mode=local", "task.dataset.use_cache=false",
    "task.env_runner.n_train=1", "task.env_runner.n_train_vis=0",
    "task.env_runner.n_test=1", "task.env_runner.n_test_vis=1",
    "task.env_runner.max_steps=8",
]


@pytest.fixture(scope="module")
def hdf5(tmp_path_factory):
    pytest.importorskip("robosuite")
    from robosuite.controllers import load_composite_controller_config
    ctrl = load_composite_controller_config(controller="BASIC", robot="Panda")
    d = tmp_path_factory.mktemp("memory_manip")
    return make_memory_manip_hdf5(d / "image_uncoverblock.hdf5", env_name=ENV_NAME, camera=CAMERA,
                           n_demos=4, ep_len=24, env_kwargs={"controller_configs": ctrl})


SHAPE_META = {
    "obs": {
        f"{CAMERA}_image": {"shape": [3, 96, 96], "type": "rgb"},
        "robot0_eye_in_hand_image": {"shape": [3, 96, 96], "type": "rgb"},
        "robot0_eef_pos": {"shape": [3], "type": "low_dim"},
        "robot0_eef_quat": {"shape": [4], "type": "low_dim"},
        "robot0_gripper_qpos": {"shape": [2], "type": "low_dim"},
    },
    "action": {"shape": [10]},
}


@requires_robosuite
def test_datasets_read_hdf5(hdf5):
    from camp.dataset.memory_manip_image_dataset import MemoryManipImageDataset
    from camp.dataset.memory_manip_memory_pretrain_dataset import MemoryManipMemoryPretrainDataset

    ds = MemoryManipImageDataset(shape_meta=SHAPE_META, dataset_path=str(hdf5), horizon=8, pad_before=0,
                                pad_after=3, n_obs_steps=1, abs_action=True, rotation_rep="rotation_6d",
                                action_key="actions_abs", use_cache=False, val_ratio=0.25)
    sample = ds[0]
    assert sample["action"].shape == (8, 10)
    # observations are truncated to the first n_obs_steps frames of the chunk
    assert sample["obs"][f"{CAMERA}_image"].shape == (1, 3, 96, 96)
    assert sample["obs"]["robot0_eef_pos"].shape == (1, 3)
    assert ds.get_normalizer() is not None

    mem = MemoryManipMemoryPretrainDataset(hdf5_path=str(hdf5), obs_shape_meta={
        k: v for k, v in SHAPE_META["obs"].items() if k != "robot0_eye_in_hand_image"},
        rot_repr="none", val_ratio=0.25)
    ep = mem[0]
    assert ep["action"].shape[1] == 4  # pos(3) + gripper(1)
    assert ep[f"{CAMERA}_image"].shape[1:] == (3, 96, 96)


@pytest.fixture(scope="module")
def memory_ckpt(hdf5, tmp_path_factory, device):
    run_dir = tmp_path_factory.mktemp("stage1_3d")
    run_train([
        "--config-name=pretrain_memory_image_3d", f"memory_task={MEMORY_TASK}",
        f"memory_task.hdf5_path={hdf5}", "memory_task.hidden_size=16", "memory_task.past_chunk_H=32",
        "memory_pretrain.num_epochs=2", "memory_pretrain.batch_size=2", "memory_pretrain.num_workers=0",
        "memory_pretrain.past_consistency_n_steps=[1,2]", "memory_pretrain.viz_every_n_epochs=0",
        "memory_pretrain.log_mode=disabled", "memory_pretrain.val_ratio=0.25",
        f"memory_pretrain.device={device}", f"hydra.run.dir={run_dir}",
    ], cwd=run_dir)
    ckpt = run_dir / "best_model.pt"
    assert ckpt.exists() and (run_dir / "normalizer.pt").exists()
    return ckpt


@requires_robosuite
def test_camp_image_3d_finetune(hdf5, memory_ckpt, tmp_path, device):
    run_train([
        "--config-name=train_camp_image_3d_finetune", f"task=memory_manip_bench/{TASK}_image_camp_finetune",
        f"task.dataset_path={hdf5}", f"lstm_checkpoint_path={memory_ckpt}", "task.memory.hidden_size=16",
        "freeze_lstm_epochs=1", "task.dataset.val_ratio=0.25", f"training.device={device}",
        f"hydra.run.dir={tmp_path}", *STAGE2_DEBUG,
    ], cwd=tmp_path)
    assert any((tmp_path / "checkpoints").glob("*.ckpt"))
    run_eval(tmp_path / "checkpoints" / "latest.ckpt", tmp_path / "eval", device, max_steps=8)


@requires_robosuite
def test_dp_image_3d_baseline(hdf5, tmp_path, device):
    run_train([
        "--config-name=train_dp_image_3d", f"task=memory_manip_bench/{TASK}_image",
        f"task.dataset_path={hdf5}", "task.dataset.val_ratio=0.25", f"training.device={device}",
        f"hydra.run.dir={tmp_path}", *STAGE2_DEBUG,
    ], cwd=tmp_path)
    assert any((tmp_path / "checkpoints").glob("*.ckpt"))
