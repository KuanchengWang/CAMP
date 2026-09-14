"""End-to-end Memory-T procedure on a tiny synthetic dataset.

Runs the real entry point (``python train.py``) for every stage, in debug mode
(a few optimisation steps + one short rollout in the PushT env):

  image:  pretrain_memory_image -> train_camp_image_frozen
                                 -> train_camp_image_finetune
          train_dp_image (baseline)
"""
import os
import pathlib
import subprocess
import sys

import pytest

from synthetic_data import make_memory_t_zarr

ROOT = pathlib.Path(__file__).resolve().parents[1]
TIMEOUT = 1800


def run_train(args, cwd, device):
    cmd = [sys.executable, str(ROOT / "train.py")] + args
    env = dict(os.environ, WANDB_MODE="disabled", HYDRA_FULL_ERROR="1")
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
    "task.env_runner.n_train=1", "task.env_runner.n_train_vis=0",
    "task.env_runner.n_test=1", "task.env_runner.n_test_vis=1",
    "task.env_runner.max_steps=12",
    "rollout_mode=local",
]


@pytest.fixture(scope="module")
def image_zarr(tmp_path_factory):
    d = tmp_path_factory.mktemp("memory_t")
    return make_memory_t_zarr(d / "three_goals.zarr", n_episodes=6, ep_len=40)


@pytest.fixture(scope="module")
def image_memory_ckpt(image_zarr, tmp_path_factory, device):
    run_dir = tmp_path_factory.mktemp("stage1_image")
    run_train([
        "--config-name=pretrain_memory_image", "memory_task=memory_t_bench/multi_goals",
        f"memory_pretrain.zarr_path={image_zarr}",
        "memory_pretrain.num_epochs=2", "memory_pretrain.batch_size=2", "memory_pretrain.num_workers=0",
        "memory_pretrain.hidden_size=16", "memory_pretrain.past_chunk_H=48",
        "memory_pretrain.past_consistency_n_steps=[1,2]", "memory_pretrain.log_mode=disabled",
        f"memory_pretrain.device={device}", f"hydra.run.dir={run_dir}",
    ], cwd=run_dir, device=device)
    ckpt = run_dir / "best_model.pt"
    assert ckpt.exists() and (run_dir / "normalizer.pt").exists()
    return ckpt


def test_camp_image_frozen(image_zarr, image_memory_ckpt, tmp_path, device):
    run_train([
        "--config-name=train_camp_image_frozen", "task=memory_t_bench/multi_goals_image_camp_frozen",
        f"lstm_checkpoint_path={image_memory_ckpt}", "lstm_hidden_size=16",
        f"task.dataset.zarr_path={image_zarr}", f"training.device={device}",
        f"hydra.run.dir={tmp_path}", *STAGE2_DEBUG,
    ], cwd=tmp_path, device=device)
    assert any((tmp_path / "checkpoints").glob("*.ckpt"))
    run_eval(tmp_path / "checkpoints" / "latest.ckpt", tmp_path / "eval", device, max_steps=12)


def test_camp_image_finetune(image_zarr, image_memory_ckpt, tmp_path, device):
    run_train([
        "--config-name=train_camp_image_finetune", "task=memory_t_bench/multi_goals_image_camp_finetune",
        f"lstm_checkpoint_path={image_memory_ckpt}", "lstm_hidden_size=16", "freeze_lstm_epochs=1",
        f"task.dataset.zarr_path={image_zarr}", f"training.device={device}",
        f"hydra.run.dir={tmp_path}", *STAGE2_DEBUG,
    ], cwd=tmp_path, device=device)
    assert any((tmp_path / "checkpoints").glob("*.ckpt"))
    run_eval(tmp_path / "checkpoints" / "latest.ckpt", tmp_path / "eval", device, max_steps=12)


def test_dp_image_baseline(image_zarr, tmp_path, device):
    run_train([
        "--config-name=train_dp_image", "task=memory_t_bench/multi_goals_image",
        f"task.dataset.zarr_path={image_zarr}", f"training.device={device}",
        f"hydra.run.dir={tmp_path}", *STAGE2_DEBUG,
    ], cwd=tmp_path, device=device)
    assert any((tmp_path / "checkpoints").glob("*.ckpt"))