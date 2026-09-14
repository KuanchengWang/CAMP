"""Checkpoints from the pre-release code base (memory_diffusion_policy) load."""
import importlib

from omegaconf import OmegaConf

from camp.common.legacy import remap_legacy_cfg, remap_legacy_target


def test_remap_targets():
    assert remap_legacy_target(
        "memory_diffusion_policy.workspace.train_diffusion_unet_hybrid_lstm_finetune_workspace."
        "TrainDiffusionUnetHybridLSTMFinetuneWorkspace"
    ) == "camp.workspace.train_camp_image_finetune_workspace.TrainCAMPImageFinetuneWorkspace"
    assert remap_legacy_target(
        "memory_diffusion_policy.policy.diffusion_unet_hybrid_image_policy_with_obs_action_chunk_lstm_3d_finetune."
        "DiffusionUnetHybridImagePolicyWithObsActionChunkLSTM3DFinetune"
    ) == "camp.policy.camp_image_3d_finetune_policy.CAMPImage3DFinetunePolicy"
    assert remap_legacy_target(
        "memory_diffusion_policy.env_runner.robosuite_pomdp_image_runner.RobosuitePomdpImageRunner"
    ) == "camp.env_runner.memory_manip_image_runner.MemoryManipImageRunner"
    assert remap_legacy_target(
        "memory_diffusion_policy.dataset.robomimic_3d_lstm_image_dataset.Robomimic3DLSTMImageDataset"
    ) == "camp.dataset.memory_manip_memory_pretrain_dataset.MemoryManipMemoryPretrainDataset"
    assert remap_legacy_target(
        "memory_diffusion_policy.env_runner.pusht_image_three_goals_runner.PushTImageThreeGoalsRunner"
    ) == "camp.env_runner.pusht_image_three_goals_runner.PushTImageThreeGoalsRunner"
    # untouched
    assert remap_legacy_target("diffusers.schedulers.scheduling_ddpm.DDPMScheduler") == \
        "diffusers.schedulers.scheduling_ddpm.DDPMScheduler"
    assert remap_legacy_target(3) == 3


def test_remap_cfg_and_targets_resolve():
    import hydra
    cfg = OmegaConf.create({
        "_target_": "memory_diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace.TrainDiffusionUnetHybridWorkspace",
        "policy": {"_target_": "memory_diffusion_policy.policy.diffusion_unet_hybrid_image_policy.DiffusionUnetHybridImagePolicy"},
        "task": {"dataset": {"_target_": "memory_diffusion_policy.dataset.memory_tbench_image_dataset.MemoryTBenchImageDataset",
                             "hf_repo_id": "harrywang01/Memory-T-Bench"},
                 "env_runner": {"_target_": "memory_diffusion_policy.env_runner.pusht_image_two_swap_runner.PushTImageTwoSwapRunner",
                                "n_test": 3}},
    })
    new = remap_legacy_cfg(cfg)
    assert new._target_ == "camp.workspace.train_dp_image_workspace.TrainDPImageWorkspace"
    assert new.policy._target_ == "diffusion_policy.policy.diffusion_unet_hybrid_image_policy.DiffusionUnetHybridImagePolicy"
    assert new.task.dataset._target_ == "camp.dataset.memory_t_image_dataset.MemoryTImageDataset"
    assert new.task.dataset.hf_repo_id == "harrywang01/Memory-T-Bench"
    assert new.task.env_runner.n_test == 3
    for t in [new._target_, new.policy._target_, new.task.dataset._target_, new.task.env_runner._target_]:
        assert callable(hydra.utils.get_class(t)), t


def test_import_aliases_for_pickles():
    import camp  # noqa: F401  (installs the aliases)
    legacy = importlib.import_module("memory_diffusion_policy.model.obs_action_chunk_lstm")
    from camp.model.memory.camp_memory import CAMPMemory
    assert legacy.ObsActionChunkLSTM is CAMPMemory
    norm = importlib.import_module("memory_diffusion_policy.model.common.normalizer")
    from diffusion_policy.model.common.normalizer import LinearNormalizer
    assert norm.LinearNormalizer is LinearNormalizer


def test_remap_pre_rename_fork_targets():
    """Checkpoints from before the memory_diffusion_policy rename name the fork's
    own modules under the upstream package; upstream targets stay untouched."""
    assert remap_legacy_target(
        "diffusion_policy.workspace.train_diffusion_unet_hybrid_lstm_finetune_workspace.TrainDiffusionUnetHybridLSTMFinetuneWorkspace"
    ) == "camp.workspace.train_camp_image_finetune_workspace.TrainCAMPImageFinetuneWorkspace"
    assert remap_legacy_target(
        "diffusion_policy.policy.diffusion_unet_hybrid_image_policy_with_obs_action_chunk_lstm_finetune.DiffusionUnetHybridImagePolicyWithObsActionChunkLSTMFinetune"
    ) == "camp.policy.camp_image_finetune_policy.CAMPImageFinetunePolicy"
    assert remap_legacy_target(
        "diffusion_policy.dataset.obs_action_chunk_lstm_image_finetune_dataset.ObsActionChunkLSTMImageFinetuneDataset"
    ) == "camp.dataset.camp_image_finetune_dataset.CAMPImageFinetuneDataset"
    assert remap_legacy_target(
        "diffusion_policy.env_runner.pusht_image_three_goals_runner.PushTImageThreeGoalsRunner"
    ) == "camp.env_runner.pusht_image_three_goals_runner.PushTImageThreeGoalsRunner"
    for upstream in ["diffusion_policy.policy.diffusion_unet_hybrid_image_policy.DiffusionUnetHybridImagePolicy",
                     "diffusion_policy.model.common.normalizer.LinearNormalizer",
                     "diffusion_policy.env_runner.base_image_runner"]:
        assert remap_legacy_target(upstream) == upstream
    import hydra
    for t in ["camp.workspace.train_camp_image_finetune_workspace.TrainCAMPImageFinetuneWorkspace",
              "camp.policy.camp_image_finetune_policy.CAMPImageFinetunePolicy",
              "camp.env_runner.pusht_image_three_goals_runner.PushTImageThreeGoalsRunner"]:
        assert callable(hydra.utils.get_class(t)), t


def test_stage1_payload_rebuilt_from_stage2_weights(tmp_path):
    """A finetuned Stage-2 checkpoint carries the memory weights; the Stage-1
    payload the policy loads at construction can be rebuilt from them."""
    import torch
    from camp.model.memory.camp_memory_image import CAMPMemoryImage
    from camp.common.checkpoint_util import infer_memory_args_from_state_dict, stage1_payload_from_stage2
    shape_meta = {"obs": {"image": {"shape": [3, 96, 96], "type": "rgb"},
                          "agent_pos": {"shape": [2], "type": "low_dim"}},
                  "action": {"shape": [2]}}
    kw = dict(action_dim=2, hidden_size=16, num_layers=2, use_obs_head=False, use_future_head=False,
              use_past_head=True, past_chunk_H=20, past_abstraction="dct", past_n_bases=8,
              crop_shape=(76, 76), eval_fixed_crop=True, freeze_encoder=True)
    mem = CAMPMemoryImage(shape_meta=shape_meta, **kw)
    sd = {"lstm_model." + k: v for k, v in mem.state_dict().items()}
    sd["model.some_unet_weight"] = torch.zeros(1)
    args = infer_memory_args_from_state_dict(sd, action_dim=2)
    for k in ["hidden_size", "num_layers", "use_past_head", "past_chunk_H", "past_abstraction", "past_n_bases",
              "use_future_head", "use_obs_head"]:
        assert args[k] == kw[k], (k, args[k], kw[k])
    assert args["use_vq"] is False
    payload = stage1_payload_from_stage2(sd, shape_meta, {"crop_shape": [76, 76]})
    torch.save(payload, tmp_path / "best_model.pt")
    loaded = torch.load(tmp_path / "best_model.pt", weights_only=False)
    rebuilt = CAMPMemoryImage(shape_meta=shape_meta, action_dim=2, freeze_encoder=True, eval_fixed_crop=True,
                              **{k: loaded["args"][k] for k in ["hidden_size", "num_layers", "use_obs_head", "use_future_head",
                                                                 "use_past_head", "past_chunk_H", "past_abstraction", "past_n_bases",
                                                                 "use_vq", "crop_shape", "obs_encoder_group_norm", "num_kp"]})
    rebuilt.load_state_dict(loaded["model_state"])  # strict
