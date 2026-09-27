"""Stage-2 (CAMP finetune) dataset for RMBench joint-space control.

Same samples as :class:`MemoryManipCAMPFinetuneDataset`; what changes is how the 14-D joint vector is
normalised and regularised, which closed-loop evaluation in RoboTwin showed to be decisive:

* **Actions are range-normalised to [-1, 1]** (the parent returns an identity normaliser for
  ``abs_action=false``). Raw joint targets in radians exceed [-1, 1], so DDPM's ``clip_sample`` either
  clamps them (+-1 rad) or, when disabled, lets samples diverge under slightly unfamiliar observations.
* **Range floor.** A joint that barely moves in the demonstrations (e.g. 0.015 rad over a whole task)
  would get a gain of 2 / range = 136 from a plain range normaliser, so milliradian execution jitter
  becomes a large out-of-distribution input. Ranges below ``min_range`` are treated as ``min_range``
  (centred), for the joint-state observation and for the action alike.
* **Joint-state noise.** Gaussian noise on the observed joint vector during training, so the policy
  cannot key on exact joint values (an unused arm sits at exactly 0.0 in every demonstration).
* **Image regularisation (optional).** With 50 demonstrations the policy can recognise the episode from
  the current frame and answer memory-dependent decisions without its memory (verified with
  scripts/rmbench/eval/memory_swap_check.py); that shortcut does not survive closed-loop execution.
  Pixel noise, brightness / contrast jitter and whole-image blackout (``image_blackout_prob``) make the
  current frame a less reliable episode fingerprint, so the memory becomes the easier route. They act on
  the policy's image only; the memory's own (pre-encoded) observations stay clean.
"""
from __future__ import annotations

import copy
from typing import Dict

import numpy as np
import torch

from diffusion_policy.common.normalize_util import array_to_stats
from diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer

from camp.dataset.memory_manip_camp_finetune_dataset import MemoryManipCAMPFinetuneDataset


def range_normalizer_with_floor(stat: dict, min_range: float) -> SingleFieldLinearNormalizer:
    lo, hi = stat["min"].astype(np.float32), stat["max"].astype(np.float32)
    rng = np.maximum(hi - lo, np.float32(min_range))
    scale = 2.0 / rng
    offset = -scale * (lo + hi) / 2.0                     # centre of the data range -> 0
    return SingleFieldLinearNormalizer.create_manual(scale=scale, offset=offset, input_stats_dict=stat)


class RMBenchCAMPFinetuneDataset(MemoryManipCAMPFinetuneDataset):
    def __init__(self, *args, min_range: float = 0.4, joint_noise_std: float = 0.005,
                 joint_key: str = "joint_pos", image_key: str = "head_camera_image",
                 image_noise_std: float = 0.0, brightness_jitter: float = 0.0, contrast_jitter: float = 0.0,
                 image_blackout_prob: float = 0.0, **kwargs):
        self.min_range = float(min_range)
        self.joint_noise_std = float(joint_noise_std)
        self.joint_key = joint_key
        self.image_key = image_key
        self.image_noise_std = float(image_noise_std)
        self.brightness_jitter = float(brightness_jitter)
        self.contrast_jitter = float(contrast_jitter)
        self.image_blackout_prob = float(image_blackout_prob)
        self._augment = True
        super().__init__(*args, **kwargs)

    def get_validation_dataset(self):
        val = super().get_validation_dataset()
        val._augment = False
        return val

    def get_normalizer(self, **kwargs):
        normalizer = super().get_normalizer(**kwargs)
        normalizer["action"] = range_normalizer_with_floor(array_to_stats(self.replay_buffer["action"]), self.min_range)
        normalizer[self.joint_key] = range_normalizer_with_floor(
            array_to_stats(self.replay_buffer[self.joint_key]), self.min_range)
        return normalizer

    def __getitem__(self, idx: int) -> Dict:
        item = super().__getitem__(idx)
        if not self._augment:
            return item
        obs = dict(item["obs"])
        if self.joint_noise_std > 0:
            j = obs[self.joint_key]
            obs[self.joint_key] = j + torch.randn_like(j) * self.joint_noise_std
        if self.image_key in obs and (self.image_noise_std > 0 or self.brightness_jitter > 0
                                      or self.contrast_jitter > 0 or self.image_blackout_prob > 0):
            im = obs[self.image_key]                                        # (To, C, H, W) in [0, 1]
            if self.image_blackout_prob > 0 and torch.rand(()) < self.image_blackout_prob:
                im = torch.zeros_like(im)
            else:
                if self.contrast_jitter > 0:
                    c = 1.0 + (torch.rand(()) * 2 - 1) * self.contrast_jitter
                    m = im.mean(dim=(-3, -2, -1), keepdim=True)
                    im = (im - m) * c + m
                if self.brightness_jitter > 0:
                    im = im + (torch.rand(()) * 2 - 1) * self.brightness_jitter
                if self.image_noise_std > 0:
                    im = im + torch.randn_like(im) * self.image_noise_std
                im = im.clamp(0.0, 1.0)
            obs[self.image_key] = im
        return dict(item, obs=obs)
