"""Env runner that runs no rollouts.

For benchmarks whose simulator is not part of this image (RMBench / RoboTwin 2.0),
training uses validation loss for checkpoint selection (``checkpoint.topk``) and
rollouts happen afterwards in the benchmark's own evaluator. ``training.rollout_every``
should be 0 so the workspace never calls this runner; it exists so task configs keep a
valid ``env_runner`` target.
"""
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner


class NoopRunner(BaseImageRunner):
    def __init__(self, output_dir, **kwargs):
        super().__init__(output_dir)
        self.env_fns, self.env_init_fn_dills, self.max_steps = [], [], int(kwargs.get("max_steps", 0))

    def run(self, policy, epoch=None):
        return {}
