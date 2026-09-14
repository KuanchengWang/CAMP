"""
Generic env runner for the memory_manip_bench "vision" tasks (vanilla Diffusion
Policy rollout eval): UncoverBlockVisionHard / FruitSwapEasy / InsertPegVision /
ButtonLightbulbVision / LegoStackingVision / FindSodaVision / ...

This is the memory_manip_bench analogue of upstream diffusion_policy's
``RobomimicImageRunner``.  It

  * reads the env metadata (env name, ``env_kwargs``, controller config, camera
    names/sizes, ...) from the training hdf5's ``data`` group attrs -- so the
    rollout env matches exactly the env the demos were collected with;
  * when ``abs_action`` it switches the OSC arm controller to
    ``input_type="absolute"`` so the policy's decoded 7-dim
    ``[goal_pos(3), goal_axisangle(3), gripper(1)]`` action is interpreted as an
    absolute goal pose (the policy itself outputs the 10-dim rot6d form;
    ``MemoryManipImageWrapper`` does the rot6d->axisangle decode);
  * wraps every env as
    ``MultiStepWrapper(VideoRecordingWrapper(MemoryManipImageWrapper(...)))``
    and runs ``n_train`` + ``n_test`` seed-reset rollouts in parallel
    (``AsyncVectorEnv``);
  * reward is sparse 0/1; per-rollout score = ``max`` reward over the episode
    (1.0 iff the task was ever solved).  Returns ``train/mean_score`` and
    ``test/mean_score`` plus per-seed reward/success/video entries, exactly the
    shape ``TrainDPImageWorkspace`` expects (the topk monitor key is
    ``test_mean_score``).

``rollout_mode``: ``"wandb"`` (log videos to W&B) or ``"local"`` (move videos to
``<output_dir>/epoch_<e>_rollout/`` and skip the upload).
"""

import collections
import gc
import importlib
import json
import math
import os
import pathlib
import shutil

import dill
import h5py
import numpy as np
import torch
import tqdm
import wandb
import wandb.sdk.data_types.video as wv
from camp.common.run_id import generate_id

from diffusion_policy.gym_util.async_vector_env import AsyncVectorEnv
from diffusion_policy.common.pytorch_util import dict_apply

from camp.gym_util.multistep_wrapper import MultiStepWrapper
from camp.gym_util.video_recording_wrapper import (
    VideoRecordingWrapper, VideoRecorder,
)
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from camp.env.memory_manip_image_wrapper import (
    MemoryManipImageWrapper,
)


# memory_manip_bench registers an env with `robosuite.make()` simply by *importing*
# the module that defines it (the metaclass calls `register_env`).  Map the
# robomimic-style `env_name` -> the module to import.
_ENV_MODULES = {
    "UncoverBlockVisionHard": "memory_manip_bench.envs.uncover_block_vision_hard",
    "FruitSwapVision":        "memory_manip_bench.envs.fruit_swap_vision",
    "FruitSwapEasy":          "memory_manip_bench.envs.fruit_swap_easy",
    "InsertPegVision":        "memory_manip_bench.envs.insert_peg_vision",
    "ButtonLightbulbVision":  "memory_manip_bench.envs.button_lightbulb_vision",
    "LegoStackingVision":     "memory_manip_bench.envs.lego_stacking_vision",
    "FindSodaVision":         "memory_manip_bench.envs.find_soda_vision",
    "OpenDoorsVision":        "memory_manip_bench.envs.open_doors_vision",
}


def _patch_controller_for_abs(controller_configs):
    """In-place: set every OSC arm body-part to ``input_type="absolute"``.
    Handles both the flattened (``body_parts.right``) and nested
    (``body_parts.arms.right``) layouts robosuite accepts."""
    if not isinstance(controller_configs, dict):
        return controller_configs
    bp = controller_configs.get("body_parts", {})

    def _walk(node):
        if not isinstance(node, dict):
            return
        if "input_type" in node:
            node["input_type"] = "absolute"
        for v in node.values():
            _walk(v)
    # only walk the arm parts (right/left and the `arms` sub-dict), not torso etc.
    for k, v in bp.items():
        if k in ("right", "left", "arms"):
            _walk(v)
    return controller_configs


def _read_env_meta(dataset_path):
    dataset_path = os.path.expanduser(dataset_path)
    with h5py.File(dataset_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
    return env_args


def _make_env(env_name, env_kwargs):
    import inspect
    import robosuite
    from robosuite.environments.base import REGISTERED_ENVS
    if env_name in _ENV_MODULES:
        importlib.import_module(_ENV_MODULES[env_name])  # registers via metaclass
    cls = REGISTERED_ENVS[env_name]
    # memory_manip_bench env classes have explicit (non-**kwargs) signatures, while
    # the hdf5's env_kwargs may carry robomimic-isms the class doesn't take
    # (e.g. `reward_shaping`). Keep only the kwargs the constructor accepts.
    sig = inspect.signature(cls.__init__)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if not has_var_kw:
        accepted = set(sig.parameters) - {"self"}
        env_kwargs = {k: v for k, v in env_kwargs.items() if k in accepted}
    import memory_manip_bench
    return memory_manip_bench.make_env(env_name, **env_kwargs)


class MemoryManipImageRunner(BaseImageRunner):
    def __init__(
        self,
        output_dir,
        dataset_path,
        shape_meta: dict,
        env_name=None,                 # default: read from the hdf5's env_args
        n_train=4,
        n_train_vis=2,
        train_start_seed=0,
        n_test=20,
        n_test_vis=4,
        test_start_seed=100000,
        max_steps=700,
        n_obs_steps=2,
        n_action_steps=8,
        render_obs_key="agentview_image",
        fps=10,
        crf=22,
        past_action=False,
        abs_action=True,
        rotation_rep="rotation_6d",
        default_orientation_axisangle=None,   # only used when rotation_rep='none'
        camera_height=None,            # override the hdf5's camera render size (None -> keep)
        camera_width=None,
        robosuite_fps=20,
        tqdm_interval_sec=5.0,
        n_envs=None,
        rollout_mode="wandb",
        mp_context="spawn",            # robosuite's MuJoCo/EGL renderer breaks across fork(); use spawn
        record_for_viz=False,          # capture per-env (gt_action, lstm-past-reconstruction) for the rollout viz
    ):
        super().__init__(output_dir)
        self.record_for_viz = bool(record_for_viz)
        self._recorded_trajectories = []
        self.dataset_path = dataset_path
        if rollout_mode not in ("wandb", "local"):
            raise ValueError(f"Unknown rollout_mode={rollout_mode!r}.")

        env_args = _read_env_meta(dataset_path)
        if env_name is None:
            env_name = env_args["env_name"]
        env_kwargs = dict(env_args.get("env_kwargs", {}))

        # ---- normalise env_kwargs for headless image-obs rollout ----
        env_kwargs["has_renderer"] = False
        env_kwargs["has_offscreen_renderer"] = True
        env_kwargs["use_camera_obs"] = True
        env_kwargs["hard_reset"] = False           # robosuite hard-reset OOMs with many envs
        env_kwargs["render_gpu_device_id"] = env_kwargs.get("render_gpu_device_id", -1)
        # make sure the cameras the policy needs are rendered
        cam_names = list(env_kwargs.get("camera_names", ("agentview", "robot0_eye_in_hand")))
        for k, a in shape_meta["obs"].items():
            if a.get("type", "low_dim") == "rgb":
                cam = k[:-len("_image")] if k.endswith("_image") else k
                if cam not in cam_names:
                    cam_names.append(cam)
        env_kwargs["camera_names"] = tuple(cam_names)
        if camera_height is not None:
            env_kwargs["camera_heights"] = int(camera_height)
        if camera_width is not None:
            env_kwargs["camera_widths"] = int(camera_width)
        if abs_action:
            env_kwargs["controller_configs"] = _patch_controller_for_abs(
                env_kwargs.get("controller_configs"))

        # render-less variant for AsyncVectorEnv space probing (the OpenGL
        # context can only be created once per process; the dummy must not
        # create one).  The wrapper builds its spaces purely from shape_meta,
        # so a camera-less env is fine here.
        dummy_env_kwargs = dict(env_kwargs)
        dummy_env_kwargs["has_offscreen_renderer"] = False
        dummy_env_kwargs["use_camera_obs"] = False

        if n_envs is None:
            n_envs = n_train + n_test
        steps_per_render = max(int(robosuite_fps) // int(fps), 1)

        def _video_recorder():
            return VideoRecorder.create_h264(
                fps=fps, codec="h264", input_pix_fmt="rgb24",
                crf=crf, thread_type="FRAME", thread_count=1)

        def env_fn():
            return MultiStepWrapper(
                VideoRecordingWrapper(
                    MemoryManipImageWrapper(
                        env=_make_env(env_name, dict(env_kwargs)),
                        shape_meta=shape_meta,
                        render_obs_key=render_obs_key,
                        abs_action=abs_action,
                        rotation_rep=rotation_rep,
                        default_orientation_axisangle=default_orientation_axisangle,
                    ),
                    video_recoder=_video_recorder(),
                    file_path=None,
                    steps_per_render=steps_per_render,
                ),
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps,
            )

        def dummy_env_fn():
            return MultiStepWrapper(
                VideoRecordingWrapper(
                    MemoryManipImageWrapper(
                        env=_make_env(env_name, dict(dummy_env_kwargs)),
                        shape_meta=shape_meta,
                        render_obs_key=render_obs_key,
                        abs_action=abs_action,
                        rotation_rep=rotation_rep,
                        default_orientation_axisangle=default_orientation_axisangle,
                    ),
                    video_recoder=_video_recorder(),
                    file_path=None,
                    steps_per_render=steps_per_render,
                ),
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps,
            )

        env_fns = [env_fn] * n_envs
        env_seeds = []
        env_prefixs = []
        env_init_fn_dills = []

        def _make_init_fn(seed, enable_render):
            def init_fn(env, seed=seed, enable_render=enable_render):
                assert isinstance(env.env, VideoRecordingWrapper)
                env.env.video_recoder.stop()
                env.env.file_path = None
                if enable_render:
                    filename = pathlib.Path(output_dir).joinpath(
                        "media", generate_id() + ".mp4")
                    filename.parent.mkdir(parents=False, exist_ok=True)
                    env.env.file_path = str(filename)
                assert isinstance(env, MultiStepWrapper)
                env.seed(seed)
            return init_fn

        for i in range(n_train):
            seed = train_start_seed + i
            env_seeds.append(seed)
            env_prefixs.append("train/")
            env_init_fn_dills.append(dill.dumps(_make_init_fn(seed, i < n_train_vis)))
        for i in range(n_test):
            seed = test_start_seed + i
            env_seeds.append(seed)
            env_prefixs.append("test/")
            env_init_fn_dills.append(dill.dumps(_make_init_fn(seed, i < n_test_vis)))

        # robosuite renders MuJoCo scenes through an EGL context, which cannot
        # be (re)created in a fork()ed child (EGL_BAD_ALLOC) -- so the worker
        # processes must be spawned, not forked.
        env = AsyncVectorEnv(env_fns, dummy_env_fn=dummy_env_fn, context=mp_context)

        self.env_name = env_name
        self.env = env
        self.env_fns = env_fns
        self.env_seeds = env_seeds
        self.env_prefixs = env_prefixs
        self.env_init_fn_dills = env_init_fn_dills
        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.past_action = past_action
        self.abs_action = abs_action
        self.max_steps = max_steps
        self.tqdm_interval_sec = tqdm_interval_sec
        self.rollout_mode = rollout_mode

    # ------------------------------------------------------------------
    def run(self, policy: BaseImagePolicy, epoch: int = 0):
        device = policy.device
        env = self.env

        n_envs = len(self.env_fns)
        n_inits = len(self.env_init_fn_dills)
        n_chunks = math.ceil(n_inits / n_envs)

        all_video_paths = [None] * n_inits
        all_rewards = [None] * n_inits

        local_video_dir = None
        if self.rollout_mode == "local":
            local_video_dir = pathlib.Path(self.output_dir) / f"epoch_{epoch}_rollout"
            local_video_dir.mkdir(parents=True, exist_ok=True)

        # Per-run reset of the trajectory cache (only populated when
        # record_for_viz=True AND the policy exposes
        # extract_current_past_reconstruction). See get_recorded_trajectories().
        self._recorded_trajectories = []
        record_viz = bool(self.record_for_viz) and hasattr(
            policy, "extract_current_past_reconstruction")

        for chunk_idx in range(n_chunks):
            start = chunk_idx * n_envs
            end = min(n_inits, start + n_envs)
            this_global_slice = slice(start, end)
            this_n_active_envs = end - start
            this_local_slice = slice(0, this_n_active_envs)

            this_init_fns = self.env_init_fn_dills[this_global_slice]
            n_diff = n_envs - len(this_init_fns)
            if n_diff > 0:
                this_init_fns.extend([self.env_init_fn_dills[0]] * n_diff)
            assert len(this_init_fns) == n_envs

            env.call_each("run_dill_function", args_list=[(x,) for x in this_init_fns])

            obs = env.reset()
            past_action = None
            policy.reset()
            # Per-env trajectory buffers (only used when record_viz).
            gt_action_per_env = [[] for _ in range(n_envs)]      # list of (action_dim,) np arrays
            eef_world_per_env = [[] for _ in range(n_envs)]      # list of (3,) np arrays — for Kabsch base->world fit during PDF gen
            snapshots_per_env = [[] for _ in range(n_envs)]      # list of {'t', 'past_pred_cont', 'past_pred_grip'}
            env_done_flags = [False] * n_envs
            step_counter_per_env = [0] * n_envs

            pbar = tqdm.tqdm(
                total=self.max_steps,
                desc=f"Eval {self.env_name} {chunk_idx + 1}/{n_chunks}",
                leave=False, mininterval=self.tqdm_interval_sec,
            )
            done = False
            while not done:
                np_obs_dict = dict(obs)
                if self.past_action and (past_action is not None):
                    np_obs_dict["past_action"] = past_action[
                        :, -(self.n_obs_steps - 1):].astype(np.float32)

                obs_dict = dict_apply(
                    np_obs_dict, lambda x: torch.from_numpy(x).to(device=device))
                with torch.no_grad():
                    action_dict = policy.predict_action(obs_dict)
                np_action_dict = dict_apply(
                    action_dict, lambda x: x.detach().to("cpu").numpy())
                action = np_action_dict["action"]
                if not np.all(np.isfinite(action)):
                    raise RuntimeError(f"NaN/Inf action from policy: {action}")

                obs, reward, done, info = env.step(action)
                done_all = np.all(done)
                past_action = action

                # ---- Optional rollout-viz recording ----
                # Snapshot per-env GT action history + the LSTM's current
                # past-reconstruction. Snapshots are taken once per DP decision
                # (i.e. per outer env.step), AFTER stepping the env so the
                # policy's hidden state reflects everything up to step T_b. The
                # buffers stop growing for an env once it has reported done.
                if record_viz:
                    # GT actions: append every sub-action that was just executed.
                    # Also capture the eef_world_pos (from the post-step obs) so the
                    # PDF generator can Kabsch-fit a constant base->world transform
                    # later — the per-step pair (action_xyz_in_base, eef_world)
                    # is what aligns the goal_pos trajectory to the camera frame.
                    obs_eef = obs.get("robot0_eef_pos", None)        # (n_envs, n_obs_steps, 3) or None
                    for ei in range(n_envs):
                        if not env_done_flags[ei]:
                            for sub in range(action.shape[1]):
                                gt_action_per_env[ei].append(np.asarray(action[ei, sub]).copy())
                            step_counter_per_env[ei] += action.shape[1]
                            if obs_eef is not None:
                                # MultiStepWrapper returns the last n_obs_steps obs;
                                # take the most recent one as the post-step eef pose.
                                last_eef = np.asarray(obs_eef[ei, -1], dtype=np.float32)
                                # one eef sample per sub-step keeps the gpos<->eef
                                # array lengths equal for Kabsch.
                                for sub in range(action.shape[1]):
                                    eef_world_per_env[ei].append(last_eef.copy())
                    # Past reconstruction at the current hidden state (one
                    # call yields the recon for all envs at once).
                    try:
                        past_cont, past_grip = policy.extract_current_past_reconstruction()
                    except Exception as e:
                        past_cont, past_grip = None, None
                        print(f"[rollout_viz] skipping snapshot at this step: {e!r}")
                    past_cont_np = past_cont.detach().cpu().numpy() if past_cont is not None else None
                    past_grip_np = past_grip.detach().cpu().numpy() if past_grip is not None else None
                    for ei in range(n_envs):
                        if env_done_flags[ei]:
                            continue
                        snap = {"t": step_counter_per_env[ei]}
                        snap["past_pred_cont"] = (
                            past_cont_np[ei] if past_cont_np is not None else None)
                        snap["past_pred_grip"] = (
                            past_grip_np[ei] if past_grip_np is not None else None)
                        snapshots_per_env[ei].append(snap)
                    # Latch done flags AFTER this step's snapshot.
                    for ei in range(n_envs):
                        if not env_done_flags[ei] and bool(np.atleast_1d(done)[ei]):
                            env_done_flags[ei] = True

                # When the policy is an LSTM-conditioned variant that wants to
                # see *every* control-step's obs (not just one per DP decision),
                # let it consume the MultiStepWrapper's intermediate-obs buffer
                # before the next predict_action call. The policy advances its
                # own LSTM hidden state internally; the next predict_action will
                # then take the prepared hidden state straight off the shelf.
                if (not done_all
                        and getattr(policy, "_feed_intermediate_obs", False)):
                    intermediate_obs_list = env.call("get_intermediate_obs_dict")
                    first_valid = next(
                        (r for r in intermediate_obs_list if r is not None), None)
                    if first_valid is not None:
                        stacked = {}
                        for key in first_valid.keys():
                            stacked[key] = np.stack([
                                r[key] if r is not None
                                else np.zeros_like(first_valid[key])
                                for r in intermediate_obs_list])
                        intermediate_obs_torch = dict_apply(
                            stacked,
                            lambda x: torch.from_numpy(x).to(device=device))
                        actions_torch = torch.from_numpy(action).to(
                            device=device, dtype=torch.float32)
                        with torch.no_grad():
                            policy.update_lstm_with_intermediates(
                                intermediate_obs_torch, actions_torch)

                done = done_all
                pbar.update(action.shape[1])
            pbar.close()

            chunk_paths = env.render()[this_local_slice]
            all_video_paths[this_global_slice] = chunk_paths
            all_rewards[this_global_slice] = env.call("get_attr", "reward")[this_local_slice]

            # Pack the recorded buffers into the global trajectory cache.
            if record_viz:
                for local_idx in range(this_n_active_envs):
                    global_idx = start + local_idx
                    gt_arr = (np.asarray(gt_action_per_env[local_idx], dtype=np.float32)
                              if gt_action_per_env[local_idx] else np.zeros((0,), dtype=np.float32))
                    eef_arr = (np.asarray(eef_world_per_env[local_idx], dtype=np.float32)
                               if eef_world_per_env[local_idx] else np.zeros((0, 3), dtype=np.float32))
                    self._recorded_trajectories.append({
                        "seed": int(self.env_seeds[global_idx]),
                        "prefix": self.env_prefixs[global_idx],
                        "gt_actions": gt_arr,
                        "eef_world": eef_arr,
                        "snapshots": snapshots_per_env[local_idx],
                    })

            if self.rollout_mode == "local":
                for j, vp in enumerate(chunk_paths):
                    if vp is None:
                        continue
                    global_i = start + j
                    src = pathlib.Path(vp)
                    if src.exists():
                        tag = self.env_prefixs[global_i].rstrip("/").replace("/", "_") or "env"
                        dest = local_video_dir / f"{tag}_seed_{self.env_seeds[global_i]}{src.suffix}"
                        try:
                            shutil.move(str(src), str(dest))
                        except Exception as e:
                            print(f"[rollout_mode=local] failed to move {src} -> {dest}: {e}")
                    all_video_paths[global_i] = None
                gc.collect()
                if torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass

        _ = env.reset()

        max_rewards = collections.defaultdict(list)
        log_data = dict()
        for i in range(n_inits):
            seed = self.env_seeds[i]
            prefix = self.env_prefixs[i]
            max_reward = float(np.max(all_rewards[i]))
            success = 1.0 if max_reward >= 1.0 else 0.0
            max_rewards[prefix].append(success)
            log_data[prefix + f"sim_max_reward_{seed}"] = max_reward
            log_data[prefix + f"sim_success_{seed}"] = success

            video_path = all_video_paths[i]
            if video_path is not None and self.rollout_mode == "wandb":
                log_data[prefix + f"sim_video_{seed}"] = wandb.Video(video_path)

        for prefix, value in max_rewards.items():
            log_data[prefix + "mean_score"] = float(np.mean(value))

        return log_data

    def get_recorded_trajectories(self):
        """Return the per-env trajectory cache from the most recent ``run()``
        call. Populated only when this runner was constructed with
        ``record_for_viz=True`` AND the policy implements
        ``extract_current_past_reconstruction``. Each entry is a dict with
        keys ``seed``, ``prefix``, ``gt_actions`` (T_b, action_dim) np array,
        ``snapshots`` (list of {'t', 'past_pred_cont', 'past_pred_grip'})."""
        return list(self._recorded_trajectories)
