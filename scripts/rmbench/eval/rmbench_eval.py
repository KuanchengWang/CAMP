#!/usr/bin/env python
"""Parallel RMBench evaluation for CAMP, faithful to RMBench's ``script/eval_policy.py``.

RMBench protocol (reproduced here):
  * task config ``demo_clean`` (aloha-agilex, LargeView cameras, no domain randomisation);
  * evaluation seeds start at ``100000 * (1 + seed)`` (seed=0 -> 100000); a seed is used only if the
    scripted expert solves it (``plan_success and check_success()``), unstable scenes are skipped;
    the first 100 such seeds are the test set;
  * the policy acts through ``TASK_ENV.take_action`` (qpos) until success or the task's step limit
    in ``task_config/_eval_step_limit.yml``; success rate = successes / 100.

What is different is only *how* it is scheduled, not what is measured:
  * the expert check depends on (task, seed) only, so ``seeds`` runs it once per task and caches the
    100 valid seeds; every checkpoint is then evaluated on exactly the seeds RMBench would pick;
  * ``eval`` shards those seeds over worker processes / GPUs, is resumable, renders only the head
    camera the policy consumes (unused wrist / third-view cameras and videos are off) and skips
    loading the expert's CuRobo planners in policy workers.

Run inside the ``camp-rmbench`` image with the RMBench repo as working directory.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

START_SEED = 100000


# ----------------------------------------------------------------------------- shared helpers
def setup_paths():
    sys.path[:0] = ["./", "./policy", "./description/utils"]


def build_args(task_name: str, task_config: str = "demo_clean", fast_render: bool = True, video_dir=None) -> dict:
    """Same construction as ``script/eval_policy.py::main`` (kept line-for-line equivalent)."""
    import yaml
    from envs import CONFIGS_PATH

    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    args["task_name"], args["task_config"] = task_name, task_config
    embodiment_type = args.get("embodiment")
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        emb = yaml.load(f.read(), Loader=yaml.FullLoader)
    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        cam = yaml.load(f.read(), Loader=yaml.FullLoader)
    head = args["camera"]["head_camera_type"]
    args["head_camera_h"], args["head_camera_w"] = cam[head]["h"], cam[head]["w"]
    assert len(embodiment_type) == 1, "RMBench uses the dual-arm aloha-agilex embodiment"
    robot_file = emb[embodiment_type[0]]["file_path"]
    args["left_robot_file"] = args["right_robot_file"] = robot_file
    args["dual_arm_embodied"] = True
    with open(os.path.join(robot_file, "config.yml"), "r", encoding="utf-8") as f:
        ecfg = yaml.load(f.read(), Loader=yaml.FullLoader)
    args["left_embodiment_config"] = args["right_embodiment_config"] = ecfg
    args["eval_mode"] = True
    args["render_freq"] = 0
    args["eval_video_log"] = video_dir is not None
    if video_dir is not None:
        args["eval_video_save_dir"] = Path(video_dir)
    if fast_render:   # observation-side only: scene, physics, seeds, limits and success checks are untouched
        args["camera"]["collect_wrist_camera"] = False
        args["data_type"]["third_view"] = video_dir is not None
        args["data_type"]["endpose"] = False
    args["_video_size"] = f'{cam[head]["w"]}x{cam[head]["h"]}'
    return args


def make_env(task_name: str):
    import importlib
    cls = getattr(importlib.import_module(f"envs.{task_name}"), task_name)
    if os.environ.get("CAMP_STRICT_SUCCESS") == "1":
        patch_strict_success(task_name, cls)
    return cls()


# battery_try's own check only tests the batteries' xy (2 cm) and orientation, so a battery held in the air above the
# slot counts as inserted. Seated batteries rest at z = 0.767-0.770 (scripted expert); strict = also seated + released.
STRICT_BATTERY_Z = 0.78


def patch_strict_success(task_name: str, cls):
    """CAMP_STRICT_SUCCESS=1: success must also be physically complete (only battery_try needs it)."""
    if task_name != "battery_try" or getattr(cls, "_strict_patched", False):
        return
    official = cls.check_success

    def check_success(self):
        if not official(self):
            return False
        return (self.battery1.get_pose().p[2] < STRICT_BATTERY_Z and self.battery2.get_pose().p[2] < STRICT_BATTERY_Z
                and self.is_left_gripper_open() and self.is_right_gripper_open())
    cls.check_success = check_success
    cls._strict_patched = True


def patch_topp_only_planner():
    """Policy rollouts need only mplib's TOPP (used inside take_action); skip the expert's CuRobo planners."""
    from envs.robot import robot as robot_mod
    from envs.robot.planner import MplibPlanner

    def set_planner(self, scene=None):
        self.communication_flag = False
        if self.need_topp:
            self.left_mplib_planner = MplibPlanner(self.left_urdf_path, self.left_srdf_path, self.left_move_group,
                                                   self.left_entity_origion_pose, self.left_entity,
                                                   self.left_planner_type, scene)
            if self.is_dual_arm:
                self.right_mplib_planner = MplibPlanner(self.right_urdf_path, self.right_srdf_path,
                                                        self.right_move_group, self.right_entity_origion_pose,
                                                        self.right_entity, self.right_planner_type, scene)
        # scene setup opens the grippers through <planner>.plan_grippers, which is the same 200-step
        # linear interpolation in MplibPlanner and CuroboPlanner
        self.left_planner = self.left_mplib_planner
        if self.is_dual_arm:
            self.right_planner = self.right_mplib_planner

    robot_mod.Robot.set_planner = set_planner


def jsonable(x):
    import numpy as np
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x if isinstance(x, (str, int, float, bool)) or x is None else str(x)


def done_seeds(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line); out[int(r["seed"])] = r
            except Exception:
                pass
    return out


# ----------------------------------------------------------------------------- workers
def worker_seeds(a):
    setup_paths()
    from envs.utils.create_actor import UnStableError
    args = build_args(a.task, fast_render=True)
    env = make_env(a.task)
    out = Path(a.shard); have = done_seeds(out)
    todo = [s for s in json.loads(a.seeds) if s not in have]
    with open(out, "a") as fh:
        for n, seed in enumerate(todo):
            t0 = time.time(); rec = {"seed": seed, "valid": False, "why": ""}
            try:
                env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
                info = env.play_once()
                rec["valid"] = bool(env.plan_success and env.check_success())
                rec["why"] = "ok" if rec["valid"] else "expert_failed"
                rec["info"] = jsonable(info.get("info", {})) if isinstance(info, dict) else {}
            except UnStableError:
                rec["why"] = "unstable"
            except Exception as e:  # same as RMBench: any error -> skip the seed
                rec["why"] = f"error: {type(e).__name__}: {e}"[:300]
            try:
                env.close_env(clear_cache=((n + 1) % 5 == 0))
            except Exception:
                pass
            rec["sec"] = round(time.time() - t0, 1)
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(f"[seeds {a.task}] seed {seed}: {rec['why']} ({rec['sec']}s)", flush=True)


def worker_eval(a):
    setup_paths()
    patch_topp_only_planner()
    import importlib
    import numpy as np
    pol = importlib.import_module("CAMP")
    seeds_info = json.loads(Path(a.seed_file).read_text())
    my = json.loads(a.seeds)                         # [[episode_id, seed], ...]
    out = Path(a.shard); have = done_seeds(out)
    todo = [(i, s) for i, s in my if s not in have]
    if not todo:
        return
    model = pol.get_model({"task_name": a.task, "ckpt_setting": a.ckpt, "ckpt_root": a.ckpt_root,
                           "stage1_root": a.stage1_root, "device": "cuda:0"})
    env = make_env(a.task)
    try:
        from generate_episode_instructions import generate_episode_descriptions
    except Exception:
        generate_episode_descriptions = None
    with open(out, "a") as fh:
        for n, (ep_id, seed) in enumerate(todo):
            video_dir = a.video_dir if (a.video_dir and ep_id < a.video_episodes) else None
            args = build_args(a.task, fast_render=True, video_dir=video_dir)
            t0 = time.time()
            env.setup_demo(now_ep_num=ep_id, seed=seed, is_test=True, **args)
            instruction = ""
            try:
                info = seeds_info.get("info", {}).get(str(seed))
                if generate_episode_descriptions is not None and info is not None:
                    res = generate_episode_descriptions(a.task, [info], 100)
                    instruction = str(np.random.choice(res[0][a.instruction_type]))
            except Exception:
                instruction = ""
            env.set_instruction(instruction=instruction)
            ffmpeg = None
            if video_dir is not None and env.eval_video_path is not None:
                ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                                           "-video_size", args["_video_size"], "-framerate", "10", "-i", "-",
                                           "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "23",
                                           f"{env.eval_video_path}/episode{ep_id}_seed{seed}.mp4"], stdin=subprocess.PIPE)
                env._set_eval_video_ffmpeg(ffmpeg)
            pol.reset_model(model)
            succ, n_dec = False, 0
            while env.take_action_cnt < env.step_lim:
                observation = model.next_observation if model.next_observation is not None else env.get_obs()
                pol.eval(env, model, observation); n_dec += 1
                if env.eval_success:
                    succ = True
                    break
            if ffmpeg is not None:
                env._del_eval_video_ffmpeg()
            rec = {"episode_id": ep_id, "seed": seed, "success": bool(succ), "steps": int(env.take_action_cnt),
                   "step_lim": int(env.step_lim), "max_reward": float(getattr(env, "max_reward", 0) or 0),
                   "decisions": n_dec, "sec": round(time.time() - t0, 1)}
            env.close_env(clear_cache=((n + 1) % args["clear_cache_freq"] == 0))
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(f"[eval {a.task} {a.ckpt}] ep {ep_id} seed {seed}: {'SUCCESS' if succ else 'fail'} "
                  f"steps {rec['steps']}/{rec['step_lim']} ({rec['sec']}s)", flush=True)


# ----------------------------------------------------------------------------- masters
def spawn(mode, a, assignments, shard_dir: Path, extra):
    shard_dir.mkdir(parents=True, exist_ok=True)
    gpus = [g for g in a.gpus.split(",") if g != ""]
    procs = []
    for k, items in enumerate(assignments):
        if not items:
            continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[k % len(gpus)], OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   PYTHONWARNINGS="ignore")
        cmd = [sys.executable, os.path.abspath(__file__), mode, "--task", a.task, "--seeds", json.dumps(items),
               "--shard", str(shard_dir / f"worker_{k:02d}.jsonl")] + extra
        log = open(shard_dir / f"worker_{k:02d}.log", "a")
        procs.append((k, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)))
        time.sleep(a.stagger)
    for k, p in procs:
        rc = p.wait()
        if rc != 0:
            print(f"[master] worker {k} exited rc={rc} (see {shard_dir}/worker_{k:02d}.log)", flush=True)


def collect(shard_dir: Path) -> dict:
    out = {}
    for f in sorted(shard_dir.glob("worker_*.jsonl")):
        out.update(done_seeds(f))
    return out


def master_seeds(a):
    out_file = Path(a.out) / f"{a.task}.json"
    if out_file.exists() and len(json.loads(out_file.read_text()).get("valid", [])) >= a.num:
        print(f"[seeds] {a.task}: cached ({out_file})"); return
    shard_dir = Path(a.out) / "_shards" / a.task
    nxt, block = a.start, int(a.num * 1.25)
    while True:
        res = collect(shard_dir)
        checked = sorted(res)
        # valid seeds in ascending order, only counting the contiguous prefix that is fully checked
        upto = a.start
        while upto in res:
            upto += 1
        valid = [s for s in checked if s < upto and res[s]["valid"]]
        if len(valid) >= a.num:
            valid = valid[:a.num]
            info = {str(s): res[s].get("info", {}) for s in valid}
            stats = {}
            for s in checked:
                if s <= valid[-1]:
                    stats[res[s]["why"].split(":")[0]] = stats.get(res[s]["why"].split(":")[0], 0) + 1
            out_file.write_text(json.dumps({"task": a.task, "start": a.start, "valid": valid, "checked_until": valid[-1],
                                            "stats": stats, "info": info}, indent=1))
            print(f"[seeds] {a.task}: {a.num} valid seeds in [{a.start}, {valid[-1]}]  {stats}"); return
        nxt = max(nxt, upto)
        todo = [s for s in range(a.start, nxt + block) if s not in res]
        assignments = [todo[k::a.workers] for k in range(a.workers)]
        print(f"[seeds] {a.task}: {len(valid)} valid so far, checking {len(todo)} more seeds with {a.workers} workers", flush=True)
        spawn("_worker_seeds", a, assignments, shard_dir, [])
        nxt += block; block = max(8, int((a.num - len(valid)) * 1.5))


def master_eval(a):
    seed_file = Path(a.seed_dir) / f"{a.task}.json"
    seeds = json.loads(seed_file.read_text())["valid"][:a.episodes]
    out_dir = Path(a.out) / a.task / a.ckpt; shard_dir = out_dir / "shards"
    res = collect(shard_dir)
    todo = [(i, s) for i, s in enumerate(seeds) if s not in res]
    t0 = time.time()
    if todo:
        # longest-first is unknown a priori; interleave so every worker gets a similar mix
        assignments = [todo[k::a.workers] for k in range(a.workers)]
        extra = ["--ckpt", a.ckpt, "--ckpt_root", a.ckpt_root, "--stage1_root", a.stage1_root, "--seed_file", str(seed_file),
                 "--instruction_type", a.instruction_type, "--video_episodes", str(a.video_episodes)]
        if a.video_episodes > 0:
            (out_dir / "videos").mkdir(parents=True, exist_ok=True); extra += ["--video_dir", str(out_dir / "videos")]
        spawn("_worker_eval", a, assignments, shard_dir, extra)
    res = collect(shard_dir)
    eps = [res[s] for s in seeds if s in res]
    n_succ = sum(r["success"] for r in eps)
    summary = {"task": a.task, "ckpt": a.ckpt, "episodes": len(eps), "expected": len(seeds), "successes": n_succ,
               "success_rate": n_succ / max(1, len(eps)), "mean_steps": sum(r["steps"] for r in eps) / max(1, len(eps)),
               "wall_sec": round(time.time() - t0, 1), "protocol": "RMBench demo_clean, seeds from 100000, expert-validated",
               "episodes_detail": sorted(eps, key=lambda r: r["episode_id"])}
    (out_dir / "results.json").write_text(json.dumps(summary, indent=1))
    with open(out_dir / "eval_log.txt", "w") as f:      # same line format as RMBench
        f.write(f"Eval log for {a.task} | CAMP | demo_clean | {a.ckpt}\n\n")
        for r in summary["episodes_detail"]:
            f.write(f"episode_id={r['episode_id']}, seed={r['seed']}, result={'Success' if r['success'] else 'Fail'}\n")
    with open(out_dir / "_result.txt", "w") as f:
        f.write(f"Instruction Type: {a.instruction_type}\n\nSuccess Rate: {summary['success_rate']}\n")
    print(f"[eval] {a.task} {a.ckpt}: {n_succ}/{len(eps)} = {100 * summary['success_rate']:.1f}%  "
          f"({summary['wall_sec']}s, {len(eps)}/{len(seeds)} episodes)", flush=True)


def check_obs(a):
    """Compare the simulator's first head-camera frame with the training data's first frames (channel order)."""
    setup_paths(); patch_topp_only_planner()
    import h5py, numpy as np
    args = build_args(a.task); env = make_env(a.task)
    env.setup_demo(now_ep_num=0, seed=a.start, is_test=True, **args)
    obs = env.get_obs(); rgb = obs["observation"]["head_camera"]["rgb"].astype(np.float32)
    vec = np.asarray(obs["joint_action"]["vector"]); env.close_env()
    with h5py.File(a.hdf5, "r") as h:
        demos = list(h["data"].keys())[:20]
        ref = np.stack([h[f"data/{d}/obs/head_camera_image"][0] for d in demos]).astype(np.float32)
        jp = np.stack([h[f"data/{d}/obs/joint_pos"][0] for d in demos])
    m_sim, m_ref = rgb.reshape(-1, 3).mean(0), ref.reshape(-1, 3).mean(0)
    d_same, d_swap = np.abs(m_sim - m_ref).sum(), np.abs(m_sim[::-1] - m_ref).sum()
    print(f"sim frame {rgb.shape} channel means {m_sim.round(1)} | dataset {ref.shape[1:]} channel means {m_ref.round(1)}")
    print(f"|diff| same order {d_same:.1f} vs swapped {d_swap:.1f} -> training data is "
          f"{'SWAPPED (use CAMP_SWAP_RB=1)' if d_swap < d_same else 'same order (use CAMP_SWAP_RB=0)'}")
    print(f"sim joint vector {vec.round(3).tolist()}\ndataset joint_pos[0] mean {jp.mean(0).round(3).tolist()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    def common(p):
        p.add_argument("--task", required=True); p.add_argument("--gpus", default="0,1")
        p.add_argument("--workers", type=int, default=12); p.add_argument("--stagger", type=float, default=3.0)
        p.add_argument("--start", type=int, default=START_SEED)
    p = sub.add_parser("seeds"); common(p); p.add_argument("--num", type=int, default=100); p.add_argument("--out", default="/eval/seeds")
    p = sub.add_parser("eval"); common(p)
    p.add_argument("--ckpt", default="epoch_0600"); p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed_dir", default="/eval/seeds"); p.add_argument("--out", default="/eval/results")
    p.add_argument("--ckpt_root", default="/workspace/data/rmbench_stage2"); p.add_argument("--stage1_root", default="/workspace/data/rmbench_runs")
    p.add_argument("--instruction_type", default="unseen"); p.add_argument("--video_episodes", type=int, default=0)
    p = sub.add_parser("check-obs"); common(p); p.add_argument("--hdf5", required=True)
    for name in ("_worker_seeds", "_worker_eval"):
        p = sub.add_parser(name); p.add_argument("--task"); p.add_argument("--seeds"); p.add_argument("--shard")
        p.add_argument("--ckpt"); p.add_argument("--ckpt_root"); p.add_argument("--stage1_root"); p.add_argument("--seed_file")
        p.add_argument("--instruction_type", default="unseen"); p.add_argument("--video_episodes", type=int, default=0)
        p.add_argument("--video_dir", default=None)
    a = ap.parse_args()
    try:
        {"seeds": master_seeds, "eval": master_eval, "check-obs": check_obs,
         "_worker_seeds": worker_seeds, "_worker_eval": worker_eval}[a.cmd](a)
    except Exception:
        traceback.print_exc(); sys.exit(1)


if __name__ == "__main__":
    main()
