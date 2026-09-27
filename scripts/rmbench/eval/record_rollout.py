"""Record a successful CAMP rollout on an RMBench test seed with an extra high-resolution camera (for previews).

  record_rollout.py --task T --ckpt C --ckpt_root R2 --stage1_root R1 --seeds 100003,100007 --out DIR
                    [--view front|head --w 1280 --h 960 --every 12 --tries 2]

The policy still consumes the normal head camera; a second camera (--view front: facing the robot from across the
table; --view head: the head camera pose with a wider field of view) renders at WxH every EVERY physics sub-steps
and is streamed to an mp4. Seeds are tried in order (each up to --tries times) until one episode succeeds; only that
video is kept as DIR/T.mp4. RMBench seeds torch per episode, so a seed that succeeded in the evaluation usually
succeeds again.
"""
import argparse, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, "/workspace/scripts/rmbench/eval")
import rmbench_eval as R


def look_at(pos, target):
    import sapien
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    f = target - pos; f /= np.linalg.norm(f)
    l = np.cross([0, 0, 1], f); l /= np.linalg.norm(l)
    m = np.eye(4); m[:3, :3] = np.stack([f, l, np.cross(f, l)], 1); m[:3, 3] = pos
    return sapien.Pose(m)


def main():
    p = argparse.ArgumentParser()
    for k in ("task", "ckpt", "ckpt_root", "stage1_root", "seeds", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--w", type=int, default=1280); p.add_argument("--h", type=int, default=960)
    p.add_argument("--view", default="front", choices=["front", "head"])
    p.add_argument("--every", type=int, default=12); p.add_argument("--tries", type=int, default=2)
    a = p.parse_args()
    R.setup_paths(); R.patch_topp_only_planner()
    import importlib, sapien
    pol = importlib.import_module("CAMP")
    model = pol.get_model({"task_name": a.task, "ckpt_setting": a.ckpt, "ckpt_root": a.ckpt_root,
                           "stage1_root": a.stage1_root, "device": "cuda:0"})
    env = R.make_env(a.task)
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, f".{a.task}_tmp.mp4")
    for seed in [int(s) for s in a.seeds.split(",")]:
        for attempt in range(a.tries):
            args = R.build_args(a.task, fast_render=True)
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
            env.set_instruction(instruction="")
            cam = env.scene.add_camera(name="preview_camera", width=a.w, height=a.h,
                                       fovy=np.deg2rad(55 if a.view == "front" else 68), near=0.1, far=100)
            if a.view == "front":    # across the table, facing the robot
                cam.entity.set_pose(look_at([0, 0.38, 1.36], [0, -0.15, 0.80]))
            else:                    # the robot's head camera pose, wider field of view
                cam.entity.set_pose(env.cameras.static_camera_list[env.cameras.head_camera_id].entity.get_pose())
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                                   "-video_size", f"{a.w}x{a.h}", "-framerate", "30", "-i", "-", "-pix_fmt", "yuv420p",
                                   "-vcodec", "libx264", "-crf", "14", tmp], stdin=subprocess.PIPE)
            n = [0]
            orig = env._update_render

            def grab():
                cam.take_picture()
                rgba = cam.get_picture("Color")
                ff.stdin.write((np.clip(rgba[..., :3], 0, 1) * 255).astype(np.uint8).tobytes())

            def update_render():
                orig()
                n[0] += 1
                if n[0] % a.every == 1:
                    grab()
            env._update_render = update_render
            pol.reset_model(model)
            orig(); grab()
            while env.take_action_cnt < env.step_lim:
                obs = model.next_observation if model.next_observation is not None else env.get_obs()
                pol.eval(env, model, obs)
                if env.eval_success:
                    break
            succ = bool(env.eval_success)
            if succ:
                orig()
                for _ in range(20):          # hold the final state ~0.7 s
                    grab()
            ff.stdin.close(); ff.wait()
            del env._update_render
            steps = int(env.take_action_cnt)
            env.close_env(clear_cache=True)
            print(json.dumps({"task": a.task, "seed": seed, "attempt": attempt, "success": succ, "steps": steps,
                              "frames": n[0] // a.every}), flush=True)
            if succ:
                os.replace(tmp, os.path.join(a.out, f"{a.task}.mp4"))
                json.dump({"task": a.task, "seed": seed, "ckpt": a.ckpt, "steps": steps},
                          open(os.path.join(a.out, f"{a.task}.json"), "w"))
                return
    print(json.dumps({"task": a.task, "success": False}))


if __name__ == "__main__":
    main()
