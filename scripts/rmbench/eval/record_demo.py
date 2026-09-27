"""Record an RMBench scripted-expert demonstration with a high-resolution preview camera (task previews).

  record_demo.py --task T --out DIR [--demo 0 --view front|head|train --w 1280 --h 960 --every 12]

Uses the seed of released demonstration DEMO (RMBench's seed.txt on the Hugging Face dataset), runs the task's
scripted expert (play_once) and keeps the video only if the expert succeeds (plan_success and check_success);
otherwise the next demo seed is tried. Frames come from an extra camera (front: facing the robot from across the
table; head: the head camera pose with a wider field of view; train: exactly the head camera the policy is trained
on (same pose and field of view), only at a higher resolution) grabbed every EVERY physics steps through RoboTwin's
viewer hook (render_freq), so the expert's own control loop is untouched. Writes DIR/T.mp4 and DIR/T.json.
"""
import argparse, json, os, subprocess, sys, urllib.request
import numpy as np
sys.path.insert(0, "/workspace/scripts/rmbench/eval")
import rmbench_eval as R
from record_rollout import look_at


class FrameGrabber:
    """Stands in for the SAPIEN viewer: RoboTwin calls _update_render() then viewer.render() every render_freq steps."""

    def __init__(self, cam, ff):
        self.cam, self.ff, self.n = cam, ff, 0

    def render(self):
        self.cam.take_picture()
        rgba = self.cam.get_picture("Color")
        self.ff.stdin.write((np.clip(rgba[..., :3], 0, 1) * 255).astype(np.uint8).tobytes())
        self.n += 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True); p.add_argument("--out", required=True)
    p.add_argument("--demo", type=int, default=0); p.add_argument("--view", default="front", choices=["front", "head", "train"])
    p.add_argument("--w", type=int, default=1280); p.add_argument("--h", type=int, default=960)
    p.add_argument("--every", type=int, default=12)
    a = p.parse_args()
    R.setup_paths()
    url = f"https://huggingface.co/datasets/TianxingChen/RMBench/resolve/main/data/{a.task}/demo_clean/seed.txt"
    seeds = [int(s) for s in urllib.request.urlopen(url).read().decode().split()]
    env = R.make_env(a.task)
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, f".{a.task}_demo_tmp.mp4")
    for demo in range(a.demo, len(seeds)):
        args = R.build_args(a.task, fast_render=True)
        args["render_freq"] = 0
        env.setup_demo(now_ep_num=demo, seed=seeds[demo], is_test=False, **args)
        head = env.cameras.static_camera_list[env.cameras.head_camera_id]
        fovy = {"front": np.deg2rad(55), "head": np.deg2rad(68), "train": head.fovy}[a.view]
        cam = env.scene.add_camera(name="preview_camera", width=a.w, height=a.h, fovy=fovy, near=head.near, far=head.far)
        cam.entity.set_pose(look_at([0, 0.38, 1.36], [0, -0.15, 0.80]) if a.view == "front" else head.entity.get_pose())
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                               "-video_size", f"{a.w}x{a.h}", "-framerate", "30", "-i", "-", "-pix_fmt", "yuv420p",
                               "-vcodec", "libx264", "-crf", "14", tmp], stdin=subprocess.PIPE)
        grab = FrameGrabber(cam, ff)
        env._update_render(); grab.render()
        env.viewer, env.render_freq = grab, a.every
        try:
            env.play_once()
            ok = bool(env.plan_success and env.check_success())
        except Exception as e:
            print(json.dumps({"task": a.task, "demo": demo, "error": f"{type(e).__name__}: {e}"[:200]}), flush=True)
            ok = False
        env._update_render()
        for _ in range(20):          # hold the final state ~0.7 s
            grab.render()
        ff.stdin.close(); ff.wait()
        env.render_freq, env.viewer = 0, None
        try:
            env.close_env(clear_cache=True)
        except Exception:
            pass
        print(json.dumps({"task": a.task, "demo": demo, "seed": seeds[demo], "success": ok, "frames": grab.n}), flush=True)
        if ok:
            os.replace(tmp, os.path.join(a.out, f"{a.task}.mp4"))
            json.dump({"task": a.task, "demo": demo, "seed": seeds[demo], "source": "scripted expert", "view": a.view},
                      open(os.path.join(a.out, f"{a.task}.json"), "w"))
            return


if __name__ == "__main__":
    main()
