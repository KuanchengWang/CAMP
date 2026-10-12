#!/usr/bin/env python3
"""Render a demonstration from a Memory-Manip-Bench hdf5 as a high-resolution gif.

The demo is replayed from its stored MuJoCo ``states`` inside the env rebuilt
from the file's ``env_args`` and the demo's own ``model_file`` XML, so the
rendering matches the dataset exactly except for the resolution and camera.

All states are streamed through ONE env instance in order. This matters for
Button-Lightbulb: its bulbs are toggled by a rising-edge detector on the button
joints (``_apply_button_press_edges``), which is only correct when consecutive
states are seen without a reset in between -- resetting the env per frame, as
naive replay scripts do, makes the bulbs flash on and off.

    python scripts/memory_manip_bench/tools/render_demo_gif.py \\
        --dataset data/image_buttonlightbulb.hdf5 --demo demo_1 \\
        --camera agentview --size 1024 --crop 0.12 0 0.88 0.76 --out_size 512 \\
        --out button_lightbulb.gif

The demos were recorded with MuJoCo >= 3.3; the XML is converted for the pinned
3.2.3 parser and asset paths are re-pointed at the local robosuite /
memory_manip_bench installs. Needs ffmpeg (in the Docker image) and
``MUJOCO_GL=egl`` for headless rendering.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import h5py
import numpy as np
from PIL import Image

import robosuite
import memory_manip_bench

SEARCH_ROOTS = [Path(memory_manip_bench.__file__).parent / "assets",
                Path(robosuite.__file__).parent / "models" / "assets"]


def _decode(v):
    return v.decode() if isinstance(v, bytes) else v


def _local_asset(orig: str):
    parts = Path(orig).parts
    for k in range(len(parts), 0, -1):
        suffix = Path(*parts[-k:])
        for root in SEARCH_ROOTS:
            if (root / suffix).exists():
                return str(root / suffix)
    return None


def fix_asset_paths(xml: str):
    """Re-point every ``file="..."`` at the local install (matched by path suffix)."""
    missing = set()

    def repl(m):
        loc = _local_asset(m.group(1))
        if loc is None:
            missing.add(m.group(1))
            return m.group(0)
        return f'file="{loc}"'

    xml = re.sub(r'file="([^"]+)"', repl, xml)
    xml = re.sub(r'\s(meshdir|texturedir)="[^"]*"', "", xml)
    return xml, sorted(missing)


def mujoco_compat(xml: str):
    """MuJoCo >= 3.3 attributes -> 3.2.3 equivalents."""
    xml = re.sub(r'(<light\b[^>]*?)\stype="directional"', r'\1 directional="true"', xml)
    xml = re.sub(r'(<light\b[^>]*?)\stype="[^"]*"', r'\1', xml)
    xml = re.sub(r'(<texture\b[^>]*?)\scolorspace="[^"]*"', r'\1', xml)
    return xml


def make_env(env_name, env_kwargs):
    from robosuite.environments.base import REGISTERED_ENVS
    cls = REGISTERED_ENVS[env_name]
    sig = inspect.signature(cls.__init__)
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        accepted = set(sig.parameters) - {"self"}
        env_kwargs = {k: v for k, v in env_kwargs.items() if k in accepted}
    return memory_manip_bench.make_env(env_name, **env_kwargs)


def load_demo(path, demo):
    with h5py.File(path, "r") as f:
        env_args = json.loads(_decode(f["data"].attrs["env_args"]))
        if demo is None:
            demo = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))[0]
        g = f["data"][demo]
        states = np.asarray(g["states"][:], dtype=np.float64)
        model_xml = _decode(g.attrs["model_file"])
        ep_meta = json.loads(_decode(g.attrs["ep_meta"])) if "ep_meta" in g.attrs else None
        if ep_meta is None and "target_xy_override" in g.attrs:
            # Find-Soda files released before `ep_meta` was written: the patch the
            # images were rendered with is stored here, not in model_file
            ep_meta = {"target_xy": [float(v) for v in g.attrs["target_xy_override"]]}
    return demo, env_args, states, model_xml, ep_meta


def reset_to_demo(env, model_xml, ep_meta):
    if ep_meta and hasattr(env, "set_ep_meta"):
        env.set_ep_meta(ep_meta)
    env.reset()
    xml, missing = fix_asset_paths(mujoco_compat(model_xml))
    if missing:
        print(f"WARNING: unresolved asset paths (first few): {missing[:5]}")
    for _ in range(20):
        try:
            env.reset_from_xml_string(xml)
            return
        except ValueError as e:  # strip any further unknown attribute from its element only
            m = re.search(r"unrecognized attribute: '([^']+)'.*?Element '([^']+)'", str(e), re.S)
            if not m:
                raise
            attr, tag = m.group(1), m.group(2)
            print(f"stripping unsupported attribute {attr!r} from <{tag}>")
            xml = re.sub(r'(<%s\b[^>]*?)\s%s="[^"]*"' % (re.escape(tag), re.escape(attr)), r'\1', xml)
    raise RuntimeError("could not load the demo's model XML")


def render(env, camera, size, crop, out_size):
    frame = np.flipud(env.sim.render(camera_name=camera, height=size, width=size))
    if crop is not None:
        x0, y0, x1, y1 = crop
        frame = frame[int(y0 * size):int(y1 * size), int(x0 * size):int(x1 * size)]
    frame = np.ascontiguousarray(frame)
    if out_size is not None and frame.shape[0] != out_size:
        frame = np.asarray(Image.fromarray(frame).resize((out_size, out_size), Image.LANCZOS))
    return frame


def replay_frames(env, states, camera, size, every, crop=None, out_size=None):
    keep = set(range(0, len(states), every)) | {len(states) - 1}
    frames = []
    for t, s in enumerate(states):
        env.sim.set_state_from_flattened(s)
        env.sim.forward()
        if hasattr(env, "_apply_button_press_edges"):   # Button-Lightbulb: update bulbs
            env._apply_button_press_edges()
        if t in keep:
            frames.append(render(env, camera, size, crop, out_size))
    return frames


def write_gif(frames, out_path, fps=10, hold_last=12):
    with tempfile.TemporaryDirectory() as td:
        for i, f in enumerate(list(frames) + [frames[-1]] * hold_last):
            Image.fromarray(f).save(f"{td}/{i:05d}.png")
        vf = ("split[s0][s1];[s0]palettegen=max_colors=255:stats_mode=diff[p];"
              "[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{td}/%05d.png",
                        "-vf", vf, "-loop", "0", str(out_path)], check=True)
    return os.path.getsize(out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="robomimic-style hdf5 (e.g. data/image_findsoda.hdf5)")
    ap.add_argument("--demo", default=None, help="demo group name (default: first demo)")
    ap.add_argument("--camera", default=None, help="default: the task camera stored in env_args")
    ap.add_argument("--size", type=int, default=512, help="render resolution (square)")
    ap.add_argument("--crop", nargs=4, type=float, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                    help="crop box as fractions of the render, applied before --out_size")
    ap.add_argument("--out_size", type=int, default=None, help="resize the (cropped) frame to this size")
    ap.add_argument("--every", type=int, default=4, help="keep every k-th control step (20 Hz demos)")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--hold_last", type=int, default=12, help="repeat the final frame this many times")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    demo, env_args, states, model_xml, ep_meta = load_demo(a.dataset, a.demo)
    kw = dict(env_args["env_kwargs"])
    camera = a.camera or [c for c in kw.get("camera_names", ["agentview"]) if "eye_in_hand" not in c][0]
    kw.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
              camera_names=[camera], camera_heights=a.size, camera_widths=a.size)
    kw.pop("render_gpu_device_id", None)
    env = make_env(env_args["env_name"], kw)
    reset_to_demo(env, model_xml, ep_meta)
    if states.shape[1] != env.sim.get_state().flatten().shape[0]:
        raise SystemExit(f"state dim {states.shape[1]} != model state dim {env.sim.get_state().flatten().shape[0]}")
    frames = replay_frames(env, states, camera, a.size, a.every, a.crop, a.out_size)
    if hasattr(env, "_bulb_toggle_counts"):
        print(f"bulb toggles per bulb: {env._bulb_toggle_counts} (final states {env.bulb_states})")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    size = write_gif(frames, a.out, a.fps, a.hold_last)
    print(f"{demo}: {len(states)} steps -> {len(frames)} frames, camera={camera}, {size / 1e6:.1f} MB -> {a.out}")
    env.close()


if __name__ == "__main__":
    main()
