#!/usr/bin/env python3
"""Render a Memory-T-Bench demonstration as a high-resolution gif.

The released zarrs store 96×96 frames, but every episode is reproducible: the
env is deterministic, episode ``i`` was collected with ``env.seed(i)`` and
``legacy=False``, and replaying the recorded actions regenerates the recorded
frames exactly. This script replays an episode and draws it at ``--scale`` ×
the native 512 px canvas (all pygame / pymunk drawing calls are scaled, so
shapes keep sub-pixel precision), then downsamples to ``--size`` for smooth
edges.

    python scripts/memory_t_bench/render_demo_gif.py --task multi_goals --out multi_goals.gif
    python scripts/memory_t_bench/render_demo_gif.py --task find_track --episode 12 --size 768 --every 2

``--episode`` defaults to the episode whose length is closest to the median.
Needs ffmpeg (in the Docker image).
"""
from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import cv2
import numpy as np
import pygame
import pymunk.pygame_util
import zarr
from PIL import Image

import memory_t_bench
from diffusion_policy.env.pusht import pymunk_override


@contextlib.contextmanager
def scaled_drawing(scale: int):
    """Scale every pygame surface / drawing call by ``scale`` while active."""
    assert not pymunk_override.positive_y_is_up
    s = float(scale)
    d = pygame.draw
    orig = {k: getattr(d, k) for k in ("polygon", "circle", "line", "lines", "aalines", "rect")}
    orig_surface, orig_to_pg, orig_pm_to_pg = pygame.Surface, pymunk_override.to_pygame, pymunk.pygame_util.to_pygame

    def pt(p):
        return (float(p[0]) * s, float(p[1]) * s)

    def wd(w):
        return 0 if not w else max(1, int(round(w * s)))

    class ScaledSurface(orig_surface):
        def __init__(self, size, *a, **kw):
            super().__init__((int(round(size[0] * s)), int(round(size[1] * s))), *a, **kw)

        def blit(self, source, dest, *a, **kw):
            if isinstance(dest, (tuple, list)) and len(dest) == 2:
                dest = pt(dest)
            return super().blit(source, dest, *a, **kw)

    def to_pygame(p, surface):  # keep sub-pixel precision; scaling happens in the draw calls
        return (float(p[0]), float(p[1]))

    patched = {
        "polygon": lambda surf, color, points, width=0, *a, **k: orig["polygon"](surf, color, [pt(p) for p in points], wd(width), *a, **k),
        "circle": lambda surf, color, center, radius, width=0, *a, **k: orig["circle"](surf, color, pt(center), float(radius) * s, wd(width), *a, **k),
        "line": lambda surf, color, start, end, width=1, *a, **k: orig["line"](surf, color, pt(start), pt(end), wd(width), *a, **k),
        "lines": lambda surf, color, closed, points, width=1, *a, **k: orig["lines"](surf, color, closed, [pt(p) for p in points], wd(width), *a, **k),
        "aalines": lambda surf, color, closed, points, *a, **k: orig["aalines"](surf, color, closed, [pt(p) for p in points], *a, **k),
        "rect": lambda surf, color, rect, width=0, *a, **k: orig["rect"](
            surf, color, pygame.Rect(*(int(round(v * s)) for v in pygame.Rect(rect))), wd(width), *a, **k),
    }
    for k, f in patched.items():
        setattr(d, k, f)
    pygame.Surface, pymunk_override.to_pygame, pymunk.pygame_util.to_pygame = ScaledSurface, to_pygame, to_pygame
    try:
        yield
    finally:
        for k, f in orig.items():
            setattr(d, k, f)
        pygame.Surface, pymunk_override.to_pygame, pymunk.pygame_util.to_pygame = orig_surface, orig_to_pg, orig_pm_to_pg


def load_episode(zarr_path, episode):
    root = zarr.open(zarr.ZipStore(str(zarr_path), mode="r") if str(zarr_path).endswith(".zip") else str(zarr_path), mode="r")
    ends = root["meta/episode_ends"][:]
    lengths = np.diff(np.concatenate([[0], ends]))
    if episode is None:
        episode = int(np.argmin(np.abs(lengths - np.median(lengths))))
    start, end = (0 if episode == 0 else int(ends[episode - 1])), int(ends[episode])
    return episode, root["data/action"][start:end], lengths


def render_episode(task, actions, episode, scale, size, every):
    env_cls = memory_t_bench.TASKS[task][1]
    env = env_cls(legacy=False, render_size=512 * scale)
    env.seed(episode)
    env.reset()
    frames, keep = [], set(range(0, len(actions), every)) | {len(actions) - 1}

    def grab():
        with scaled_drawing(scale):
            img = env._render_frame(mode="rgb_array")   # the observation renderer (no action marker)
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

    frames.append(grab())
    for t, a in enumerate(actions):
        _, _, done, _ = env.step(a)
        if t + 1 in keep or done:
            frames.append(grab())
        if done:
            break
    return frames


def write_gif(frames, out_path, fps=10, hold_last=10):
    with tempfile.TemporaryDirectory() as td:
        for i, f in enumerate(list(frames) + [frames[-1]] * hold_last):
            Image.fromarray(f).save(f"{td}/{i:05d}.png")
        vf = ("split[s0][s1];[s0]palettegen=max_colors=128:stats_mode=diff[p];"
              "[s1][p]paletteuse=dither=none:diff_mode=rectangle")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{td}/%05d.png",
                        "-vf", vf, "-loop", "0", str(out_path)], check=True)
    return os.path.getsize(out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(memory_t_bench.TASKS))
    ap.add_argument("--zarr", default=None, help="local data.zarr(.zip); default: download from the Hub")
    ap.add_argument("--episode", type=int, default=None)
    ap.add_argument("--scale", type=int, default=4, help="supersampling factor over the 512 px canvas")
    ap.add_argument("--size", type=int, default=1024, help="output resolution")
    ap.add_argument("--every", type=int, default=3, help="keep every k-th control step (10 Hz demos)")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--sheet", default=None, help="also write a 6-frame contact sheet png")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    hf_folder = memory_t_bench.TASKS[a.task][3]
    zarr_path = a.zarr
    if zarr_path is None:
        from huggingface_hub import hf_hub_download
        zarr_path = hf_hub_download(memory_t_bench.HF_REPO_ID, f"{hf_folder}/data.zarr.zip", repo_type="dataset")
    episode, actions, lengths = load_episode(zarr_path, a.episode)
    frames = render_episode(a.task, actions, episode, a.scale, a.size, a.every)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    nbytes = write_gif(frames, a.out, a.fps)
    if a.sheet:
        idx = np.linspace(0, len(frames) - 1, 6).astype(int)
        sheet = Image.new("RGB", (320 * 6, 320))
        for i, j in enumerate(idx):
            sheet.paste(Image.fromarray(frames[j]).resize((320, 320), Image.LANCZOS), (320 * i, 0))
        sheet.save(a.sheet)
    print(f"{a.task}: episode {episode} ({len(actions)} steps, median {int(np.median(lengths))}) -> "
          f"{len(frames)} frames at {a.size}px, {nbytes / 1e6:.1f} MB -> {a.out}")


if __name__ == "__main__":
    main()
