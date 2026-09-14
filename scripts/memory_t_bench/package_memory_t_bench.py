#!/usr/bin/env python3
"""Package collected Memory-T demos into the Memory-T-Bench release layout.

For every task the output is a single ``<out>/<hf_task_name>/data.zarr.zip``
holding only the modalities a policy may use:

    data/action                (N, 2)          float32
    data/img                   (N, 96, 96, 3)  uint8
    data/state                 (N, 2)          float32   (agent_pos only)
    data/language_instruction  (N,)            <U200     (constant per task)
    meta/episode_ends          (E,)            int64

Privileged arrays recorded by the collection scripts (keypoints, goal
indicators, friction / mass assignments, ...) are deliberately dropped.

    python scripts/memory_t_bench/package_memory_t_bench.py \\
        --src_root data/memory_t --out_root data/Memory-T-Bench [--previews previews/]

Expects ``<src_root>/<task>.zarr`` for task in {multi_goals, swap_direct,
swap_shuffle, find_track} (override with ``--tasks``).
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import zarr

# task -> (HF folder name, language instruction)
TASKS = {
    "multi_goals":   ("multi-goals",  "push the gray T block to overlap with each of the three target areas only once"),
    "swap_shuffle":  ("swap-shuffle",      "use the empty target area as a buffer to shuffle the blue and red T-blocks into each other's original starting area"),
    "swap_direct":   ("swap-direct",       "push the blue and red T-blocks to the middle, stop on the black dot, then swap them to overlap with each other's starting area"),
    "find_track":    ("find-track", "push the gray T block from the starting area to the overlap with the target area on the opposite side"),
}
KEEP_DATA = ["action", "img"]
STATE_DIMS = 2
INSTRUCTION_DTYPE = "<U200"


def dir_size_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def package_task(name: str, src_path: Path, out_dir: Path, instruction: str, preview: Path | None):
    out_dir.mkdir(parents=True, exist_ok=True)
    out_zip = out_dir / "data.zarr.zip"
    if out_zip.exists():
        out_zip.unlink()

    src = zarr.open(str(src_path), mode="r")
    ends = src["meta/episode_ends"][:]
    n_ep, n_steps = len(ends), int(ends[-1])

    t0 = time.time()
    store = zarr.ZipStore(str(out_zip), mode="w")
    try:
        dst = zarr.group(store=store, overwrite=True)
        d = dst.create_group("data")
        for nm in KEEP_DATA:
            zarr.copy(src["data"][nm], d, name=nm)
        src_state = src["data"]["state"]
        assert src_state.ndim == 2 and src_state.shape[1] >= STATE_DIMS, src_state.shape
        d.create_dataset("state", data=src_state[:, :STATE_DIMS],
                         chunks=(src_state.chunks[0], STATE_DIMS) if src_state.chunks else None,
                         dtype=src_state.dtype, compressor=src_state.compressor)
        assert len(instruction) <= 200
        d.create_dataset("language_instruction",
                         data=np.full(n_steps, instruction, dtype=INSTRUCTION_DTYPE),
                         chunks=(min(n_steps, 10000),), dtype=INSTRUCTION_DTYPE)
        m = dst.create_group("meta")
        zarr.copy(src["meta"]["episode_ends"], m, name="episode_ends")
    finally:
        store.close()

    if preview is not None and preview.exists():
        shutil.copy2(preview, out_dir / "preview.gif")

    print(f"{name:14s} {src_path.name:36s} {dir_size_bytes(src_path)/2**20:8.1f}M -> "
          f"{out_zip.stat().st_size/2**20:8.1f}M  eps={n_ep:4d} steps={n_steps:7d}  {time.time()-t0:5.1f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src_root", default="data/memory_t", help="directory holding <task>.zarr")
    ap.add_argument("--out_root", default="data/Memory-T-Bench", help="release directory")
    ap.add_argument("--previews", default=None, help="optional directory with <hf_task>.gif previews")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS), help="subset of tasks to package")
    args = ap.parse_args()

    src_root, out_root = Path(args.src_root), Path(args.out_root)
    for task in args.tasks:
        hf_name, instruction = TASKS[task]
        src = src_root / f"{task}.zarr"
        if not src.exists():
            print(f"{task:14s} SKIP (missing {src})")
            continue
        preview = Path(args.previews) / f"{hf_name}.gif" if args.previews else None
        package_task(task, src, out_root / hf_name, instruction, preview)
    print(f"\ntotal payload: {dir_size_bytes(out_root)/2**20:.1f} MB under {out_root}")


if __name__ == "__main__":
    main()
