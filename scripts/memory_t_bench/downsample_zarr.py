#!/usr/bin/env python3
"""Downsample the images of a Memory-T demo zarr (and optionally trim `state`).

Demos collected at a larger render size can be converted to the 96x96 layout
used by all Memory-T-Bench configs.  Every array other than ``data/img`` (and
``data/state`` when ``--state_dims`` is given) is copied verbatim.

    python scripts/memory_t_bench/downsample_zarr.py \\
        --src data/memory_t_bench/multi_goals_256.zarr \\
        --dst data/memory_t_bench/multi_goals.zarr --size 96

    # also keep only the first two state columns (agent_pos)
    python scripts/memory_t_bench/downsample_zarr.py --src ... --dst ... --state_dims 2
"""
import argparse
import os

import cv2
import numpy as np
import zarr
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="source .zarr directory")
    ap.add_argument("--dst", required=True, help="destination .zarr directory (must not exist)")
    ap.add_argument("--size", type=int, default=96, help="output image height = width")
    ap.add_argument("--state_dims", type=int, default=None,
                    help="keep only the first N columns of data/state (default: copy as is)")
    ap.add_argument("--chunk", type=int, default=1000, help="rows per write chunk")
    args = ap.parse_args()

    if not os.path.isdir(args.src):
        raise SystemExit(f"source not found: {args.src}")
    if os.path.exists(args.dst):
        raise SystemExit(f"refusing to overwrite existing {args.dst}")

    src = zarr.open(args.src, mode="r")
    dst = zarr.open(args.dst, mode="w")

    # meta
    dst.create_group("meta")
    ends = src["meta/episode_ends"]
    dst["meta"].create_dataset("episode_ends", data=ends[:], chunks=ends.chunks, dtype=ends.dtype)

    dst.create_group("data")
    for name in src["data"]:
        arr = src["data"][name]
        if name == "img":
            n = arr.shape[0]
            out = dst["data"].create_dataset(
                "img", shape=(n, args.size, args.size, 3), chunks=(min(n, 64), args.size, args.size, 3),
                dtype=np.uint8, compressor=arr.compressor)
            for i in tqdm(range(0, n, args.chunk), desc="img"):
                block = arr[i:i + args.chunk]
                if block.shape[1] != args.size or block.shape[2] != args.size:
                    block = np.stack([cv2.resize(f, (args.size, args.size), interpolation=cv2.INTER_AREA)
                                      for f in block])
                out[i:i + len(block)] = block
        elif name == "state" and args.state_dims is not None:
            data = arr[:, :args.state_dims]
            dst["data"].create_dataset("state", data=data, chunks=(arr.chunks[0], args.state_dims),
                                       dtype=arr.dtype, compressor=arr.compressor)
        else:
            dst["data"].create_dataset(name, data=arr[:], chunks=arr.chunks, dtype=arr.dtype,
                                       compressor=arr.compressor)
    print(f"wrote {args.dst}: {dict((k, dst['data'][k].shape) for k in dst['data'])}")


if __name__ == "__main__":
    main()
