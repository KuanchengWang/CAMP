"""
Verify a post-processed image .hdf5 dataset:

1. Print full structure + every attribute (long ones like model_file/env_info
   are summarised, not dumped).
2. For each episode, lay out N evenly-spaced agentview frames in a grid and
   overlay the FULL end-effector trajectory (every obs/robot0_eef_pos
   projected into the camera using that demo's camera_info) as red dots,
   plus a yellow marker on the frame's current step.

Saved figures go to <hdf5_dir>/verify_images/.
"""

import os
import json
import argparse
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SKIP_LONG_ATTRS = {"model_file", "env_info"}


def _fmt_attr(name, value):
    if name in SKIP_LONG_ATTRS:
        return "<long, suppressed>"
    if isinstance(value, (bytes, str)):
        s = value.decode() if isinstance(value, bytes) else value
        if len(s) > 200:
            return f"<{name} length={len(s)}, suppressed>"
        return s
    return value


def check_hdf5_structure(file_path):
    def print_node_info(name, obj):
        indent = "    " * (name.count("/") + 1)
        node_name = name.split("/")[-1]
        if isinstance(obj, h5py.Group):
            print(f"{indent}Group: {node_name}/")
        elif isinstance(obj, h5py.Dataset):
            print(f"{indent}Dataset: {node_name} | Shape: {obj.shape} | Type: {obj.dtype}")
        for attr_name, attr_value in obj.attrs.items():
            print(f"{indent}    Attr: {attr_name} = {_fmt_attr(attr_name, attr_value)}")

    with h5py.File(file_path, "r") as f:
        print(f"HDF5 File: {file_path}")
        for attr_name, attr_value in f.attrs.items():
            print(f"    Root Attr: {attr_name} = {_fmt_attr(attr_name, attr_value)}")
        f.visititems(print_node_info)


def _parse_camera_info(demo_grp, camera_name):
    """Return (K 3x3, cam2world 4x4) for the named camera on this demo."""
    if "camera_info" not in demo_grp.attrs:
        raise KeyError(f"demo {demo_grp.name} has no 'camera_info' attribute")
    raw = demo_grp.attrs["camera_info"]
    if isinstance(raw, bytes):
        raw = raw.decode()
    info = json.loads(raw)
    if camera_name not in info:
        raise KeyError(f"camera '{camera_name}' missing from camera_info. "
                       f"available: {list(info.keys())}")
    K = np.asarray(info[camera_name]["intrinsics"], dtype=np.float64)
    cam2world = np.asarray(info[camera_name]["extrinsics"], dtype=np.float64)
    assert K.shape == (3, 3), f"bad intrinsics shape {K.shape}"
    assert cam2world.shape == (4, 4), f"bad extrinsics shape {cam2world.shape}"
    return K, cam2world


def _project_world_to_pixel(points_world, K, cam2world):
    """
    Project (N, 3) world-frame points to (N, 2) pixel coords (u=x, v=y).

    Robosuite's extrinsic puts camera Z along the viewpoint (OpenCV-style),
    so a point in front of the camera has positive Z in the camera frame.
    """
    world2cam = np.linalg.inv(cam2world)
    homog = np.concatenate([points_world, np.ones((points_world.shape[0], 1))], axis=1)
    p_cam = (world2cam @ homog.T).T[:, :3]
    in_front = p_cam[:, 2] > 1e-6
    proj = (K @ p_cam.T).T
    uv = np.full((points_world.shape[0], 2), np.nan)
    uv[in_front] = proj[in_front, :2] / proj[in_front, 2:3]
    return uv, in_front


def verify_episodes(file_path, camera_name="agentview", out_dir=None,
                    max_episodes=None, frames_per_demo=12, grid_cols=4):
    base_dir = os.path.dirname(os.path.abspath(file_path))
    out_dir = out_dir or os.path.join(base_dir, "verify_images")
    os.makedirs(out_dir, exist_ok=True)
    grid_rows = int(np.ceil(frames_per_demo / grid_cols))

    with h5py.File(file_path, "r") as f:
        if "data" not in f:
            raise KeyError("no top-level 'data' group")
        demo_keys = sorted(
            [k for k in f["data"].keys() if k.startswith("demo_")],
            key=lambda s: int(s.split("_")[1]),
        )
        if max_episodes is not None:
            demo_keys = demo_keys[:max_episodes]

        print(f"\nVerifying {len(demo_keys)} episodes; "
              f"{frames_per_demo} frames/demo ({grid_rows}x{grid_cols}); "
              f"projecting onto '{camera_name}'. Writing to: {out_dir}")

        for demo_key in demo_keys:
            demo = f["data"][demo_key]
            try:
                K, cam2world = _parse_camera_info(demo, camera_name)
            except KeyError as e:
                print(f"  [{demo_key}] skipped: {e}")
                continue

            img_key = f"obs/{camera_name}_image"
            if img_key not in demo:
                print(f"  [{demo_key}] skipped: missing {img_key}")
                continue
            if "obs/robot0_eef_pos" not in demo:
                print(f"  [{demo_key}] skipped: missing obs/robot0_eef_pos")
                continue

            eef_world = demo["obs/robot0_eef_pos"][...]
            T = eef_world.shape[0]
            uv, in_front = _project_world_to_pixel(eef_world, K, cam2world)

            n = min(frames_per_demo, T)
            frame_idx = np.linspace(0, T - 1, n).round().astype(int)
            frames = demo[img_key][:][frame_idx]  # (n, H, W, 3)
            H, W = frames.shape[1:3]

            in_img_full = (
                in_front
                & (uv[:, 0] >= 0) & (uv[:, 0] < W)
                & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            )

            fig, axes = plt.subplots(
                grid_rows, grid_cols,
                figsize=(2.6 * grid_cols, 2.6 * grid_rows),
                squeeze=False,
            )
            for j, ax in enumerate(axes.flat):
                if j >= n:
                    ax.axis("off"); continue
                t = int(frame_idx[j])
                ax.imshow(frames[j])
                m = in_img_full
                ax.plot(uv[m, 0], uv[m, 1],
                        color="red", linewidth=0.6, alpha=0.5)
                ax.scatter(uv[m, 0], uv[m, 1],
                           c="red", s=6, alpha=0.85, edgecolors="none")
                if in_img_full[t]:
                    ax.scatter([uv[t, 0]], [uv[t, 1]],
                               c="yellow", s=40, edgecolors="black",
                               linewidths=0.8, zorder=5)
                ax.set_title(f"t={t}", fontsize=8)
                ax.set_xlim([0, W]); ax.set_ylim([H, 0])
                ax.axis("off")
            fig.suptitle(
                f"{demo_key}  T={T}  in-img/total={int(in_img_full.sum())}/{T}",
                fontsize=10,
            )
            fig.tight_layout()
            out_path = os.path.join(out_dir, f"{demo_key}.png")
            fig.savefig(out_path, dpi=120, bbox_inches="tight")
            plt.close(fig)

            print(f"  [{demo_key}] T={T:4d}  "
                  f"projected {int(in_img_full.sum()):4d}/{T} pts in-image  "
                  f"-> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--file",
        default="/home/arclab/workspace/robosuite_pomdp/custom_dataset/FruitSwapVision/image_fruitswap.hdf5",
    )
    ap.add_argument("--camera", default="agentview")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--frames-per-demo", type=int, default=12)
    ap.add_argument("--grid-cols", type=int, default=4)
    ap.add_argument("--skip-structure", action="store_true")
    args = ap.parse_args()

    if not args.skip_structure:
        check_hdf5_structure(args.file)
    verify_episodes(
        args.file,
        camera_name=args.camera,
        out_dir=args.out_dir,
        max_episodes=args.max_episodes,
        frames_per_demo=args.frames_per_demo,
        grid_cols=args.grid_cols,
    )


if __name__ == "__main__":
    main()
