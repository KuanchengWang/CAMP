"""
Verify the `actions_abs` field of a post-processed image .hdf5 dataset.

`actions_abs` (shape (T, 7)) is produced by robomimic's absolute-action
converter: cols 0:3 are the OSC controller `goal_pos`, cols 3:6 are the
`goal_ori` as a rotation vector, col 6 is the (passthrough) gripper command.
Crucially, `goal_pos`/`goal_ori` live in the *robot base* frame, not the world
frame, so to compare against `robot0_eef_pos` (world frame) we first lift them
through the robot base pose parsed out of the demo's `model_file`.

Checks, per episode:
  1. Numeric: ||base2world @ actions_abs[:, :3]  -  next_obs/robot0_eef_pos||
     (the goal the controller was handed should be ~ the eef pose one step
     later). Also the goal-orientation geodesic error vs next_obs eef quat,
     and that actions_abs[:, 6] == actions[:, 6] exactly.
  2. Visual: lay out N evenly-spaced agentview frames; overlay the full eef
     trajectory (red) AND the full actions_abs goal trajectory lifted to world
     and projected with that demo's camera_info (lime). Yellow / cyan dots mark
     the current frame's eef / goal. If actions_abs is sane the lime track hugs
     the red track.

Figures go to <hdf5_dir>/verify_actions_abs/.
"""

import os
import json
import argparse
import xml.etree.ElementTree as ET

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SKIP_LONG_ATTRS = {"model_file", "env_info"}


# --------------------------------------------------------------------------- #
# structure dump (same behaviour as hdf5_verifier.py)
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# camera + robot-base geometry
# --------------------------------------------------------------------------- #
def _parse_camera_info(demo_grp, camera_name):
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


def _mj_quat_to_R(quat_str):
    """MuJoCo quats are (w, x, y, z); scipy wants (x, y, z, w)."""
    w, x, y, z = (float(v) for v in quat_str.split())
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _parse_robot_base(demo_grp, body_name="robot0_base"):
    """Return base2world (4x4) for the OSC controller origin, from model_file."""
    if "model_file" not in demo_grp.attrs:
        raise KeyError(f"demo {demo_grp.name} has no 'model_file' attribute")
    raw = demo_grp.attrs["model_file"]
    if isinstance(raw, bytes):
        raw = raw.decode()
    root = ET.fromstring(raw)
    body = next((b for b in root.iter("body") if b.get("name") == body_name), None)
    if body is None:
        raise KeyError(f"body '{body_name}' not found in model_file")
    pos = np.asarray([float(v) for v in body.get("pos", "0 0 0").split()], dtype=np.float64)
    if body.get("quat") is not None:
        R = _mj_quat_to_R(body.get("quat"))
    elif body.get("axisangle") is not None:
        ax = [float(v) for v in body.get("axisangle").split()]
        R = Rotation.from_rotvec(np.asarray(ax[:3]) * ax[3]).as_matrix()
    else:
        R = np.eye(3)
    base2world = np.eye(4)
    base2world[:3, :3] = R
    base2world[:3, 3] = pos
    return base2world


def _project_world_to_pixel(points_world, K, cam2world):
    """Project (N,3) world points to (N,2) pixel coords; OpenCV-style camera Z."""
    world2cam = np.linalg.inv(cam2world)
    homog = np.concatenate([points_world, np.ones((points_world.shape[0], 1))], axis=1)
    p_cam = (world2cam @ homog.T).T[:, :3]
    in_front = p_cam[:, 2] > 1e-6
    proj = (K @ p_cam.T).T
    uv = np.full((points_world.shape[0], 2), np.nan)
    uv[in_front] = proj[in_front, :2] / proj[in_front, 2:3]
    return uv, in_front


def _transform_points(points, T4x4):
    homog = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)
    return (T4x4 @ homog.T).T[:, :3]


def _geodesic_deg(quat_a, quat_b):
    """Per-row angle (degrees) between two (N,4) xyzw quaternion arrays."""
    ra = Rotation.from_quat(quat_a)
    rb = Rotation.from_quat(quat_b)
    return (rb * ra.inv()).magnitude() * 180.0 / np.pi


# --------------------------------------------------------------------------- #
# main verification
# --------------------------------------------------------------------------- #
def verify_actions_abs(file_path, camera_name="agentview", out_dir=None,
                       max_episodes=None, frames_per_demo=12, grid_cols=4,
                       base_body="robot0_base"):
    base_dir = os.path.dirname(os.path.abspath(file_path))
    out_dir = out_dir or os.path.join(base_dir, "verify_actions_abs")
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

        print(f"\nVerifying actions_abs for {len(demo_keys)} episodes; "
              f"{frames_per_demo} frames/demo ({grid_rows}x{grid_cols}); "
              f"camera '{camera_name}', base body '{base_body}'.\nWriting to: {out_dir}\n")

        agg_pos, agg_rot = [], []
        n_grip_bad = 0

        for demo_key in demo_keys:
            demo = f["data"][demo_key]

            if "actions_abs" not in demo:
                print(f"  [{demo_key}] skipped: no actions_abs"); continue
            aa = demo["actions_abs"][...]
            if aa.ndim != 2 or aa.shape[1] != 7:
                print(f"  [{demo_key}] skipped: actions_abs shape {aa.shape} != (T,7)"); continue
            T = aa.shape[0]

            # ---- numeric checks -------------------------------------------------
            try:
                base2world = _parse_robot_base(demo, base_body)
            except KeyError as e:
                print(f"  [{demo_key}] skipped: {e}"); continue

            goal_pos_world = _transform_points(aa[:, :3], base2world)
            goal_R_world = base2world[:3, :3] @ Rotation.from_rotvec(aa[:, 3:6]).as_matrix()
            goal_quat_world = Rotation.from_matrix(goal_R_world).as_quat()

            if "next_obs/robot0_eef_pos" in demo:
                ref_pos = demo["next_obs/robot0_eef_pos"][...]
            else:
                ref_pos = demo["obs/robot0_eef_pos"][...]
            pos_err = np.linalg.norm(goal_pos_world - ref_pos, axis=1)

            # The OSC controller's orientation reference is the grip *site* frame
            # (robot0_eef_quat_site), which differs from the hand-body quaternion
            # (robot0_eef_quat) by a fixed 90 deg about Z.
            rot_err = None
            ref_quat_key = next((k for k in ("next_obs/robot0_eef_quat_site",
                                             "obs/robot0_eef_quat_site",
                                             "next_obs/robot0_eef_quat",
                                             "obs/robot0_eef_quat") if k in demo), None)
            if ref_quat_key is not None:
                rot_err = _geodesic_deg(goal_quat_world, demo[ref_quat_key][...])

            grip_msg = ""
            if "actions" in demo and demo["actions"].shape[-1] >= 1:
                a_grip = demo["actions"][:, -1]
                if not np.allclose(a_grip, aa[:, 6]):
                    n_bad = int(np.sum(~np.isclose(a_grip, aa[:, 6])))
                    n_grip_bad += 1
                    grip_msg = f"  GRIPPER MISMATCH in {n_bad}/{T} steps!"

            agg_pos.append(pos_err)
            if rot_err is not None:
                agg_rot.append(rot_err)

            rot_txt = (f"  rot_err(deg) mean={rot_err.mean():.2f} max={rot_err.max():.2f}"
                       if rot_err is not None else "")
            print(f"  [{demo_key}] T={T:4d}  pos_err(m) mean={pos_err.mean():.4f} "
                  f"med={np.median(pos_err):.4f} max={pos_err.max():.4f}{rot_txt}{grip_msg}")

            # ---- visual check ---------------------------------------------------
            img_key = f"obs/{camera_name}_image"
            if img_key not in demo or "obs/robot0_eef_pos" not in demo:
                continue
            try:
                K, cam2world = _parse_camera_info(demo, camera_name)
            except KeyError as e:
                print(f"      (no figure: {e})"); continue

            eef_world = demo["obs/robot0_eef_pos"][...]
            uv_eef, front_eef = _project_world_to_pixel(eef_world, K, cam2world)
            uv_goal, front_goal = _project_world_to_pixel(goal_pos_world, K, cam2world)

            n = min(frames_per_demo, T)
            frame_idx = np.linspace(0, T - 1, n).round().astype(int)
            frames = demo[img_key][:][frame_idx]
            H, W = frames.shape[1:3]

            def _in_img(uv, front):
                return (front & (uv[:, 0] >= 0) & (uv[:, 0] < W)
                        & (uv[:, 1] >= 0) & (uv[:, 1] < H))
            m_eef, m_goal = _in_img(uv_eef, front_eef), _in_img(uv_goal, front_goal)

            fig, axes = plt.subplots(grid_rows, grid_cols,
                                     figsize=(2.6 * grid_cols, 2.6 * grid_rows),
                                     squeeze=False)
            for j, ax in enumerate(axes.flat):
                if j >= n:
                    ax.axis("off"); continue
                t = int(frame_idx[j])
                ax.imshow(frames[j])
                ax.plot(uv_eef[m_eef, 0], uv_eef[m_eef, 1], color="red", lw=0.6, alpha=0.5)
                ax.scatter(uv_eef[m_eef, 0], uv_eef[m_eef, 1], c="red", s=6, alpha=0.85, edgecolors="none")
                ax.plot(uv_goal[m_goal, 0], uv_goal[m_goal, 1], color="lime", lw=0.6, alpha=0.5)
                ax.scatter(uv_goal[m_goal, 0], uv_goal[m_goal, 1], c="lime", s=6, alpha=0.85, edgecolors="none")
                if m_eef[t]:
                    ax.scatter([uv_eef[t, 0]], [uv_eef[t, 1]], c="yellow", s=40,
                               edgecolors="black", linewidths=0.8, zorder=5)
                if m_goal[t]:
                    ax.scatter([uv_goal[t, 0]], [uv_goal[t, 1]], c="cyan", s=40,
                               edgecolors="black", linewidths=0.8, zorder=6, marker="X")
                ax.set_title(f"t={t}", fontsize=8)
                ax.set_xlim([0, W]); ax.set_ylim([H, 0]); ax.axis("off")
            fig.suptitle(f"{demo_key}  T={T}  red/yellow=eef  lime/cyan=actions_abs goal  "
                         f"|  pos_err mean={pos_err.mean():.3f}m max={pos_err.max():.3f}m",
                         fontsize=10)
            fig.tight_layout()
            out_path = os.path.join(out_dir, f"{demo_key}.png")
            fig.savefig(out_path, dpi=120, bbox_inches="tight")
            plt.close(fig)

        # ---- summary ------------------------------------------------------------
        if agg_pos:
            allp = np.concatenate(agg_pos)
            print(f"\n=== SUMMARY over {len(agg_pos)} episodes ===")
            print(f"  pos_err (m): mean={allp.mean():.4f}  median={np.median(allp):.4f}  "
                  f"p95={np.percentile(allp,95):.4f}  max={allp.max():.4f}")
            if agg_rot:
                allr = np.concatenate(agg_rot)
                print(f"  rot_err (deg): mean={allr.mean():.3f}  median={np.median(allr):.3f}  "
                      f"p95={np.percentile(allr,95):.3f}  max={allr.max():.3f}")
            print(f"  episodes with gripper passthrough mismatch: {n_grip_bad}")
            print("  (pos_err ~ a few cm and rot_err ~ a few deg is expected: it is the gap")
            print("   between the commanded OSC goal and the eef pose actually reached one step later.)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--file",
        default=None, required=True,
    )
    ap.add_argument("--camera", default="agentview")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--frames-per-demo", type=int, default=12)
    ap.add_argument("--grid-cols", type=int, default=4)
    ap.add_argument("--base-body", default="robot0_base")
    ap.add_argument("--skip-structure", action="store_true")
    args = ap.parse_args()

    if not args.skip_structure:
        check_hdf5_structure(args.file)
    verify_actions_abs(
        args.file,
        camera_name=args.camera,
        out_dir=args.out_dir,
        max_episodes=args.max_episodes,
        frames_per_demo=args.frames_per_demo,
        grid_cols=args.grid_cols,
        base_body=args.base_body,
    )


if __name__ == "__main__":
    main()
