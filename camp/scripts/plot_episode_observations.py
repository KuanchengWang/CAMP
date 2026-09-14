#!/usr/bin/env python3
"""
Plot the observations of selected demos from a robomimic-style hdf5.

Per demo it writes to ``<output_dir>/<demo>/``:

  * **Per-step cards** (the main thing): ``steps/step_NNNN.png`` for every
    timestep — the camera image(s) at step t side by side, plus a monospace
    text block with all the low-dim obs / actions at that step. Throttle with
    ``--step_stride`` (e.g. 5 = every 5th step); disable with ``--no_per_step``.
  * **Per-episode summary**: ``obs__<key>__frames.png`` (a grid of evenly
    sampled frames) for each image obs, ``obs__<key>.png`` (time-series) for
    each low-dim obs, ``actions.png`` / ``actions_abs.png`` / ``rewards.png`` /
    ``dones.png``, and ``_meta.txt``. Skip with ``--no_summary``.

Usage
-----
python -m camp.scripts.plot_episode_observations \
    --hdf5_path data/image_uncover.hdf5 \
    --output_dir outputs/uncover_obs_viz \
    --n_demos 4              # or: --demos demo_1,demo_42,demo_77
    --step_stride 1          # every step
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _is_image(arr: np.ndarray) -> bool:
    return arr.ndim == 4 and arr.shape[-1] in (1, 3, 4) and np.issubdtype(arr.dtype, np.integer)


def _is_numeric(arr: np.ndarray) -> bool:
    return np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)


def _fmt_vec(v) -> str:
    a = np.atleast_1d(np.asarray(v)).ravel()
    return "[" + ", ".join(f"{x:+.4f}" for x in a) + "]"


def _truncate(v, n=300):
    s = str(v)
    return s if len(s) <= n else s[:n] + f"  …(+{len(s) - n} chars)"


# ---------------------------------------------------------------------------
# summary plots
# ---------------------------------------------------------------------------

def _plot_image_grid(frames: np.ndarray, title: str, out_path: Path, n_frames: int):
    T = len(frames)
    idx = np.unique(np.linspace(0, T - 1, min(n_frames, T)).round().astype(int))
    ncols = min(8, len(idx)); nrows = (len(idx) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.3 * nrows), squeeze=False)
    for i, t in enumerate(idx):
        ax = axes[i // ncols][i % ncols]
        ax.imshow(frames[t]); ax.set_title(f"t={t}", fontsize=7); ax.axis("off")
    for j in range(len(idx), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle(f"{title}  —  shape {tuple(frames.shape)} {frames.dtype}; showing {len(idx)}/{T} frames", fontsize=9)
    fig.tight_layout(); fig.savefig(out_path, bbox_inches="tight", dpi=110); plt.close(fig)


def _plot_timeseries(arr: np.ndarray, title: str, out_path: Path):
    a = np.asarray(arr)
    if a.ndim == 1:
        a = a[:, None]
    T = a.shape[0]; D = int(np.prod(a.shape[1:]))
    a = a.reshape(T, D).astype(np.float64)
    fig, ax = plt.subplots(figsize=(max(6.0, T / 60.0), 3.0 + 0.12 * min(D, 20)))
    for d in range(D):
        ax.plot(np.arange(T), a[:, d], lw=1.0, label=(f"dim {d}" if D <= 16 else None))
    ax.set_xlabel("timestep")
    ax.set_title(f"{title}  —  shape {tuple(np.asarray(arr).shape)}", fontsize=9)
    if D <= 16:
        ax.legend(fontsize=7, ncol=min(D, 8), loc="upper right")
    ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout(); fig.savefig(out_path, bbox_inches="tight", dpi=120); plt.close(fig)


# ---------------------------------------------------------------------------
# per-step card
# ---------------------------------------------------------------------------

def _plot_step_card(t: int, T: int, img_keys, img_arrays, scalar_lines, title: str, out_path: Path):
    """One PNG for step t: the image obs at t side-by-side + a text block of scalars."""
    n_imgs = len(img_keys)
    ncols = max(1, n_imgs)
    # 2 rows: images on top, text panel (spanning) on the bottom
    fig = plt.figure(figsize=(3.4 * ncols, 3.6 + 0.18 * len(scalar_lines)))
    gs = fig.add_gridspec(2, ncols, height_ratios=[3.2, max(1.0, 0.14 * len(scalar_lines))])
    for c, k in enumerate(img_keys):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(img_arrays[k][t]); ax.set_title(k, fontsize=8); ax.axis("off")
    ax_txt = fig.add_subplot(gs[1, :]); ax_txt.axis("off")
    ax_txt.text(0.0, 1.0, "\n".join(scalar_lines), va="top", ha="left",
                family="monospace", fontsize=7.5, transform=ax_txt.transAxes)
    fig.suptitle(f"{title}   step {t} / {T - 1}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, bbox_inches="tight", dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    import h5py
    ap = argparse.ArgumentParser(description="Plot observations of selected hdf5 demos (per-step cards + per-episode summary).")
    ap.add_argument("--hdf5_path", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--demos", default=None, help="comma-separated demo names; overrides --n_demos")
    ap.add_argument("--n_demos", type=int, default=4, help="number of demos to pick, evenly spaced (default 4)")
    ap.add_argument("--n_frames", type=int, default=16, help="frames per image stream in the summary grid")
    ap.add_argument("--step_stride", type=int, default=1, help="write a per-step card every Nth step (default 1 = every step)")
    ap.add_argument("--no_per_step", action="store_true", help="skip the per-step cards")
    ap.add_argument("--no_summary", action="store_true", help="skip the per-episode summary plots")
    ap.add_argument("--hdf5_group", default="data")
    args = ap.parse_args()

    f = h5py.File(args.hdf5_path, "r")
    try:
        g = f[args.hdf5_group]
        all_demos = sorted(g.keys(), key=lambda k: int(k.split("_")[-1]) if k.split("_")[-1].isdigit() else 0)
        if args.demos:
            demos = [d.strip() for d in args.demos.split(",") if d.strip()]
            for d in demos:
                if d not in all_demos:
                    raise KeyError(f"demo '{d}' not in {args.hdf5_path} (have {len(all_demos)} demos)")
        else:
            sel = np.unique(np.linspace(0, len(all_demos) - 1, max(1, args.n_demos)).round().astype(int))
            demos = [all_demos[i] for i in sel]
        print(f"hdf5: {args.hdf5_path}  |  group: {args.hdf5_group}  |  demos: {demos}  |  "
              f"per_step={'off' if args.no_per_step else f'on (stride {args.step_stride})'}  summary={'off' if args.no_summary else 'on'}")

        out_root = Path(args.output_dir); out_root.mkdir(parents=True, exist_ok=True)
        for dn in demos:
            dg = g[dn]
            d_out = out_root / dn; d_out.mkdir(parents=True, exist_ok=True)
            T_demo = int(dg.attrs.get("num_samples", -1))
            obs_keys = sorted(dg["obs"].keys()) if "obs" in dg else []

            # --- load once: image obs (as uint8 arrays) + numeric low-dim obs + actions ---
            img_keys, img_arrays = [], {}
            scalar_arrays = {}   # key -> (T, D) float
            skipped = []
            for k in obs_keys:
                arr = np.asarray(dg["obs"][k][...])
                if _is_image(arr):
                    img_keys.append(k); img_arrays[k] = arr
                elif _is_numeric(arr):
                    scalar_arrays[f"obs/{k}"] = np.atleast_2d(arr.reshape(len(arr), -1)).astype(np.float64) if arr.ndim >= 1 else arr
                else:
                    skipped.append(f"obs/{k} ({arr.dtype}, {tuple(arr.shape)})")
            for k in ("actions", "actions_abs", "rewards", "dones"):
                if k in dg:
                    arr = np.asarray(dg[k][...])
                    if _is_numeric(arr):
                        scalar_arrays[k] = arr.reshape(len(arr), -1).astype(np.float64)
            T = next(iter(img_arrays.values())).shape[0] if img_arrays else (
                next(iter(scalar_arrays.values())).shape[0] if scalar_arrays else 0)
            print(f"\n=== {dn}  (num_samples={T_demo}, T={T})  ->  {d_out}")

            # --- per-episode summary ---
            if not args.no_summary:
                for k in img_keys:
                    _plot_image_grid(img_arrays[k], f"{dn}  obs/{k}", d_out / f"obs__{k}__frames.png", args.n_frames)
                for k, a2 in scalar_arrays.items():
                    safe = k.replace("/", "__")
                    name = f"obs__{k.split('/',1)[1]}.png" if k.startswith("obs/") else f"{k}.png"
                    _plot_timeseries(a2, f"{dn}  {k}", d_out / name)
                with open(d_out / "_meta.txt", "w") as mf:
                    mf.write(f"demo            : {dn}\n")
                    mf.write(f"hdf5            : {args.hdf5_path}\n")
                    mf.write(f"num_samples / T : {T_demo} / {T}\n")
                    mf.write(f"top-level keys  : {list(dg.keys())}\n")
                    mf.write(f"obs keys        : {obs_keys}\n")
                    if skipped:
                        mf.write(f"skipped (non-numeric, non-image): {skipped}\n")
                    mf.write("attrs:\n")
                    for ak, av in dg.attrs.items():
                        mf.write(f"  {ak}: {_truncate(av)}\n")
                    if "obs" in dg and "language_instruction" in dg["obs"]:
                        li = np.asarray(dg["obs"]["language_instruction"][...])
                        if len(li):
                            v = li[0]
                            mf.write(f"language_instruction[0]: {v.decode() if isinstance(v, (bytes, bytearray, np.bytes_)) else v}\n")
                print(f"  summary: {len(img_keys)} image grid(s), {len(scalar_arrays)} time-series, _meta.txt"
                      + (f"  (skipped {skipped})" if skipped else ""))

            # --- per-step cards ---
            if not args.no_per_step and T > 0 and img_keys:
                steps_dir = d_out / "steps"; steps_dir.mkdir(parents=True, exist_ok=True)
                stride = max(1, int(args.step_stride))
                ts = list(range(0, T, stride))
                if (T - 1) not in ts:
                    ts.append(T - 1)
                w = max(4, len(str(T - 1)))
                for t in ts:
                    lines = []
                    for k, a2 in scalar_arrays.items():
                        lines.append(f"{k:<24s} {_fmt_vec(a2[t])}")
                    _plot_step_card(t, T, img_keys, img_arrays, lines, dn, steps_dir / f"step_{t:0{w}d}.png")
                print(f"  per-step: {len(ts)} cards -> {steps_dir}/step_*.png")
        print(f"\nDone. One folder per demo under: {out_root}")
    finally:
        f.close()


if __name__ == "__main__":
    main()
