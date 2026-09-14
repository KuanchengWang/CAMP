"""Copy a robosuite low-dim demo.hdf5 and inject the `peg_focus_view` camera
(plus its target anchor) into every demo's stored `model_file` XML, so that a
subsequent `dataset_states_to_obs.py --camera_names peg_focus_view ...` run can
render it. Camera pose is copied verbatim from InsertPegVision.

Usage:
    python scripts/patch_demo_add_peg_focus_view.py <in_demo.hdf5> <out_demo.hdf5>
"""
import shutil
import sys

import h5py

_INJECT = (
    '<body name="peg_focus_anchor" pos="-0.22 0 0.94">'
    '<geom name="peg_focus_anchor_geom" type="sphere" size="0.001" '
    'rgba="0 0 0 0" group="2" conaffinity="0" contype="0"/></body>'
    '<camera name="peg_focus_view" pos="0.44 0 1.27" mode="targetbody" '
    'target="peg_focus_anchor" fovy="50"/>'
)


def patch_xml(xml: str) -> str:
    if 'name="peg_focus_view"' in xml:
        return xml
    idx = xml.rfind("</worldbody>")
    if idx < 0:
        raise ValueError("no </worldbody> in model xml")
    return xml[:idx] + _INJECT + xml[idx:]


def main():
    src, dst = sys.argv[1], sys.argv[2]
    shutil.copyfile(src, dst)
    with h5py.File(dst, "a") as f:
        demos = list(f["data"].keys())
        n_patched = 0
        for d in demos:
            grp = f["data"][d]
            if "model_file" not in grp.attrs:
                continue
            xml = grp.attrs["model_file"]
            new_xml = patch_xml(xml)
            if new_xml != xml:
                grp.attrs["model_file"] = new_xml
                n_patched += 1
        print(f"patched {n_patched}/{len(demos)} demos in {dst}")


if __name__ == "__main__":
    main()
