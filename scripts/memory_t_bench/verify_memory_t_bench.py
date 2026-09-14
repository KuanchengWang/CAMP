"""Round-trip verify: download each task from HF and confirm structure + counts."""
from __future__ import annotations

import zarr
from huggingface_hub import hf_hub_download

REPO_ID = "harrywang01/Memory-T-Bench"
EXPECTED = {
    "multi-goals":  (320,  94636),
    "swap-shuffle":      (320, 118629),
    "swap-direct":       (320, 105615),
    "find-track": (320,  91807),
}
EXPECTED_INSTRUCTION = {
    "multi-goals":  "push the gray T block to overlap with each of the three target areas only once",
    "swap-shuffle":      "use the empty target area as a buffer to shuffle the blue and red T-blocks into each other's original starting area",
    "swap-direct":       "push the blue and red T-blocks to the middle, stop on the black dot, then swap them to overlap with each other's starting area",
    "find-track": "push the gray T block from the starting area to the overlap with the target area on the opposite side",
}

print(f"{'task':24s} {'eps':>5s} {'steps':>8s} {'img':>20s} {'action':>15s} {'state':>15s}  status")
print("-" * 120)

all_ok = True
for task, (exp_ep, exp_steps) in EXPECTED.items():
    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"{task}/data.zarr.zip",
        repo_type="dataset",
    )
    root = zarr.open(zarr.ZipStore(path, mode="r"), mode="r")
    ends = root["meta/episode_ends"][:]
    n_ep = len(ends)
    n_steps = int(ends[-1])
    img_sh = tuple(root["data/img"].shape)
    act_sh = tuple(root["data/action"].shape)
    sta_sh = tuple(root["data/state"].shape)
    state_ok = (sta_sh[1] == 2)
    # zarr 2.12 has a quirk where Group.array_keys() asserts on a group named "meta".
    # Iterate the group directly instead.
    keys_data = set(root["data"])
    keys_meta = set(root["meta"])
    extras = sorted(keys_data - {"img", "action", "state", "language_instruction"}) + [f"meta/{k}" for k in sorted(keys_meta - {"episode_ends"})]
    # language_instruction checks
    instr_arr = root["data/language_instruction"]
    instr_ok = (instr_arr.shape == (n_steps,)
                and str(instr_arr[0]) == EXPECTED_INSTRUCTION[task]
                and str(instr_arr[-1]) == EXPECTED_INSTRUCTION[task])
    ok = (n_ep == exp_ep and n_steps == exp_steps and not extras and state_ok and instr_ok)
    all_ok &= ok
    status = "OK" if ok else f"MISMATCH (extras={extras})"
    print(f"{task:24s} {n_ep:>5d} {n_steps:>8d} {str(img_sh):>20s} {str(act_sh):>15s} {str(sta_sh):>15s}  {status}")

print()
print("ALL OK" if all_ok else "VERIFICATION FAILED")
