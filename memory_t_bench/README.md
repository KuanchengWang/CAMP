# Memory-T-Bench

Partially observable, contact-rich 2D pushing tasks derived from
[Push-T](https://diffusion-policy.cs.columbia.edu/) (pymunk). The current
observation never reveals what to do next; the agent must remember what it
already did or found out.

<table align="center">
<tr>
<td align="center" width="25%"><img src="../media/memory_t_bench/multi_goals.gif" width="210"><br><b>Multi-Goals</b></td>
<td align="center" width="25%"><img src="../media/memory_t_bench/swap_direct.gif" width="210"><br><b>Swap-Direct</b></td>
<td align="center" width="25%"><img src="../media/memory_t_bench/swap_shuffle.gif" width="210"><br><b>Swap-Shuffle</b></td>
<td align="center" width="25%"><img src="../media/memory_t_bench/find_track.gif" width="210"><br><b>Find-Track</b></td>
</tr>
</table>

| task (config name) | website name | image env | keypoint env | what to do | what must be remembered | success criterion |
|---|---|---|---|---|---|---|
| `multi_goals` | Multi-Goals | `PushTImageThreeGoalsEnv` | `PushTKeypointsThreeGoalsEnv` | Push the gray T block onto each of the three target areas, each of them only once, in any order. | which targets are already done | each goal counts as reached at ≥ 85 % block–goal overlap; all three reached, none twice |
| `swap_direct` | Swap-Direct | `PushTImageTwoSwapEnv` | `PushTTwoSwapEnv` | Push the blue and red T blocks to the middle, stop on the black dot, then move each block into the other's starting area. | where each T block started | both blocks ≥ 85 % overlap with the other's start area |
| `swap_shuffle` | Swap-Shuffle | `PushTImageThreeGoalsSwapEnv` | `PushTThreeGoalsSwapEnv` | Use the empty target area as a buffer to shuffle the blue and red T blocks into each other's starting area. | where each T block started | both blocks ≥ 85 % overlap with the other's start area |
| `find_track` | Find-Track | `PushTImageFrictionThreeTracksEnv` | `PushTKeypointsFrictionThreeTracksEnv` | Push the gray T block from the starting area through one of three tracks to the target area on the opposite side; two tracks are impassable. | which track is passable | ≥ 85 % overlap with the target area; a re-tried track fails the episode |

The gifs above are demonstrations from the released dataset, replayed and drawn at 1024×1024 with
`scripts/memory_t_bench/render_demo_gif.py` (every episode is reproducible: episode *i* was collected
with `env.seed(i)`, so replaying its recorded actions regenerates it at any resolution). The overlap criterion is 85 % for every task; it is a
constructor argument of the envs (`success_threshold` / `coverage_threshold`) and can be
overridden per rollout, e.g. `task.env_runner.success_threshold=0.9` for Multi-Goals. Environment sources: [`envs/`](envs/). Image envs return a 96×96 RGB render
plus the 2-D agent position; keypoint envs return the block keypoints and are
what the collection scripts drive.

## Data

Released as [`harrywang01/Memory-T-Bench`](https://huggingface.co/datasets/harrywang01/Memory-T-Bench),
one `<task>/data.zarr.zip` per task (320 episodes each; `data/{img,state,action}`,
`meta/episode_ends`; no privileged arrays). CAMP's Memory-T configs download the
task on first use (`huggingface-cli login` first if the dataset is gated).

Collect your own demonstrations with the mouse (one script per task):

```bash
python scripts/memory_t_bench/collect_multi_goals.py  -o data/memory_t_bench/multi_goals.zarr
python scripts/memory_t_bench/collect_swap_direct.py  -o data/memory_t_bench/swap_direct.zarr
python scripts/memory_t_bench/collect_swap_shuffle.py -o data/memory_t_bench/swap_shuffle.zarr
python scripts/memory_t_bench/collect_find_track.py   -o data/memory_t_bench/find_track.zarr
```

Hover the mouse near the agent to start, `R` retries, `Q` quits, `Space`
pauses. The recorded zarrs also contain privileged arrays (keypoints, goal
indicators, hidden task variables); `scripts/memory_t_bench/package_memory_t_bench.py`
strips them into the release layout and `downsample_zarr.py` resizes images.
