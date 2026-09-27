#!/bin/bash
# Run a command inside the camp-rmbench image with the RMBench repo as working directory.
#   RMBENCH=~/rmbench  STAGE1=<dir with <task>/best_model.pt>  STAGE2=<dir with <task>/checkpoints/*.ckpt>
#   STAGE2_EXTRA=<second dir holding more <task> run dirs (optional)>  EVAL_OUT=~/rmbench_eval
# Example: ./docker_rmbench.sh python /workspace/scripts/rmbench/eval/rmbench_eval.py eval --task swap_T --ckpt epoch_0600
set -e
CAMP_REPO=${CAMP_REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}
RMBENCH=${RMBENCH:-$HOME/rmbench}
EVAL_OUT=${EVAL_OUT:-$HOME/rmbench_eval}
mkdir -p "$EVAL_OUT"
M=(-v "$RMBENCH:/rmbench" -v "$CAMP_REPO:/workspace" -v "$CAMP_REPO/scripts/rmbench/eval/policy_CAMP:/rmbench/policy/CAMP:ro" -v "$EVAL_OUT:/eval")
[ -n "$STAGE1" ] && M+=(-v "$STAGE1:/workspace/data/rmbench_runs:ro")
[ -n "$STAGE2" ] && M+=(-v "$STAGE2:/workspace/data/rmbench_stage2:ro")
if [ -n "$STAGE2_EXTRA" ]; then for d in "$STAGE2_EXTRA"/*/; do M+=(-v "${d%/}:/workspace/data/rmbench_stage2/$(basename "$d"):ro"); done; fi
[ -n "$DATA" ] && M+=(-v "$DATA:/workspace/data/rmbench:ro")
exec docker run --rm ${DOCKER_FLAGS:--i} --gpus all --ipc host --ulimit nofile=65535 -u "$(id -u):$(id -g)" \
    -e HOME=/tmp -e NVIDIA_DRIVER_CAPABILITIES=all -e CAMP_ROOT=/workspace -e PYTHONPATH=/workspace:/workspace/third_party/diffusion_policy \
    -e CAMP_STRICT_SUCCESS=${CAMP_STRICT_SUCCESS:-0} -e CAMP_SWAP_RB=${CAMP_SWAP_RB:-1} -e CAMP_JPEG=${CAMP_JPEG:-0} -e CAMP_ACTION_CLIP=${CAMP_ACTION_CLIP:-range} -e CAMP_HOLD_EPS=${CAMP_HOLD_EPS:-0.003} -e CAMP_CLIP_SLACK=${CAMP_CLIP_SLACK:-0.05} ${NAME:+--name $NAME} "${M[@]}" -w /rmbench camp-rmbench:latest "$@"
