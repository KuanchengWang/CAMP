#!/usr/bin/env bash
# =============================================================================
#  docker_run.sh — build the CAMP image and run commands inside it
#
#    ./docker_run.sh build                 build (or rebuild) camp:latest
#    ./docker_run.sh shell                 interactive shell (repo mounted at /workspace)
#    ./docker_run.sh train <hydra args>    python train.py <hydra args>
#    ./docker_run.sh eval  <args>          python eval.py <args>
#    ./docker_run.sh test  [pytest args]   run the test-suite
#    ./docker_run.sh camp  <bench> <task>   Stage 1 -> Stage 2 -> eval (scripts/run_camp.sh)
#    ./docker_run.sh run   <command...>    any command
#
#  Environment:
#    GPU=0            pick GPU(s) (sets NVIDIA_VISIBLE_DEVICES; default: all)
#    WANDB_API_KEY    Weights & Biases key (optional)
#    HF_TOKEN         Hugging Face token (needed for gated / private datasets)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

[[ $# -lt 1 ]] && { sed -n '2,17p' "$0"; exit 1; }
ACTION="$1"; shift
[[ -n "${GPU:-}" ]] && export NVIDIA_VISIBLE_DEVICES="$GPU"

case "$ACTION" in
  build) docker compose build "$@" ;;
  shell) docker compose run --rm dev bash ;;
  train) docker compose run --rm dev python train.py "$@" ;;
  eval)  docker compose run --rm dev python eval.py "$@" ;;
  test)  docker compose run --rm dev python -m pytest tests "$@" ;;
  camp)  docker compose run --rm dev bash scripts/run_camp.sh "$@" ;;
  run)   docker compose run --rm dev "$@" ;;
  *) echo "unknown action: $ACTION"; exit 1 ;;
esac
