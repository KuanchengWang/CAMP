#!/usr/bin/env bash
# One-command CAMP pipeline: Stage 1 (memory pretraining) -> Stage 2 (memory-conditioned
# Diffusion Policy) -> evaluation. Everything lands under data/outputs/camp/<benchmark>/<task>/.
#
#   bash scripts/run_camp.sh <benchmark> <task> [--frozen] [--smoke] [--skip-stage1] [--out DIR]
#                            [--n-test N] [-- <hydra overrides for both stages>]
#
#   benchmark  memory_t_bench | memory_manip_bench
#   task       memory_t_bench: multi_goals swap_direct swap_shuffle find_track
#              memory_manip_bench: uncover_blocks swap_block probe_insert button_lightbulb
#                                  stack_lego find_soda open_door
#   --frozen        keep the memory frozen in Stage 2 (Memory-T-Bench only; default: finetune)
#   --smoke         a few optimisation steps and one short rollout per stage (~3 min end-to-end)
#   --skip-stage1   reuse <out>/stage1_memory/best_model.pt from an earlier run
#   --n-test N      evaluation episodes (default 50)
#
# Examples
#   bash scripts/run_camp.sh memory_t_bench multi_goals --smoke
#   bash scripts/run_camp.sh memory_t_bench swap_direct --frozen
#   bash scripts/run_camp.sh memory_manip_bench find_soda -- training.seed=1
#
# Weights & Biases logging is online when WANDB_API_KEY is set and offline otherwise.
set -euo pipefail

if [[ $# -lt 2 ]]; then sed -n '2,22p' "$0"; exit 2; fi
BENCH=$1; TASK=$2; shift 2
MODE=finetune; SMOKE=0; SKIP1=0; OUT=""; N_TEST=50; EXTRA=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --frozen) MODE=frozen ;;
    --smoke) SMOKE=1 ;;
    --skip-stage1) SKIP1=1 ;;
    --out) OUT=$2; shift ;;
    --n-test) N_TEST=$2; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

case $BENCH in
  memory_t_bench)
    S1_CFG=pretrain_memory_image
    S2_CFG=train_camp_image_$MODE
    TASK_CFG=memory_t_bench/${TASK}_image_camp_$MODE ;;
  memory_manip_bench)
    if [[ $MODE == frozen ]]; then echo "Memory-Manip-Bench has only the finetuned variant" >&2; exit 2; fi
    S1_CFG=pretrain_memory_image_3d
    S2_CFG=train_camp_image_3d_finetune
    TASK_CFG=memory_manip_bench/${TASK}_image_camp_finetune ;;
  *) echo "benchmark must be memory_t_bench or memory_manip_bench" >&2; exit 2 ;;
esac
MEMORY_TASK=$BENCH/$TASK
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$ROOT/data/outputs/camp/$BENCH/$TASK}
S1=$OUT/stage1_memory; S2=$OUT/stage2_$MODE; EV=$OUT/eval_$MODE

LOG=offline; [[ -n ${WANDB_API_KEY:-} ]] && LOG=online
S1_ARGS=("memory_pretrain.log_mode=$([[ $LOG == online ]] && echo wandb || echo local)")
S2_ARGS=("logging.mode=$LOG" "rollout_mode=local")
EV_ARGS=(--override "task.env_runner.n_test=$N_TEST")
if [[ $SMOKE == 1 ]]; then
  S1_ARGS+=(memory_pretrain.num_epochs=2 memory_pretrain.batch_size=2 memory_pretrain.num_workers=0
            "memory_pretrain.past_consistency_n_steps=[1,2]")
  [[ $BENCH == memory_manip_bench ]] && S1_ARGS+=(memory_pretrain.viz_every_n_epochs=0 memory_pretrain.val_ratio=0.25)
  S2_ARGS+=(training.debug=true training.resume=false
            dataloader.batch_size=2 dataloader.num_workers=0 dataloader.persistent_workers=false
            val_dataloader.batch_size=2 val_dataloader.num_workers=0 val_dataloader.persistent_workers=false
            task.env_runner.n_train=1 task.env_runner.n_train_vis=0 task.env_runner.n_test=1
            task.env_runner.n_test_vis=1 task.env_runner.max_steps=24)
  EV_ARGS=(--override task.env_runner.n_train=0 --override task.env_runner.n_test=1
           --override task.env_runner.n_test_vis=1 --override task.env_runner.max_steps=24)
fi

banner() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
cd "$ROOT"
banner "CAMP  benchmark=$BENCH  task=$TASK  stage2=$MODE  smoke=$SMOKE  out=$OUT"

if [[ $SKIP1 == 1 ]]; then
  banner "Stage 1 skipped, using $S1/best_model.pt"
else
  banner "Stage 1: memory pretraining  ($S1_CFG, memory_task=$MEMORY_TASK)"
  python train.py --config-name="$S1_CFG" "memory_task=$MEMORY_TASK" "hydra.run.dir=$S1" "${S1_ARGS[@]}" "${EXTRA[@]}"
fi
CKPT=$S1/best_model.pt
[[ -f $CKPT ]] || { echo "Stage-1 checkpoint not found: $CKPT" >&2; exit 1; }

banner "Stage 2: memory-conditioned Diffusion Policy  ($S2_CFG, task=$TASK_CFG)"
python train.py --config-name="$S2_CFG" "task=$TASK_CFG" "lstm_checkpoint_path=$CKPT" "hydra.run.dir=$S2" "${S2_ARGS[@]}" "${EXTRA[@]}"
S2_CKPT=$S2/checkpoints/latest.ckpt
[[ -f $S2_CKPT ]] || { echo "Stage-2 checkpoint not found: $S2_CKPT" >&2; exit 1; }

banner "Evaluation: $N_TEST episodes with $S2_CKPT"
python eval.py --checkpoint "$S2_CKPT" --output_dir "$EV" --rollout_mode local --force-output "${EV_ARGS[@]}"

banner "Done. Memory: $CKPT | policy: $S2_CKPT | results: $EV/eval_summary.json"
