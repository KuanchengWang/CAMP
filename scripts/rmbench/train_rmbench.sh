#!/usr/bin/env bash
# CAMP on one RMBench task, with the settings of the released checkpoints:
# download + convert the official demonstrations -> Stage 1 memory -> Stage 2 CAMP policy.
# Run inside the `camp` container from the repository root.
#
#   bash scripts/rmbench/train_rmbench.sh <task> [--stage data|1|2|all] [--out DIR] [-- <Stage-2 hydra overrides>]
#
#   task     rearrange_blocks blocks_ranking_try put_back_block battery_try swap_T swap_blocks
#            cover_blocks observe_and_pickup press_button
#   --stage  data: download (TianxingChen/RMBench on Hugging Face) and convert the 50 demonstrations
#            1: Stage-1 memory pretraining   2: Stage-2 CAMP training   all (default): data, 1 and 2
#   --out    run root (default data/outputs/rmbench/<task>); Stage 1 -> <out>/stage1_memory,
#            Stage 2 -> <out>/stage2 (EMA evaluation checkpoints epoch_0100.ckpt, epoch_0200.ckpt, ...)
#
# Evaluate the Stage-2 checkpoints afterwards with scripts/rmbench/eval/rmbench_eval.py (camp-rmbench image).
set -euo pipefail

if [[ $# -lt 1 ]]; then sed -n '2,15p' "$0"; exit 2; fi
TASK=$1; shift
STAGE=all; OUT=""; EXTRA=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --stage) STAGE=$2; shift ;;
    --out) OUT=$2; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
OUT=${OUT:-data/outputs/rmbench/$TASK}

# Released settings. Stage 1: batch size (long demonstrations use smaller batches to fit a 48 GB GPU)
# and epochs. Stage 2: epochs (400 with the memory frozen, then joint finetuning of memory + policy).
declare -A S1_BATCH=([rearrange_blocks]=8 [blocks_ranking_try]=2 [put_back_block]=8 [battery_try]=4 [swap_T]=8
                     [swap_blocks]=8 [cover_blocks]=4 [press_button]=8 [observe_and_pickup]=8)
declare -A S1_EPOCHS=([observe_and_pickup]=900)
declare -A S2_EPOCHS=([put_back_block]=1000)
if [[ -z ${S1_BATCH[$TASK]+x} ]]; then echo "unknown RMBench task: $TASK" >&2; exit 2; fi

if [[ $STAGE == data || $STAGE == all ]]; then
  if [[ ! -f data/rmbench/converted/$TASK.hdf5 ]]; then
    huggingface-cli download TianxingChen/RMBench --repo-type dataset \
        --include "data/$TASK/demo_clean/data/*" --local-dir data/rmbench/raw
    python scripts/rmbench/convert_rmbench.py --src data/rmbench/raw/data --task "$TASK" \
        --out "data/rmbench/converted/$TASK.hdf5"
  fi
fi

if [[ $STAGE == 1 || $STAGE == all ]]; then
  python train.py --config-name=pretrain_memory_rmbench "memory_task=rmbench/$TASK" \
      "memory_pretrain.batch_size=${S1_BATCH[$TASK]}" "memory_pretrain.num_epochs=${S1_EPOCHS[$TASK]:-300}" \
      "hydra.run.dir=$OUT/stage1_memory"
fi

if [[ $STAGE == 2 || $STAGE == all ]]; then
  python train.py --config-name=train_camp_rmbench_finetune "task=rmbench/${TASK}_image_camp_finetune" \
      "lstm_checkpoint_path=$OUT/stage1_memory/best_model.pt" "training.num_epochs=${S2_EPOCHS[$TASK]:-600}" \
      "hydra.run.dir=$OUT/stage2" "${EXTRA[@]}"
fi
