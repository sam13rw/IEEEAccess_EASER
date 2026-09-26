#!/bin/bash
# Launcher for evaluation cells.
#
# Usage:
#   ./run_eval.sh single <backbone> <eval_dataset> <condition> [ft] [seed] [gpu]
#       e.g. ./run_eval.sh single qwen arc_challenge proposed arc_easy 40 0
#       e.g. ./run_eval.sh single qwen arc_challenge base
#
#   ./run_eval.sh base <backbone> [num_gpus]
#       Evaluate the un-fine-tuned backbone on all 5 eval datasets (retention baseline).
#
#   ./run_eval.sh grid <backbone> [num_gpus]
#       Evaluate ALL fine-tuned cells: 9 (ft,eval) pairs x 3 losses x 7 seeds = 189 cells.
#
# NOTE: arrays below mirror experiment_config.json. Keep them in sync if you edit the JSON.

set -u
export TOKENIZERS_PARALLELISM=false

PAIRS=(
  "math:gsm8k"
  "boolq:race_middle"
  "boolq:race_high"
  "openbookqa:arc_easy"
  "openbookqa:arc_challenge"
  "race_middle:race_high"
  "race_high:race_middle"
  "arc_easy:arc_challenge"
  "arc_challenge:arc_easy"
)
EVAL_DATASETS=(gsm8k race_middle race_high arc_easy arc_challenge)
LOSSES=(ce switch proposed)
SEEDS=(40 41 42 43 44 45 46)

print_usage() {
    echo "Usage:"
    echo "  ./run_eval.sh single <backbone> <eval_dataset> <condition> [ft] [seed] [gpu]"
    echo "  ./run_eval.sh base <backbone> [num_gpus]"
    echo "  ./run_eval.sh grid <backbone> [num_gpus]"
}

run_single() {
    local backbone="$1" eval_ds="$2" cond="$3" ft="${4:-}" seed="${5:-}" gpu="${6:-0}"
    if [ "$cond" = "base" ]; then
        CUDA_VISIBLE_DEVICES="$gpu" python eval_cell.py \
            --backbone "$backbone" --eval_dataset "$eval_ds" --condition base
    else
        CUDA_VISIBLE_DEVICES="$gpu" python eval_cell.py \
            --backbone "$backbone" --eval_dataset "$eval_ds" --condition "$cond" \
            --fine_tune_dataset "$ft" --seed "$seed"
    fi
}

run_base() {
    local backbone="$1" num_gpus="${2:-4}" idx=0
    for eval_ds in "${EVAL_DATASETS[@]}"; do
        local gpu=$(( idx % num_gpus ))
        CUDA_VISIBLE_DEVICES="$gpu" python eval_cell.py \
            --backbone "$backbone" --eval_dataset "$eval_ds" --condition base \
            > "log_eval_${backbone}_${eval_ds}_base.txt" 2>&1 &
        idx=$(( idx + 1 ))
        if (( idx % num_gpus == 0 )); then wait -n; fi
    done
    wait
    echo "Base eval complete for backbone=$backbone"
}

run_grid() {
    local backbone="$1" num_gpus="${2:-4}" idx=0
    for pair in "${PAIRS[@]}"; do
        local ft="${pair%%:*}" eval_ds="${pair##*:}"
        for loss in "${LOSSES[@]}"; do
            for seed in "${SEEDS[@]}"; do
                local gpu=$(( idx % num_gpus ))
                CUDA_VISIBLE_DEVICES="$gpu" python eval_cell.py \
                    --backbone "$backbone" --eval_dataset "$eval_ds" --condition "$loss" \
                    --fine_tune_dataset "$ft" --seed "$seed" \
                    > "log_eval_${backbone}_${ft}_to_${eval_ds}_${loss}_seed${seed}.txt" 2>&1 &
                idx=$(( idx + 1 ))
                if (( idx % num_gpus == 0 )); then wait -n; fi
            done
        done
    done
    wait
    echo "Grid eval complete for backbone=$backbone"
}

if [ $# -lt 1 ]; then print_usage; exit 1; fi
mode="$1"; shift
case "$mode" in
    single) run_single "$@" ;;
    base)   run_base "$@" ;;
    grid)   run_grid "$@" ;;
    *)      print_usage; exit 1 ;;
esac
