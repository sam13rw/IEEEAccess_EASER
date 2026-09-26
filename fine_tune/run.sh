#!/bin/bash
# Launcher for fine-tuning grid cells.
#
# Usage:
#   ./run.sh single <backbone> <dataset> <loss> <seed> [gpu]
#       e.g. ./run.sh single qwen arc_easy proposed 40 0
#
#   ./run.sh grid <backbone> [num_gpus]
#       Launches the FULL grid (7 datasets x 3 losses x 7 seeds = 147 jobs) for one
#       backbone, packing them across GPUs (default 4), one job per GPU at a time.
#
# NOTE: arrays below mirror experiment_config.json. Keep them in sync if you edit the JSON.

set -u
export TOKENIZERS_PARALLELISM=false

DATASETS=(math boolq openbookqa race_middle race_high arc_easy arc_challenge)
LOSSES=(ce switch proposed)
SEEDS=(40 41 42 43 44 45 46)

print_usage() {
    echo "Usage:"
    echo "  ./run.sh single <backbone> <dataset> <loss> <seed> [gpu]"
    echo "  ./run.sh grid <backbone> [num_gpus]"
}

run_single() {
    local backbone="$1" dataset="$2" loss="$3" seed="$4" gpu="${5:-0}"
    echo ">>> [GPU $gpu] $backbone / $dataset / $loss / seed$seed"
    CUDA_VISIBLE_DEVICES="$gpu" python train.py \
        --backbone "$backbone" --dataset "$dataset" --loss "$loss" --seed "$seed"
}

run_grid() {
    local backbone="$1" num_gpus="${2:-4}" idx=0
    for dataset in "${DATASETS[@]}"; do
        for loss in "${LOSSES[@]}"; do
            for seed in "${SEEDS[@]}"; do
                local gpu=$(( idx % num_gpus ))
                CUDA_VISIBLE_DEVICES="$gpu" python train.py \
                    --backbone "$backbone" --dataset "$dataset" --loss "$loss" --seed "$seed" \
                    > "log_${backbone}_${dataset}_${loss}_seed${seed}.txt" 2>&1 &
                idx=$(( idx + 1 ))
                # Throttle: keep at most num_gpus jobs running at once.
                if (( idx % num_gpus == 0 )); then
                    wait -n
                fi
            done
        done
    done
    wait
    echo "Grid complete for backbone=$backbone"
}

if [ $# -lt 1 ]; then print_usage; exit 1; fi
mode="$1"; shift
case "$mode" in
    single) run_single "$@" ;;
    grid)   run_grid "$@" ;;
    *)      print_usage; exit 1 ;;
esac
