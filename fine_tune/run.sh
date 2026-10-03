#!/bin/bash
# Thin wrapper. The experiment grid is driven by ../pipeline.py (train + evaluate,
# GPU queue, resumable). Single cell:
#   ./run.sh <backbone> <dataset> <loss> <seed> [lam] [stage] [gpu]
#   e.g. ./run.sh qwen arc_easy dipen_anchor 40 0.01 final 0
# losses: ce | switch | dipen_uniform | dipen_anchor | dipen_token  (ce takes no lam)
set -eu
export TOKENIZERS_PARALLELISM=false
backbone="$1"; dataset="$2"; loss="$3"; seed="$4"; lam="${5:-}"; stage="${6:-final}"; gpu="${7:-0}"
args=(--backbone "$backbone" --dataset "$dataset" --loss "$loss" --seed "$seed" --stage "$stage")
[ -n "$lam" ] && args+=(--lam "$lam")
CUDA_VISIBLE_DEVICES="$gpu" python train.py "${args[@]}"
