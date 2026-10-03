#!/bin/bash
# Thin wrapper. Grids are driven by ../pipeline.py. Single evaluation:
#   ./run_eval.sh base <backbone> <targets> [gpu]
#   ./run_eval.sh <loss> <backbone> <targets> <ft> <config_id> <seed> [stage] [gpu]
# targets: comma list of <eval_dataset>:<val|test>, e.g. arc_challenge:val,arc_challenge:test
set -eu
export TOKENIZERS_PARALLELISM=false
cond="$1"; backbone="$2"; targets="$3"
if [ "$cond" = "base" ]; then
    CUDA_VISIBLE_DEVICES="${4:-0}" python eval_cell.py --backbone "$backbone" --condition base --targets "$targets"
else
    CUDA_VISIBLE_DEVICES="${8:-0}" python eval_cell.py --backbone "$backbone" --condition "$cond" \
        --targets "$targets" --fine_tune_dataset "$4" --config_id "$5" --seed "$6" --stage "${7:-final}"
fi
