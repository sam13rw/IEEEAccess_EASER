# eval/

Custom evaluation loop (replaces OpenCompass) for full control over scoring, calibration,
and router introspection. Evaluates one model on one eval dataset per "cell", then
aggregates across seeds and pairs.

## Files


| File              | Purpose                                                                                                 |
| ----------------- | ------------------------------------------------------------------------------------------------------- |
| `eval_cell.py`    | Entry point. Evaluates one (backbone, eval_dataset, condition[, ft, seed]) cell → one results JSON.     |
| `model_utils.py`  | Loads the 4-bit base model and optionally attaches a trained LoRA adapter (PEFT).                       |
| `scoring.py`      | MCQ log-prob option scoring (deterministic) and GSM8K greedy generation with sequence confidence.       |
| `metrics.py`      | Accuracy, ECE, Brier, and bootstrap CIs (resampling eval examples).                                     |
| `router_hooks.py` | Stateless gate hooks; soft entropy/CV plus hard top-k load, unused-expert, and max/mean metrics.      |
| `stats.py`        | Across-seed aggregation, paired Wilcoxon signed-rank (fallback Mann-Whitney U), sign test, effect size. |
| `plots.py`        | Per-backbone router heatmaps (separate grids for entropy and CV).                                       |
| `analyze.py`      | Aggregates all result JSONs → CSV tables, significance tests, and heatmaps.                             |
| `run_eval.sh`     | Launch a single cell, all base-model cells, or the full fine-tuned grid across GPUs.                    |
| `eval_datasets/`  | One loader per eval dataset (returns prompts + gold).                                                   |


### `eval_datasets/`


| File               | HF dataset                      | Kind                                                                                            |
| ------------------ | ------------------------------- | ----------------------------------------------------------------------------------------------- |
| `common.py`        | —                               | Shared prompt builder / number extractor. **Keep in sync with `fine_tune/datasets/common.py`.** |
| `gsm8k.py`         | `gsm8k` (main, test)            | generative                                                                                      |
| `race_middle.py`   | `ehovy/race` (middle, test)     | mcq                                                                                             |
| `race_high.py`     | `ehovy/race` (high, test)       | mcq                                                                                             |
| `arc_easy.py`      | `ai2_arc` (ARC-Easy, test)      | mcq                                                                                             |
| `arc_challenge.py` | `ai2_arc` (ARC-Challenge, test) | mcq                                                                                             |


## How scoring works

- **MCQ** (RACE/ARC): score the log-prob of each answer-letter continuation after
`Answer:`, softmax over options → class probabilities. Accuracy = argmax correct;
confidence = max class prob; Brier = multi-class.
- **GSM8K** (generative): greedy decode, exact-match the final number; confidence =
length-normalized sequence probability of the generated answer; Brier = binary.
- **Router stats**: a separate deterministic forward pass over eval-domain prompts; hooks
on each `mlp.gate` accumulate routing probabilities → per-layer entropy (normalized to
`log(num_experts)`) and expert-usage CV. Existing soft metric keys retain their
semantics. Hard metrics count native top-k assignments (`K=4` for Qwen, `K=6`
for DeepSeek), normalize frequencies by `T*K`, and exclude padding. DeepSeek's
two shared experts are not present in routed gate logits and are therefore not counted.

All metrics get bootstrap CIs. Decoding is deterministic (`decoding_seed` in the config).

## Commands

```bash
conda activate moe_diri

# one fine-tuned cell
CUDA_VISIBLE_DEVICES=0 python eval_cell.py --backbone qwen --eval_dataset arc_challenge --condition proposed --fine_tune_dataset arc_easy --seed 40

# shared Switch-style condition
CUDA_VISIBLE_DEVICES=0 python eval_cell.py --backbone qwen --eval_dataset arc_challenge --condition switch --fine_tune_dataset arc_easy --seed 40

# one base-model cell (retention baseline)
CUDA_VISIBLE_DEVICES=0 python eval_cell.py --backbone qwen --eval_dataset arc_challenge --condition base

# all base cells + full fine-tuned grid, packed across 4 GPUs
# 9 train/eval pairs x 3 losses x 7 seeds = 189 cells per backbone
./run_eval.sh base qwen 4
./run_eval.sh grid qwen 4

# DeepSeekMoE-16B (same CLI; prefer a 24GB RTX 4090)
./run_eval.sh base deepseekmoe 1
./run_eval.sh grid deepseekmoe 1

# aggregate everything -> eval/analysis/
python analyze.py
```

## Outputs

```
results/<backbone>/<eval_dataset>/
├── base.json
└── <ce|switch|proposed>__ft-<dataset>__seed<seed>.json

analysis/
├── summary_metrics.csv      # mean/sd across seeds for every cell
├── significance_tests.csv   # proposed vs CE paired test per (backbone, eval, ft)
├── pairwise_statistics.csv  # switch/CE/proposed strict matched-seed comparisons
├── sign_test.json           # proposed vs CE sign test across the 9 pairs (per backbone)
└── heatmaps/                 # soft and hard per-layer router metric plots
```

