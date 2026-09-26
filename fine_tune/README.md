# fine_tune/

QLoRA fine-tuning of one MoE backbone on one dataset, one loss condition, one seed.
Each run produces a LoRA adapter under `runs/<backbone>/<dataset>/<loss>/seed<seed>/`.

## Files

| File | Purpose |
|------|---------|
| `train.py` | Entry point. Trains a single grid cell and saves the adapter + tokenizer + local logs. |
| `model_utils.py` | Loads the 4-bit base model (NF4 QLoRA) on the single visible GPU and wraps it with LoRA. |
| `loss.py` | `ce`, shared top-k `switch`, and the existing `proposed` Dirichlet objective. |
| `logger.py` | Local CSV/JSON logger (replaces WandB). Writes `metrics.csv`, `metrics.jsonl`, `run_meta.json`. |
| `run.sh` | Launch a single cell or pack the full grid across GPUs. |
| `data_loaders/` | One loader per fine-tune dataset; all return tokenized `input_ids/attention_mask/labels`. (Named `data_loaders`, not `datasets`, to avoid shadowing the HuggingFace `datasets` library.) |

### `data_loaders/`

| File | HF dataset | Notes |
|------|------------|-------|
| `common.py` | — | Shared MCQ prompt builder, choice normalizer, tokenizer helper. **Keep prompt format in sync with `eval/eval_datasets/common.py`.** |
| `dataset_math.py` | `EleutherAI/hendrycks_math` (algebra) | `Question/Answer/#### <final>` format. |
| `dataset_boolq.py` | `google/boolq` | `Passage/Question/Answer: yes|no`. |
| `dataset_openbookqa.py` | `openbookqa` (main) | 4-way MCQ. |
| `dataset_arc_easy.py` | `ai2_arc` (ARC-Easy) | MCQ. |
| `dataset_arc_challenge.py` | `ai2_arc` (ARC-Challenge) | MCQ. |
| `dataset_race_middle.py` | `ehovy/race` (middle) | Reading-comprehension MCQ, **max_seq_length=1024**. |
| `dataset_race_high.py` | `ehovy/race` (high) | Reading-comprehension MCQ, **max_seq_length=1024**. |

All knobs (LoRA rank, LR, seeds, sequence lengths, penalty schedule) live in
`../experiment_config.json`.

## Loss conditions

- `ce`: language-model cross-entropy only.
- `switch`: `L_CE + lambda_switch * mean_layer(N * sum_i f_i * P_i)`, where
  `f_i = sum_t 1[i in topK(t)] / (T*K)` and
  `P_i = sum_t softmax(router_logits[t])_i / T`. Qwen uses `N=60, K=4`;
  DeepSeek uses `N=64, K=6` routed experts (its two always-active shared experts
  are excluded). The default `lambda_switch` is `0.001`; override it with
  `--switch_coef`.
- `proposed`: the existing CE plus ramped, clipped Dirichlet penalty.

The `switch` condition is a top-k extension of the Switch load-balancing loss,
not the complete Switch Transformer routing system. It adds no expert-capacity
constraint and performs no token dropping. Probabilities use the complete
routed-expert softmax and are not renormalized over top-k experts. The native
backbone auxiliary coefficient is kept at zero so it is never added to the
custom objective.

With physical batch size 1, balancing is calculated across valid tokens in one
sequence. Gradient accumulation does not create an effective-batch Switch loss:
`f_i * P_i` is nonlinear, so each physical microbatch has its own objective.
All three conditions must use identical batch size, optimizer, scheduler, LoRA
targets, learning rate, router LR multiplier, datasets, and seeds.

## Commands

```bash
conda activate moe_diri

# one cell (pin a GPU with CUDA_VISIBLE_DEVICES)
CUDA_VISIBLE_DEVICES=0 python train.py --backbone qwen --dataset arc_easy --loss proposed --seed 40

# shared Switch-style baseline (non-default coefficients get distinct run dirs)
CUDA_VISIBLE_DEVICES=0 python train.py --backbone qwen --dataset arc_easy --loss switch --seed 40
CUDA_VISIBLE_DEVICES=0 python train.py --backbone qwen --dataset arc_easy --loss switch --seed 40 --switch_coef 0.002

# or via the launcher
./run.sh single qwen arc_easy proposed 40 0

# DeepSeekMoE-16B (prefer a 24GB RTX 4090; NF4 QLoRA)
./run.sh single deepseekmoe arc_easy proposed 40 0

# full grid for a backbone, packed across 4 GPUs
# 7 datasets x 3 losses x 7 seeds = 147 cells per backbone
./run.sh grid qwen 4
./run.sh grid deepseekmoe 1
```

## Output of one run

```
runs/qwen/arc_easy/<ce|switch|proposed>/seed40/
├── adapter_model.safetensors   # LoRA weights
├── adapter_config.json
├── tokenizer.*                 # saved for eval
├── metrics.csv / metrics.jsonl # training curves
└── run_meta.json               # config + final summary
```
