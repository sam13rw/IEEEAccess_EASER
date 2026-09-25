# fine_tune/

QLoRA fine-tuning of one MoE backbone on one dataset, one loss condition, one seed.
Each run produces a LoRA adapter under `runs/<backbone>/<dataset>/<loss>/seed<seed>/`.

## Files

| File | Purpose |
|------|---------|
| `train.py` | Entry point. Trains a single grid cell and saves the adapter + tokenizer + local logs. |
| `model_utils.py` | Loads the 4-bit base model (NF4 QLoRA) on the single visible GPU and wraps it with LoRA. |
| `loss.py` | `ce` (built-in cross-entropy) and `proposed` (CE + ramped, clipped Dirichlet expert-diversity penalty on router probabilities). |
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

## Commands

```bash
conda activate moe_diri

# one cell (pin a GPU with CUDA_VISIBLE_DEVICES)
CUDA_VISIBLE_DEVICES=0 python train.py --backbone qwen --dataset arc_easy --loss proposed --seed 40

# or via the launcher
./run.sh single qwen arc_easy proposed 40 0

# DeepSeekMoE-16B (prefer a 24GB RTX 4090; NF4 QLoRA)
./run.sh single deepseekmoe arc_easy proposed 40 0

# full grid for a backbone, packed across 4 GPUs (98 cells)
./run.sh grid qwen 4
./run.sh grid deepseekmoe 1
```

## Output of one run

```
runs/qwen/arc_easy/proposed/seed40/
├── adapter_model.safetensors   # LoRA weights
├── adapter_config.json
├── tokenizer.*                 # saved for eval
├── metrics.csv / metrics.jsonl # training curves
└── run_meta.json               # config + final summary
```
