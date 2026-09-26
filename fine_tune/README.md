# fine_tune/

QLoRA fine-tuning of one MoE backbone on one dataset, one loss condition, one seed.
Each run produces a LoRA adapter under `runs/<backbone>/<dataset>/<loss>/seed<seed>/`.

## Files

| File | Purpose |
|------|---------|
| `train.py` | Entry point. Trains a single grid cell and saves the adapter + tokenizer + local logs. |
| `model_utils.py` | Loads the 4-bit base model (NF4 QLoRA) on one GPU or balances it across two visible GPUs, then wraps it with LoRA. |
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

All training defaults (LoRA rank, learning rate, batch size, sequence lengths, and
penalty schedule) live in `../experiment_config.json`. Command-line flags override
the relevant setting for one run and are recorded in that run's metadata.

## Running Fine-Tuning

Run commands from this directory after activating the project environment:

```bash
conda activate diri
cd fine_tune
```

One invocation of `train.py` trains exactly one experiment cell:

```text
backbone x dataset x loss condition x seed
```

Valid backbones, datasets, losses, and seeds are defined in
`../experiment_config.json`. A cell saves its adapter and logs below
`runs/<backbone>/<dataset>/<loss>/seed<seed>/`.

### One GPU

Use this when the selected model and settings fit on one GPU. `CUDA_VISIBLE_DEVICES`
selects the physical GPU; inside the process it is exposed as `cuda:0`.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --backbone qwen --dataset arc_easy --loss proposed --seed 40

# Equivalent convenience launcher for a single-GPU cell.
./run.sh single qwen arc_easy proposed 40 0
```

### Two GPUs for One Memory-Constrained Run

`--model_parallel True` balances whole model layers across two visible GPUs in one
Python process. It reduces per-GPU VRAM use; it is not DDP and does not duplicate the
model on both cards. Use it for a DeepSeekMoE cell that does not fit on one RTX 4090.

```bash
CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train.py \
  --backbone deepseekmoe --dataset math --loss proposed --seed 40 \
  --model_parallel True
```

The run prints the balanced device map at startup. Do not use `run.sh grid` for this
mode because that launcher starts independent, single-GPU processes.

For current DeepSeek `proposed` runs, the hook-based router penalty disables
activation checkpointing at model load so its gradients remain valid. This raises the
memory requirement even when `training.gradient_checkpointing` is `true`, making the
two-GPU model-parallel command the recommended DeepSeek path when one GPU OOMs.

Start with a small isolated smoke test before a long run:

```bash
CUDA_VISIBLE_DEVICES=0,1 python train.py \
  --backbone deepseekmoe --dataset math --loss proposed --seed 40 \
  --model_parallel True --max_train_samples 8 \
  --output_dir runs/deepseekmoe/math/proposed/seed40_mp_smoke
```

### Capping a Dataset

`race_middle` and `race_high` use their full training splits by default. They are not
limited to 3,000 examples in `experiment_config.json`; that file only assigns them a
sequence length of 1024. Use `--max_train_samples` to take a reproducible,
seed-shuffled subset. The cap changes the number of optimization and scheduler steps,
so it is not the same as stopping an uncapped run early.

```bash
CUDA_VISIBLE_DEVICES=0,1 python train.py \
  --backbone deepseekmoe --dataset race_middle --loss proposed --seed 40 \
  --model_parallel True --max_train_samples 3000
```

The automatic output name adds `_max_train_samples3000`, preventing an accidental
overwrite of the uncapped cell. Use `--output_dir` when you need a specific path.

### Full Grid

`run.sh grid` runs the 7 datasets x 2 losses x 7 seeds grid (98 cells) and keeps at
most the requested number of independent jobs active. Every job must fit on one GPU.

```bash
./run.sh grid qwen 2
```

For a DeepSeek grid, use this launcher only after validating that each individual
cell fits on one GPU. It cannot pass `--model_parallel` or `--max_train_samples` to
the jobs; launch those cells with `train.py` directly.

### Useful Per-Run Overrides

```bash
# Keep the same effective batch size while changing the physical batch.
--batch_size 1 --gradient_accumulation_steps 4

# Override the learning-rate recipe for this run only.
--learning_rate 1e-4 --router_lr_multiplier 0.1

# Use a separate adapter/log directory.
--output_dir runs/deepseekmoe/math/proposed/seed40_trial
```

Avoid starting two processes with the same automatic output directory. They would
write the same adapter and log files. Check GPU availability with `nvidia-smi` before
launching a memory-heavy run.

## Output of one run

```
runs/qwen/arc_easy/proposed/seed40/
├── adapter_model.safetensors   # LoRA weights
├── adapter_config.json
├── tokenizer.*                 # saved for eval
├── metrics.csv / metrics.jsonl # training curves
└── run_meta.json               # config + final summary
```
