# MoE Fine-tuning + Generalization Evaluation

Parameter-efficient (QLoRA) fine-tuning of Mixture-of-Experts LLMs with shared
**Switch-style** and proposed **Dirichlet** objectives, plus an evaluation pipeline that measures
accuracy, calibration, and router behavior — with a focus on **generalization** (how a
model fine-tuned on one dataset performs on a related, held-out dataset).

## Repository layout

```
.
├── README.md                  # this file
├── environment.yml            # conda environment (create this first)
├── experiment_config.json     # SINGLE SOURCE OF TRUTH: models, seeds, datasets, pairings, hyperparams
├── fine_tune/                 # training: produces LoRA adapters (one per grid cell)
└── eval/                      # evaluation: scores adapters, computes stats + heatmaps
```

## The experiment in one paragraph

Three MoE backbones (`Qwen/Qwen1.5-MoE-A2.7B-Chat`,
`huihui-ai/Huihui-MoE-12B-A4B-abliterated`, and
`deepseek-ai/deepseek-moe-16b-base`) are fine-tuned on **7 datasets**
(MATH, BoolQ, OpenBookQA, RACE-middle, RACE-high, ARC-Easy, ARC-Challenge) under
**3 loss conditions** (`ce` = cross-entropy only, `switch` = CE + shared top-k
load-balancing loss, `proposed` = CE + Dirichlet penalty),
each repeated over **7 seeds**. Models are then evaluated on the **9 (fine-tune → eval)
pairs** below plus the **base (un-fine-tuned) backbone** on all 5 eval datasets, with
deterministic decoding. We report % correct, ECE, and Brier (each with bootstrap CIs),
plus soft and hard per-layer router behavior captured during eval.

| Fine-tune dataset | Eval dataset(s)               | Framing                         |
|-------------------|-------------------------------|---------------------------------|
| MATH              | GSM8K                         | transfer (no same-family pair)  |
| RACE-middle       | RACE-high                     | same family, harder level       |
| RACE-high         | RACE-middle                   | same family, easier level       |
| ARC-Easy          | ARC-Challenge                 | same family, harder level       |
| ARC-Challenge     | ARC-Easy                      | same family, easier level       |
| BoolQ             | RACE-middle, RACE-high        | out-of-family robustness        |
| OpenBookQA        | ARC-Easy, ARC-Challenge       | out-of-family robustness        |

## Setup (do this first)

Conda is **not** installed on the A4000 box. Install Miniconda once, then create the env:

```bash
# install Miniconda (skip if you already have conda)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p "$HOME/miniconda3"
source "$HOME/miniconda3/etc/profile.d/conda.sh"

# create + activate the project environment
conda env create -f environment.yml
conda activate moe_diri
```

## End-to-end workflow

```bash
conda activate moe_diri

# 1) Fine-tune the full grid for a backbone (147 cells: 7 datasets x 3 losses x 7 seeds)
cd fine_tune
./run.sh grid qwen 4          # 4 = number of GPUs to pack jobs onto
cd ..

# 2) Evaluate base backbone + all fine-tuned cells
cd eval
./run_eval.sh base qwen 4     # retention baseline (5 cells)
./run_eval.sh grid qwen 4     # 189 cells: 9 pairs x 3 losses x 7 seeds

# 3) Aggregate -> tables, significance tests, router heatmaps
python analyze.py
cd ..
```

Repeat steps 1–2 with `huihui` and `deepseekmoe` for the other backbones. Each backbone
is analyzed on its own separate grids/heatmaps (no shared 2x2 visualization).

```bash
./run.sh grid deepseekmoe 1          # prefer a 24GB 4090 for the 16B backbone
./run_eval.sh base deepseekmoe 1
./run_eval.sh grid deepseekmoe 1
```

See `fine_tune/README.md` and `eval/README.md` for per-file details.

## Hardware note (4x A4000 vs 1x RTX 4090)

Each training/eval job is **single-GPU** and loads the backbone with **NF4 4-bit QLoRA**
(`bitsandbytes`, double quant, bf16 compute). Qwen MoE fits in 16 GB, so the 4x A4000
box runs **4 jobs in parallel** — best total throughput for this many-small-jobs grid.
The 4090 (24 GB) is required (or strongly preferred) for:

- **`deepseekmoe`** (`deepseek-ai/deepseek-moe-16b-base`, ~16B total / ~2.8B active)
- OOM cells on the 12B `huihui` backbone (e.g. RACE at 1024 tokens)

**Recommendation: run `qwen` (and non-OOM `huihui`) on the 4x A4000 box; run
`deepseekmoe` and any OOM cells on the 4090.**
