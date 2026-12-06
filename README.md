# Di-Pen: Regularizing Mixture of Experts under a Bayesian Lens

Code and results for **Di-Pen**, a Dirichlet prior on the expert usage of
each MoE layer, used as a regularizer when fine-tuning MoE-based LLMs. With the prior mean
set by empirical Bayes to the pretrained router's usage, Di-Pen keeps the fine-tuned routing
close to the routing learned in pretraining:

| Backbone | Method | top-K overlap with pretrained router | drift D | seed dispersion V |
|---|---|---|---|---|
| Qwen1.5-MoE-A2.7B | CE | 0.878 | 0.424 | 0.0397 |
| | Switch | 0.873 | 0.568 | 0.0377 |
| | **Di-Pen** | **0.894** | **0.237** | **0.0223** |
| DeepSeekMoE-16B | CE | 0.891 | 0.488 | 0.0468 |
| | Switch | 0.878 | 1.032 | 0.0503 |
| | **Di-Pen** | **0.904** | **0.197** | **0.0248** |

Di-Pen's accuracy is within ±1 percentage point of cross-entropy fine-tuning on 16 of
18 backbone × pair combinations (Table 3 of the paper).

The repository ships every result file behind the paper (per-example predictions,
router statistics, routing overlap), so **all tables and figures can be regenerated on a
CPU in about 3 minutes** without retraining. The trained adapters (65 GB) are not
included.

## Layout

```
experiment_config.json   single source of truth: backbones, recipe, grids, seeds, splits
splits.py, splits/       frozen train / val / test definitions (split seed 2026)
pipeline.py              GPU job driver (train + evaluate), resumable
check_recipe.py          fails if two loss conditions of a (backbone, dataset) used different recipes
fast_moe.py              vectorized frozen NF4 routed experts (training speed-up)
fine_tune/               train.py, loss.py (ce, switch, dipen_*), data_loaders/, tests/
fine_tune/runs/priors/   cached empirical-Bayes priors m_l (base-model usage per layer)
fine_tune/runs/{select,final}/.../run_meta.json   recipe, duration, peak memory of every run
eval/                    scoring, analysis, and table/figure scripts (see below)
eval/results/            raw result JSONs (select, final, base, retention, smoke)
eval/analysis/           analysis outputs (tables, statistics, plots)
paper/                   generated figures (fig_*.pdf) and LaTeX table rows (revision/*.tex) of the paper
```

## Environment

```bash
conda env create -f environment.yml   # env name: diri (Python 3.10, torch 2.5.1 cu121, transformers 4.55.4)
conda activate diri
```

Analysis only needs numpy, scipy, pandas, matplotlib, and torch (to read the cached priors).

## Reproducing the paper's tables and figures (CPU, from the shipped results)

Run from `eval/`, in this order:

```bash
cd eval
python analyze.py --stage final --selected select --proposed dipen_anchor   # 1
python retention_analysis.py                                               # 2
python routing_strength.py                                                 # 3
python paper_numbers.py                                                    # 4
python paper_tables.py                                                     # 5
python reliability_plot.py                                                 # 6
```

| Step | Writes | Paper content |
|---|---|---|
| 1 `analyze.py` | `analysis/final/{summary.md, cells.csv, comparisons.csv, pair_level.json, router_summary.json}` | mean ± SD per cell, item-level paired bootstrap, pair-level Wilcoxon with Holm (Section III-D); `calib_mc.py` repeats the calibration tests over the eight multiple-choice pairs |
| 2 `retention_analysis.py` | `analysis/final/retention_summary.{md,json}` | accuracy equivalence within ±1 pp (TOST, 90% paired bootstrap), token overlap and top-1 agreement, drift, seed dispersion (Table 2), daggers of Table 3 |
| 3 `routing_strength.py` | `analysis/final/routing_strength.{md,json}`, `paper/fig_routing_*.pdf` | per-pair and per-layer tests, Switch vs CE drift, Figs. 3-5 |
| 4 `paper_numbers.py` | `analysis/final/paper_numbers.json` | test tables, expert utilization (Table 7), compute cost (Section III-H), λ sensitivity (Section IV-B), overlap sensitivity (Section III-A) |
| 5 `paper_tables.py` | `paper/revision/tab_*.tex` | Tables 1 (selected weights), 2, 3, 4 (ECE and Brier on the eight multiple-choice pairs), 7, 8 |
| 6 `reliability_plot.py` | `paper/fig_reliability.pdf` | Fig. 7 (Appendix C) |

The regenerated tables in `paper/revision/` and figures in `paper/` can be compared with the
committed versions (`git diff paper/`); they match the published paper. The manuscript itself
is not part of this repository.

The train/evaluation overlap audit (Appendix E) reads the datasets from the Hugging Face hub:

```bash
cd eval && python overlap_check.py && python overlap_audit.py   # analysis/overlap/, audit_*.tex
```

### Second revision (additional analyses, CPU, from the shipped results)

```bash
cd eval
python hier_stats.py        # clustered intervals (fine-tuning datasets -> seeds -> items), Sections III-C, III-D
python baseline_table.py    # pretrained-centered baselines, Table 5 (paper/revision/tab_baselines.tex)
python starve_table.py      # five-epoch regime with router LR 1e-3, Table 6
python dose_response.py     # matched-curvature dose-response on both backbones, Fig. 6 (Section IV-D)
python dose_zone.py         # lowest expert usage and the 1/(2 alpha) barrier zone per strength
python alpha_analysis.py    # concentration sweep alpha in {10, 20, 70, 280} (Section IV-B)
python extra_r2.py          # adapted routed experts, ramp, prior sample size (Sections IV-B, IV-C, Appendix B)
python theory_checks.py && python verify_dipen_math.py   # Theorem 1 / Proposition 1 checks, gradients vs autograd
```

The GPU runs of the second revision use the same driver, one `--stage` per regime, for example:

```bash
python pipeline.py baselines --backbone qwen --gpus 0,1           # KL / squared error / L2-SP / distillation / frozen router
python pipeline.py stress --backbone qwen --stage stress_e5r10 --datasets openbookqa --seeds 40,41,42 \
    --runs ce,dipen_anchor:0.1,kl_anchor:10.0 --epochs 5 --router_lr_mult 10.0
python pipeline.py stress --backbone qwen --stage realistic --datasets openbookqa --seeds 40,41,42 \
    --runs ce,dipen_anchor:0.01,kl_anchor:10.0 --epochs 2 --train_routed_experts True --native_aux 0.001
python pipeline.py stress --backbone qwen --stage ramp --datasets openbookqa --seeds 40,41,42 \
    --runs dipen_anchor:0.01::0,dipen_anchor:0.01::0.5                 # loss:lam:alpha:ramp
python pipeline.py alpha_sweep --backbone qwen --gpus 0,1
cd fine_tune && python prior_sensitivity.py --backbone qwen --datasets openbookqa,arc_easy,boolq,math   # prior from k in {25, 50, 100, 200} microbatches
```

## Reproducing the experiments (GPU)

Every run used one RTX 4090 (24 GB). Each step is idempotent: rerunning a command resumes it.

```bash
# 1. Method/prior choice on ARC (Qwen): selection seed 100, then seeds 40-42
python pipeline.py smoke --phase select --gpus 0,1
python eval/select_config.py --stage smoke
python pipeline.py smoke --phase seeds --seeds 40,41,42 --gpus 0,1

# 2. Full grid for one backbone: select -> select_config -> final (seeds 40-44) -> base
python pipeline.py full --backbone qwen --gpus 0,1
python pipeline.py full --backbone deepseekmoe --gpus 0,1

# 3. Token-level routing overlap (and general-domain benchmarks) for every final run
python pipeline.py retention --backbone qwen --gpus 0,1
python pipeline.py retention --backbone deepseekmoe --gpus 0,1

# 4. Sanity check that all conditions shared one recipe
python check_recipe.py --stage final
```

A single cell can be run directly:

```bash
cd fine_tune && CUDA_VISIBLE_DEVICES=0 python train.py --backbone qwen --dataset arc_easy \
    --loss dipen_anchor --lam 0.001 --seed 40 --stage final
cd ../eval && CUDA_VISIBLE_DEVICES=0 python eval_cell.py --backbone qwen --condition dipen_anchor \
    --fine_tune_dataset arc_easy --config_id lam0.001 --seed 40 --stage final \
    --targets arc_easy:val,arc_challenge:val,arc_challenge:test
```

Set `HF_DATASETS_OFFLINE=1` once the datasets are cached.

## Protocol

- **Backbones.** `qwen` = Qwen1.5-MoE-A2.7B-Chat (60 routed experts, top-4, 24 MoE layers, 1 shared
  expert); `deepseekmoe` = DeepSeekMoE-16B-base (64 routed experts, top-6, 27 MoE layers, 2 shared experts).
- **Pairs.** RACE-M→RACE-H, RACE-H→RACE-M, ARC-E→ARC-C, ARC-C→ARC-E, BoolQ→RACE-M/H,
  OpenBookQA→ARC-E/C, MATH→GSM8K.
- **Recipe** (identical for every loss): QLoRA NF4, LoRA r=32 on attention, shared experts, dense MLPs, and
  router (routed experts frozen), LR 1e-4 (router 1e-5), cosine, 10% warmup, one epoch, effective batch 8,
  ≤3000 training examples, native router auxiliary loss 0. Di-Pen: α=70, windowed usage estimator
  over 8 microbatches, λ ramped over 20% of the steps.
- **Selection.** λ ∈ {1e-3, 1e-2, 1e-1} for Switch and Di-Pen, selected with seed 100 on validation
  data only (official validation splits, or a fixed slice of train for MATH/GSM8K): highest
  transfer-validation accuracy, ties within 0.5 pp broken by lower ECE. Final runs use seeds 40-44.
- **Metrics.** Accuracy, ECE (15 bins, top-label), Brier (multiclass for MCQ, binary for GSM8K),
  token top-K overlap and top-1 agreement with the pretrained model (adapters disabled), drift D
  and seed dispersion V (Section III-B of the paper).

## Loss conditions (`fine_tune/loss.py`)

| loss | objective |
|---|---|
| `ce` | cross-entropy only |
| `switch` | CE + λ_sw · mean_l N Σ_j f_j p̄_j (top-K Switch load balancing) |
| `dipen_anchor` (**Di-Pen**) | CE + λ(s) · mean_l KL[Dir(α p̄_l) ‖ Dir(α m_l)], m_l = pretrained usage on the fine-tuning data |
| `dipen_uniform` | same with m_l = uniform (ablation) |
| `dipen_token` | per-token KL to the pretrained model's routing (ablation) |
| `kl_anchor` | CE + λ(s) · mean_l KL(p̄_l ‖ m_l) (forward KL to the same prior) |
| `klrev_anchor` | CE + λ(s) · mean_l KL(m_l ‖ p̄_l) (reverse KL, the large-α limit of Di-Pen) |
| `l2_anchor` | CE + λ(s) · mean_l ‖p̄_l − m_l‖² |
| `l2sp_router` | CE + λ(s) · ‖ΔW_router‖²_F (L2-SP on the router adapter) |
| `distill` | CE + λ(s) · mean_l mean_i KL(p0_i ‖ p_i) (router-output distillation from the pretrained model) |
| `frozen_router` | CE with the router adapter frozen (router = pretrained) |

Unit tests: `cd fine_tune && python -m unittest tests.test_loss tests.test_baselines`.

## Citation

If you use this code, please cite:

```
S. D. Vincent, H. R. A. Natadjaja, and D.-K. Kang, "Regularizing Mixture of Experts under a
Bayesian Lens," IEEE Access, under review.
```
