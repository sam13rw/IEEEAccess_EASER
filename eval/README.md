# eval/

| File | Purpose |
|---|---|
| `eval_cell.py` | One model, several `<dataset>:<val|test>` targets. Writes `results/<stage>/<backbone>/<split>/<eval>/<loss>__ft-<ft>__<config>__seed<seed>.json` (base: `results/base/...`) with metrics, bootstrap CIs, per-example outputs, router stats (test targets) and provenance. |
| `select_config.py` | Validation-only selection (max transfer-val accuracy, 0.5 pp tie, min ECE). Refuses to run on stage `select` if test results exist. |
| `analyze.py` | Tables (mean ± SD over seeds), example-level paired bootstrap, pair-level Wilcoxon, Holm. |
| `scoring.py` | MCQ option log-prob scoring; GSM8K greedy generation with length-normalised confidence. |
| `metrics.py` | Accuracy, ECE (15 equal-width bins, top-label), Brier, bootstrap CIs. |
| `router_hooks.py` | Soft usage CV, hard-load CV, entropy, unused-expert fraction per layer. |
| `eval_datasets/` | `load(split)` for gsm8k, race_middle, race_high, arc_easy, arc_challenge. |

MCQ Brier is multiclass (0 to 2); GSM8K Brier is binary. Never average Brier across them.
`--debug_limit` writes to `results_debug/` only.
