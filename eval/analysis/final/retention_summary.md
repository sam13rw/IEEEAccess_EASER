## qwen

Equivalence (+-1 pp, 90% paired bootstrap): vs CE 8/9, vs Switch 8/9
  arc_challenge -> arc_easy vs ce: +0.31 pp [+0.10, +0.53] EQ
  arc_challenge -> arc_easy vs switch: +0.19 pp [-0.07, +0.42] EQ
  arc_easy -> arc_challenge vs ce: +0.53 pp [+0.17, +0.89] EQ
  arc_easy -> arc_challenge vs switch: +0.38 pp [-0.07, +0.84] EQ
  boolq -> race_high vs ce: +0.04 pp [-0.19, +0.26] EQ
  boolq -> race_high vs switch: -0.01 pp [-0.21, +0.21] EQ
  boolq -> race_middle vs ce: +0.07 pp [-0.18, +0.33] EQ
  boolq -> race_middle vs switch: -0.21 pp [-0.49, +0.06] EQ
  math -> gsm8k vs ce: -1.33 pp [-2.24, -0.36] 
  math -> gsm8k vs switch: -1.08 pp [-1.94, -0.17] 
  openbookqa -> arc_challenge vs ce: +0.22 pp [-0.24, +0.68] EQ
  openbookqa -> arc_challenge vs switch: -0.07 pp [-0.51, +0.39] EQ
  openbookqa -> arc_easy vs ce: +0.05 pp [-0.22, +0.33] EQ
  openbookqa -> arc_easy vs switch: -0.34 pp [-0.61, -0.08] EQ
  race_high -> race_middle vs ce: -0.11 pp [-0.46, +0.21] EQ
  race_high -> race_middle vs switch: -0.10 pp [-0.45, +0.24] EQ
  race_middle -> race_high vs ce: +0.05 pp [-0.13, +0.23] EQ
  race_middle -> race_high vs switch: +0.16 pp [-0.02, +0.35] EQ

Forgetting (accuracy; change vs base in parentheses):
  mmlu       base 0.593 | ce 0.605 (+0.012) ece 0.122 | switch 0.605 (+0.012) ece 0.122 | dipen_anchor 0.606 (+0.013) ece 0.123
  hellaswag  base 0.728 | ce 0.728 (+0.000) ece 0.074 | switch 0.729 (+0.001) ece 0.073 | dipen_anchor 0.727 (-0.001) ece 0.074
  winogrande base 0.562 | ce 0.588 (+0.026) ece 0.234 | switch 0.588 (+0.026) ece 0.233 | dipen_anchor 0.589 (+0.027) ece 0.236
  dipen_anchor-ce mean3: acc +0.0001 (wins 16/35, p=0.704) ece +0.0013 (wins 15/35, p=0.404)
  dipen_anchor-switch mean3: acc +0.0000 (wins 16/35, p=0.929) ece +0.0021 (wins 13/35, p=0.067)

Routing:
  ce            overlap task 0.8779 top1 0.8662 mmlu 0.8856 | drift 0.424 | seed disp 0.0397
  switch        overlap task 0.8734 top1 0.8619 mmlu 0.8824 | drift 0.568 | seed disp 0.0377
  dipen_anchor  overlap task 0.8941 top1 0.8834 mmlu 0.8976 | drift 0.237 | seed disp 0.0223
  dipen_anchor-ce_overlap_task: +0.0162 (wins 29/35, p=2.5e-07)
  dipen_anchor-ce_overlap_mmlu: +0.0121 (wins 29/35, p=3.3e-07)
  dipen_anchor-switch_overlap_task: +0.0207 (wins 30/35, p=1.2e-07)
  dipen_anchor-switch_overlap_mmlu: +0.0153 (wins 27/35, p=3.8e-07)
  corr: within fine-tune dataset: MMLU-prompt routing overlap vs mean retention accuracy rho=-0.038 p=0.697 n=105

## deepseekmoe

Equivalence (+-1 pp, 90% paired bootstrap): vs CE 8/9, vs Switch 7/9
  arc_challenge -> arc_easy vs ce: -0.06 pp [-0.35, +0.23] EQ
  arc_challenge -> arc_easy vs switch: -0.57 pp [-0.94, -0.17] EQ
  arc_easy -> arc_challenge vs ce: -0.49 pp [-1.09, +0.10] 
  arc_easy -> arc_challenge vs switch: -1.16 pp [-1.91, -0.44] 
  boolq -> race_high vs ce: +0.45 pp [+0.10, +0.77] EQ
  boolq -> race_high vs switch: +0.55 pp [+0.22, +0.90] EQ
  boolq -> race_middle vs ce: +0.39 pp [-0.10, +0.92] EQ
  boolq -> race_middle vs switch: +0.29 pp [-0.21, +0.79] EQ
  math -> gsm8k vs ce: +0.00 pp [-0.47, +0.45] EQ
  math -> gsm8k vs switch: -0.32 pp [-0.83, +0.18] EQ
  openbookqa -> arc_challenge vs ce: -0.32 pp [-0.99, +0.34] EQ
  openbookqa -> arc_challenge vs switch: -0.34 pp [-1.18, +0.53] 
  openbookqa -> arc_easy vs ce: -0.17 pp [-0.59, +0.24] EQ
  openbookqa -> arc_easy vs switch: -0.08 pp [-0.56, +0.44] EQ
  race_high -> race_middle vs ce: -0.19 pp [-0.65, +0.24] EQ
  race_high -> race_middle vs switch: -0.06 pp [-0.52, +0.42] EQ
  race_middle -> race_high vs ce: -0.07 pp [-0.38, +0.26] EQ
  race_middle -> race_high vs switch: -0.17 pp [-0.48, +0.16] EQ

Forgetting (accuracy; change vs base in parentheses):
  mmlu       base 0.345 | ce 0.436 (+0.091) ece 0.148 | switch 0.438 (+0.093) ece 0.148 | dipen_anchor 0.438 (+0.093) ece 0.142
  hellaswag  base 0.276 | ce 0.423 (+0.147) ece 0.089 | switch 0.428 (+0.152) ece 0.087 | dipen_anchor 0.411 (+0.135) ece 0.090
  winogrande base 0.504 | ce 0.519 (+0.015) ece 0.197 | switch 0.518 (+0.014) ece 0.197 | dipen_anchor 0.514 (+0.010) ece 0.199
  dipen_anchor-ce mean3: acc -0.0053 (wins 7/35, p=0.000) ece -0.0009 (wins 20/35, p=0.334)
  dipen_anchor-switch mean3: acc -0.0071 (wins 9/35, p=0.000) ece -0.0007 (wins 20/35, p=0.740)

Routing:
  ce            overlap task 0.8909 top1 0.8598 mmlu 0.8974 | drift 0.488 | seed disp 0.0468
  switch        overlap task 0.8782 top1 0.8458 mmlu 0.8880 | drift 1.032 | seed disp 0.0503
  dipen_anchor  overlap task 0.9040 top1 0.8759 mmlu 0.9088 | drift 0.197 | seed disp 0.0248
  dipen_anchor-ce_overlap_task: +0.0131 (wins 34/35, p=1.2e-10)
  dipen_anchor-ce_overlap_mmlu: +0.0114 (wins 34/35, p=1.2e-10)
  dipen_anchor-switch_overlap_task: +0.0258 (wins 33/35, p=1.1e-09)
  dipen_anchor-switch_overlap_mmlu: +0.0208 (wins 33/35, p=5.1e-09)
  corr: within fine-tune dataset: MMLU-prompt routing overlap vs mean retention accuracy rho=-0.373 p=0.000 n=105

