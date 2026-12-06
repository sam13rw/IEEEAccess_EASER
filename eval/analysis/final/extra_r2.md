## Realistic setting (Qwen, routed-expert LoRA + native aux 0.001, 2 epochs, OBQA -> ARC-E/ARC-C)

| method | n | acc | worst | starved % | D |
|---|---|---|---|---|---|
| ce default | 3 | 82.42±0.40 | 0.570 | 0.00 | 0.880 |
| kl_anchor lam1 | 3 | 82.67±0.60 | 0.852 | 0.00 | -0.052 |
| kl_anchor lam10 | 3 | 81.78±0.51 | 0.842 | 0.00 | -0.126 |
| dipen_anchor lam0.01 | 3 | 82.16±0.09 | 0.864 | 0.00 | -0.048 |

main recipe (final stage), same seeds 40-42:

- ce: acc 82.63, worst 0.619, starved 0.00%, D 0.594
- dipen_anchor: acc 82.61, worst 0.795, starved 0.00%, D 0.069

## Ramp fraction (Di-Pen at the selected lambda, seeds 40-42)

| fine-tune | lam | ramp | n | acc | D |
|---|---|---|---|---|---|
| qwen openbookqa | lam0.01 | 0 | 3 | 82.77±0.17 | 0.065±0.017 |
| qwen openbookqa | lam0.01 | 0.2 | 3 | 82.61±0.24 | 0.069±0.022 |
| qwen openbookqa | lam0.01 | 0.5 | 3 | 82.64±0.45 | 0.081±0.010 |
| qwen openbookqa | CE | - | 3 | 82.63±0.48 | 0.594±0.065 |
| qwen arc_easy | lam0.001 | 0 | 3 | 77.67±0.25 | 0.291±0.052 |
| qwen arc_easy | lam0.001 | 0.2 | 3 | 77.65±0.45 | 0.286±0.034 |
| qwen arc_easy | lam0.001 | 0.5 | 3 | 77.36±0.62 | 0.303±0.064 |
| qwen arc_easy | CE | - | 3 | 77.36±0.81 | 0.382±0.064 |
| deepseekmoe openbookqa | lam0.01 | 0 | 3 | 67.01±0.29 | 0.373±0.024 |
| deepseekmoe openbookqa | lam0.01 | 0.2 | 3 | 66.94±0.66 | 0.375±0.030 |
| deepseekmoe openbookqa | lam0.01 | 0.5 | 3 | 66.80±0.53 | 0.412±0.004 |
| deepseekmoe openbookqa | CE | - | 3 | 67.11±0.53 | 1.254±0.137 |
| deepseekmoe arc_easy | lam0.01 | 0 | 3 | 58.96±1.26 | 0.253±0.055 |
| deepseekmoe arc_easy | lam0.01 | 0.2 | 3 | 58.53±1.07 | 0.248±0.042 |
| deepseekmoe arc_easy | lam0.01 | 0.5 | 3 | 58.90±1.04 | 0.263±0.039 |
| deepseekmoe arc_easy | CE | - | 3 | 58.96±1.23 | 0.659±0.120 |

## Prior sample size (Dirichlet KL at alpha 70 to the full-data prior; max relative usage error)

| backbone | dataset | n train | k=25 | k=50 | k=100 | k=200 | cost of 200-batch prior (s) |
|---|---|---|---|---|---|---|---|
| qwen | openbookqa | 3000 | 0.0250 / 0.106 | 0.0150 / 0.088 | 0.0091 / 0.064 | 0.0070 / 0.059 | 121 |
| qwen | arc_easy | 2251 | 0.0199 / 0.096 | 0.0084 / 0.053 | 0.0042 / 0.038 | 0.0018 / 0.027 | 124 |
| qwen | boolq | 3000 | 0.0465 / 0.207 | 0.0142 / 0.100 | 0.0068 / 0.070 | 0.0037 / 0.060 | 137 |
| qwen | math | 1395 | 0.0077 / 0.066 | 0.0032 / 0.049 | 0.0011 / 0.027 | 0.0000 / 0.002 | 129 |
| deepseekmoe | openbookqa | 3000 | 0.1179 / 0.183 | 0.0638 / 0.174 | 0.0498 / 0.130 | 0.0405 / 0.106 | 70 |
| deepseekmoe | arc_easy | 2251 | 0.0505 / 0.167 | 0.0328 / 0.140 | 0.0163 / 0.101 | 0.0105 / 0.062 | 71 |
| deepseekmoe | boolq | 3000 | 0.2343 / 0.333 | 0.1029 / 0.224 | 0.0275 / 0.134 | 0.0179 / 0.105 | 83 |
| deepseekmoe | math | 1395 | 0.0217 / 0.105 | 0.0122 / 0.071 | 0.0071 / 0.060 | 0.0039 / 0.041 | 95 |