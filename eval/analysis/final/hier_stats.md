# Hierarchical resampling statistics (final runs)

## qwen

Margin +-1.0 pp; median CE seed SD 0.40 pp; median binomial SE of a test set 0.89 pp.

| pair | ref | seeds | acc diff pp [95% CI] | equiv | drift diff [95% CI] | drift red. | changed-assignment red. [95% CI] |
|---|---|---|---|---|---|---|---|
| arc_challenge->arc_easy | ce | 5 | +0.31 [-0.11, +0.70] | yes | -0.204 [-0.220, -0.185] | 71% [68%, 73%] | 17% [15%, 19%] |
| arc_challenge->arc_easy | switch | 5 | +0.19 [-0.21, +0.58] | yes | -0.263 [-0.290, -0.236] | 76% [72%, 78%] | 21% [19%, 23%] |
| arc_challenge->arc_easy | kl_anchor | 5 | +0.34 [-0.02, +0.69] | yes | -0.008 [-0.015, -0.000] | 8% [0%, 15%] | 2% [1%, 4%] |
| arc_challenge->arc_easy | l2_anchor | 5 | +0.40 [+0.03, +0.77] | yes | -0.153 [-0.173, -0.134] | 64% [63%, 67%] | 16% [14%, 17%] |
| arc_challenge->arc_easy | l2sp_router | 5 | +0.24 [-0.23, +0.67] | yes | -0.200 [-0.224, -0.170] | 70% [67%, 73%] | 17% [15%, 19%] |
| arc_challenge->arc_easy | distill | 5 | +0.36 [+0.06, +0.67] | yes | -0.059 [-0.071, -0.048] | 41% [35%, 48%] | 5% [2%, 7%] |
| arc_challenge->arc_easy | frozen_router | 5 | +0.29 [-0.06, +0.65] | yes | -0.204 [-0.227, -0.179] | 71% [68%, 73%] | 17% [16%, 19%] |
| arc_easy->arc_challenge | ce | 5 | +0.53 [-0.20, +1.31] | no | -0.112 [-0.148, -0.079] | 30% [22%, 37%] | 6% [2%, 9%] |
| arc_easy->arc_challenge | switch | 5 | +0.38 [-0.48, +1.25] | no | -0.679 [-0.733, -0.619] | 72% [68%, 77%] | 15% [12%, 20%] |
| arc_easy->arc_challenge | kl_anchor | 5 | +0.34 [-0.43, +1.18] | no | -0.012 [-0.036, +0.010] | 5% [-4%, 13%] | -1% [-4%, 3%] |
| arc_easy->arc_challenge | l2_anchor | 5 | +0.48 [-0.39, +1.31] | no | +0.190 [+0.158, +0.216] | -272% [-298%, -252%] | -23% [-28%, -19%] |
| arc_easy->arc_challenge | l2sp_router | 5 | +0.55 [-0.12, +1.26] | no | -0.120 [-0.148, -0.093] | 32% [25%, 40%] | 6% [3%, 9%] |
| arc_easy->arc_challenge | distill | 5 | +0.14 [-0.87, +1.04] | yes | +0.101 [+0.081, +0.118] | -64% [-74%, -54%] | -19% [-21%, -16%] |
| arc_easy->arc_challenge | frozen_router | 5 | +0.49 [-0.31, +1.30] | no | -0.114 [-0.131, -0.097] | 31% [29%, 33%] | 6% [4%, 8%] |
| boolq->race_high | ce | 5 | +0.04 [-0.34, +0.43] | yes | -0.029 [-0.091, +0.030] | 4% [-4%, 12%] | -0% [-4%, 3%] |
| boolq->race_high | switch | 5 | -0.01 [-0.56, +0.59] | yes | -0.203 [-0.256, -0.146] | 22% [18%, 26%] | 0% [-2%, 3%] |
| boolq->race_high | kl_anchor | 5 | +0.25 [-0.28, +0.84] | yes | +0.312 [+0.289, +0.337] | -77% [-87%, -70%] | -7% [-11%, -4%] |
| boolq->race_high | l2_anchor | 5 | +0.18 [-0.23, +0.60] | yes | -0.005 [-0.061, +0.046] | 1% [-6%, 8%] | 3% [0%, 6%] |
| boolq->race_high | l2sp_router | 5 | +0.17 [-0.26, +0.58] | yes | -0.029 [-0.093, +0.036] | 4% [-5%, 12%] | 1% [-3%, 5%] |
| boolq->race_high | distill | 5 | +0.10 [-0.37, +0.58] | yes | +0.151 [+0.117, +0.176] | -27% [-33%, -19%] | -3% [-7%, -0%] |
| boolq->race_high | frozen_router | 5 | +0.15 [-0.33, +0.63] | yes | -0.074 [-0.100, -0.048] | 9% [6%, 12%] | 2% [0%, 5%] |
| boolq->race_middle | ce | 5 | +0.07 [-0.42, +0.54] | yes | -0.026 [-0.083, +0.028] | 5% [-6%, 15%] | -0% [-4%, 3%] |
| boolq->race_middle | switch | 5 | -0.21 [-0.65, +0.24] | yes | -0.186 [-0.226, -0.140] | 27% [23%, 32%] | 0% [-2%, 3%] |
| boolq->race_middle | kl_anchor | 5 | -0.01 [-0.60, +0.57] | yes | +0.264 [+0.241, +0.295] | -116% [-131%, -104%] | -6% [-11%, -3%] |
| boolq->race_middle | l2_anchor | 5 | -0.03 [-0.56, +0.46] | yes | -0.001 [-0.041, +0.042] | 0% [-8%, 8%] | 3% [0%, 6%] |
| boolq->race_middle | l2sp_router | 5 | -0.10 [-0.67, +0.49] | yes | -0.025 [-0.074, +0.037] | 5% [-7%, 14%] | 1% [-3%, 5%] |
| boolq->race_middle | distill | 5 | -0.04 [-0.58, +0.56] | yes | +0.125 [+0.102, +0.146] | -34% [-40%, -27%] | -3% [-7%, 0%] |
| boolq->race_middle | frozen_router | 5 | +0.03 [-0.46, +0.53] | yes | -0.064 [-0.088, -0.039] | 11% [8%, 16%] | 2% [-1%, 5%] |
| math->gsm8k | ce | 5 | -1.33 [-3.34, +0.61] | no | -0.022 [-0.027, -0.017] | 6% [4%, 7%] | -0% [-1%, 1%] |
| math->gsm8k | switch | 5 | -1.08 [-2.79, +0.73] | no | -0.025 [-0.035, -0.017] | 6% [5%, 9%] | -0% [-1%, 0%] |
| math->gsm8k | kl_anchor | 5 | -0.64 [-2.56, +1.35] | no | -0.002 [-0.006, +0.001] | 1% [-0%, 2%] | -0% [-1%, -0%] |
| math->gsm8k | l2_anchor | 5 | -0.18 [-1.97, +1.55] | no | +0.125 [+0.117, +0.131] | -51% [-59%, -44%] | -5% [-6%, -4%] |
| math->gsm8k | l2sp_router | 5 | -0.62 [-2.35, +1.06] | no | -0.023 [-0.029, -0.016] | 6% [4%, 8%] | -0% [-1%, 0%] |
| math->gsm8k | distill | 5 | +0.33 [-1.24, +1.94] | no | +0.014 [+0.006, +0.022] | -4% [-6%, -2%] | -1% [-2%, -1%] |
| math->gsm8k | frozen_router | 5 | -0.44 [-2.37, +1.49] | no | -0.023 [-0.030, -0.016] | 6% [4%, 7%] | -0% [-1%, 0%] |
| openbookqa->arc_challenge | ce | 5 | +0.22 [-0.63, +1.11] | yes | -0.533 [-0.602, -0.462] | 87% [84%, 90%] | 17% [13%, 20%] |
| openbookqa->arc_challenge | switch | 5 | -0.07 [-0.85, +0.73] | yes | -0.638 [-0.736, -0.540] | 89% [87%, 91%] | 19% [16%, 22%] |
| openbookqa->arc_challenge | kl_anchor | 5 | +0.75 [-0.34, +1.81] | no | +0.133 [+0.107, +0.155] | - | -25% [-26%, -24%] |
| openbookqa->arc_challenge | l2_anchor | 5 | -0.12 [-0.82, +0.58] | yes | -0.405 [-0.459, -0.358] | 83% [81%, 86%] | 15% [13%, 16%] |
| openbookqa->arc_challenge | l2sp_router | 5 | +0.02 [-0.72, +0.75] | yes | -0.546 [-0.582, -0.510] | 87% [86%, 89%] | 19% [17%, 20%] |
| openbookqa->arc_challenge | distill | 5 | +2.53 [+0.80, +4.33] | no | +0.083 [+0.066, +0.095] | - | -277% [-285%, -268%] |
| openbookqa->arc_challenge | frozen_router | 5 | +0.26 [-0.65, +1.21] | no | -0.491 [-0.589, -0.393] | 86% [82%, 89%] | 16% [13%, 19%] |
| openbookqa->arc_easy | ce | 5 | +0.05 [-0.59, +0.77] | yes | -0.500 [-0.569, -0.429] | 88% [85%, 91%] | 17% [13%, 21%] |
| openbookqa->arc_easy | switch | 5 | -0.34 [-0.88, +0.17] | yes | -0.596 [-0.695, -0.496] | 90% [88%, 92%] | 20% [17%, 23%] |
| openbookqa->arc_easy | kl_anchor | 5 | +0.42 [-0.10, +0.96] | yes | +0.134 [+0.108, +0.156] | - | -25% [-26%, -24%] |
| openbookqa->arc_easy | l2_anchor | 5 | -0.17 [-0.66, +0.35] | yes | -0.373 [-0.431, -0.324] | 85% [82%, 88%] | 15% [14%, 17%] |
| openbookqa->arc_easy | l2sp_router | 5 | -0.32 [-0.76, +0.12] | yes | -0.511 [-0.548, -0.475] | 89% [87%, 90%] | 19% [18%, 21%] |
| openbookqa->arc_easy | distill | 5 | +1.68 [+0.80, +2.60] | no | +0.066 [+0.051, +0.078] | - | -283% [-292%, -273%] |
| openbookqa->arc_easy | frozen_router | 5 | +0.04 [-0.53, +0.61] | yes | -0.464 [-0.554, -0.373] | 88% [83%, 91%] | 17% [14%, 20%] |
| race_high->race_middle | ce | 5 | -0.11 [-0.65, +0.40] | yes | -0.013 [-0.024, -0.001] | - | 34% [33%, 35%] |
| race_high->race_middle | switch | 5 | -0.10 [-0.71, +0.50] | yes | -0.011 [-0.018, -0.004] | - | 33% [32%, 34%] |
| race_high->race_middle | kl_anchor | 5 | -0.15 [-0.70, +0.36] | yes | -0.021 [-0.032, -0.010] | - | 32% [31%, 34%] |
| race_high->race_middle | l2_anchor | 5 | -0.17 [-0.67, +0.32] | yes | -0.027 [-0.040, -0.017] | - | 24% [22%, 27%] |
| race_high->race_middle | l2sp_router | 5 | +0.03 [-0.61, +0.64] | yes | -0.014 [-0.025, -0.006] | - | 33% [30%, 36%] |
| race_high->race_middle | distill | 5 | +1.53 [+0.56, +2.49] | no | -0.006 [-0.019, +0.007] | - | -129% [-135%, -123%] |
| race_high->race_middle | frozen_router | 5 | -0.04 [-0.56, +0.49] | yes | -0.004 [-0.014, +0.005] | - | 33% [31%, 35%] |
| race_middle->race_high | ce | 5 | +0.05 [-0.30, +0.39] | yes | -0.248 [-0.269, -0.227] | 79% [77%, 82%] | 16% [14%, 17%] |
| race_middle->race_high | switch | 5 | +0.16 [-0.18, +0.51] | yes | -0.379 [-0.422, -0.344] | 85% [84%, 86%] | 19% [17%, 21%] |
| race_middle->race_high | kl_anchor | 5 | +0.30 [-0.09, +0.70] | yes | +0.068 [+0.056, +0.077] | - | -28% [-29%, -27%] |
| race_middle->race_high | l2_anchor | 5 | +0.12 [-0.18, +0.43] | yes | -0.127 [-0.158, -0.099] | 66% [59%, 73%] | 12% [11%, 14%] |
| race_middle->race_high | l2sp_router | 5 | +0.32 [-0.03, +0.68] | yes | -0.246 [-0.287, -0.204] | 79% [74%, 83%] | 15% [14%, 16%] |
| race_middle->race_high | distill | 5 | +0.51 [+0.05, +1.03] | yes | +0.052 [+0.039, +0.064] | - | -70% [-74%, -67%] |
| race_middle->race_high | frozen_router | 5 | +0.18 [-0.18, +0.55] | yes | -0.243 [-0.283, -0.197] | 79% [74%, 82%] | 17% [15%, 20%] |

Backbone level (clusters = fine-tune datasets):

- vs ce: mean acc diff -0.02 pp, 95% CI [-0.56, +0.33], 90% CI [-0.44, +0.29] (9 pairs, 7 clusters)
- vs switch: mean acc diff -0.12 pp, 95% CI [-0.56, +0.22], 90% CI [-0.47, +0.18] (9 pairs, 7 clusters)
- vs kl_anchor: mean acc diff +0.18 pp, 95% CI [-0.29, +0.54], 90% CI [-0.20, +0.48] (9 pairs, 7 clusters)
- vs l2_anchor: mean acc diff +0.06 pp, 95% CI [-0.27, +0.38], 90% CI [-0.20, +0.33] (9 pairs, 7 clusters)
- vs l2sp_router: mean acc diff +0.03 pp, 95% CI [-0.34, +0.36], 90% CI [-0.26, +0.30] (9 pairs, 7 clusters)
- vs distill: mean acc diff +0.79 pp, 95% CI [+0.10, +1.59], 90% CI [+0.18, +1.45] (9 pairs, 7 clusters)
- vs frozen_router: mean acc diff +0.11 pp, 95% CI [-0.26, +0.41], 90% CI [-0.19, +0.36] (9 pairs, 7 clusters)

Backbone-level routing effects (relative reductions of Di-Pen vs ref; clusters = fine-tune datasets, then seeds):

- vs ce: drift 44% [12%, 80%], Jensen-Shannon 50% [20%, 71%], changed top-K assignments 13% [5%, 20%]; runs with lower drift 89% (9 pairs)
- vs switch: drift 58% [30%, 85%], Jensen-Shannon 63% [41%, 77%], changed top-K assignments 15% [7%, 22%]; runs with lower drift 100% (9 pairs)
- vs kl_anchor: drift -69% [-344%, 7%], Jensen-Shannon -34% [-92%, 16%], changed top-K assignments -6% [-17%, 9%]; runs with lower drift 33% (9 pairs)
- vs l2_anchor: drift 27% [-29%, 73%], Jensen-Shannon 29% [-44%, 62%], changed top-K assignments 8% [-4%, 15%]; runs with lower drift 69% (9 pairs)
- vs l2sp_router: drift 45% [12%, 80%], Jensen-Shannon 50% [20%, 72%], changed top-K assignments 13% [6%, 20%]; runs with lower drift 93% (9 pairs)
- vs distill: drift -33% [-136%, -2%], Jensen-Shannon -41% [-210%, 14%], changed top-K assignments -44% [-132%, -5%]; runs with lower drift 18% (9 pairs)
- vs frozen_router: drift 44% [15%, 79%], Jensen-Shannon 49% [23%, 70%], changed top-K assignments 13% [6%, 20%]; runs with lower drift 96% (9 pairs)

## deepseekmoe

Margin +-1.0 pp; median CE seed SD 0.89 pp; median binomial SE of a test set 0.90 pp.

| pair | ref | seeds | acc diff pp [95% CI] | equiv | drift diff [95% CI] | drift red. | changed-assignment red. [95% CI] |
|---|---|---|---|---|---|---|---|
| arc_challenge->arc_easy | ce | 5 | -0.06 [-0.83, +0.66] | yes | -0.024 [-0.031, -0.017] | 13% [7%, 24%] | 3% [1%, 5%] |
| arc_challenge->arc_easy | switch | 5 | -0.57 [-1.71, +0.35] | no | -0.185 [-0.221, -0.149] | 54% [43%, 68%] | 15% [11%, 20%] |
| arc_challenge->arc_easy | kl_anchor | 5 | +0.07 [-0.51, +0.62] | yes | +0.003 [-0.011, +0.015] | -2% [-8%, 9%] | 0% [-2%, 2%] |
| arc_challenge->arc_easy | l2_anchor | 5 | +0.15 [-0.41, +0.76] | yes | +0.010 [-0.008, +0.029] | -6% [-15%, 6%] | -1% [-3%, 2%] |
| arc_challenge->arc_easy | l2sp_router | 5 | +0.08 [-0.48, +0.63] | yes | -0.020 [-0.029, -0.011] | 11% [5%, 18%] | 2% [0%, 4%] |
| arc_challenge->arc_easy | distill | 5 | +0.23 [-0.25, +0.72] | yes | +0.039 [+0.012, +0.076] | -32% [-48%, -12%] | -7% [-11%, -2%] |
| arc_challenge->arc_easy | frozen_router | 5 | +0.22 [-0.61, +0.96] | yes | -0.014 [-0.027, -0.002] | 8% [1%, 20%] | 2% [0%, 5%] |
| arc_easy->arc_challenge | ce | 5 | -0.49 [-1.43, +0.39] | no | -0.469 [-0.573, -0.383] | 65% [62%, 69%] | 21% [20%, 23%] |
| arc_easy->arc_challenge | switch | 5 | -1.16 [-2.41, +0.10] | no | -1.400 [-1.581, -1.299] | 85% [83%, 86%] | 38% [36%, 41%] |
| arc_easy->arc_challenge | kl_anchor | 5 | -0.05 [-0.87, +0.70] | yes | -0.004 [-0.016, +0.008] | 2% [-4%, 6%] | 1% [-1%, 3%] |
| arc_easy->arc_challenge | l2_anchor | 5 | -0.22 [-1.16, +0.70] | no | -0.276 [-0.331, -0.232] | 53% [50%, 56%] | 14% [12%, 18%] |
| arc_easy->arc_challenge | l2sp_router | 5 | -0.55 [-1.57, +0.51] | no | -0.466 [-0.562, -0.373] | 65% [62%, 68%] | 20% [19%, 22%] |
| arc_easy->arc_challenge | distill | 5 | -0.31 [-1.16, +0.51] | no | -0.181 [-0.211, -0.148] | 42% [39%, 45%] | 6% [4%, 8%] |
| arc_easy->arc_challenge | frozen_router | 5 | -0.78 [-1.83, +0.22] | no | -0.460 [-0.507, -0.413] | 65% [63%, 66%] | 20% [19%, 22%] |
| boolq->race_high | ce | 5 | +0.45 [-0.21, +1.11] | yes | -0.023 [-0.037, -0.009] | 13% [5%, 23%] | 3% [2%, 4%] |
| boolq->race_high | switch | 5 | +0.55 [-0.14, +1.24] | no | -0.138 [-0.160, -0.123] | 48% [41%, 55%] | 2% [-1%, 4%] |
| boolq->race_high | kl_anchor | 5 | +0.15 [-0.61, +0.89] | yes | +0.070 [+0.047, +0.097] | -87% [-127%, -63%] | -2% [-6%, 2%] |
| boolq->race_high | l2_anchor | 5 | +0.36 [-0.39, +1.18] | no | -0.003 [-0.017, +0.010] | 2% [-6%, 12%] | 0% [-2%, 2%] |
| boolq->race_high | l2sp_router | 5 | +0.74 [-0.02, +1.47] | no | -0.027 [-0.039, -0.012] | 15% [7%, 20%] | 2% [-0%, 3%] |
| boolq->race_high | distill | 5 | +0.14 [-0.48, +0.78] | yes | +0.006 [-0.008, +0.025] | -4% [-18%, 6%] | -1% [-3%, 1%] |
| boolq->race_high | frozen_router | 5 | +0.22 [-0.63, +0.99] | yes | -0.024 [-0.034, -0.013] | 14% [8%, 22%] | 3% [1%, 4%] |
| boolq->race_middle | ce | 5 | +0.39 [-0.50, +1.28] | no | -0.028 [-0.041, -0.015] | 31% [15%, 60%] | 3% [2%, 4%] |
| boolq->race_middle | switch | 5 | +0.29 [-1.17, +1.64] | no | -0.165 [-0.191, -0.143] | 73% [64%, 86%] | 2% [-1%, 5%] |
| boolq->race_middle | kl_anchor | 5 | +0.17 [-0.84, +1.16] | no | +0.060 [+0.040, +0.085] | - | -2% [-7%, 2%] |
| boolq->race_middle | l2_anchor | 5 | +0.31 [-1.10, +1.73] | no | -0.007 [-0.017, +0.004] | 10% [-5%, 32%] | 0% [-1%, 2%] |
| boolq->race_middle | l2sp_router | 5 | -0.28 [-1.42, +0.84] | no | -0.033 [-0.047, -0.017] | 35% [20%, 52%] | 2% [-0%, 3%] |
| boolq->race_middle | distill | 5 | -0.24 [-1.34, +0.96] | no | +0.006 [-0.011, +0.028] | -11% [-79%, 22%] | -2% [-4%, 1%] |
| boolq->race_middle | frozen_router | 5 | -0.38 [-1.42, +0.58] | no | -0.024 [-0.032, -0.012] | 28% [15%, 51%] | 3% [1%, 4%] |
| math->gsm8k | ce | 5 | +0.00 [-0.99, +1.02] | yes | -0.059 [-0.068, -0.049] | 15% [13%, 16%] | 2% [1%, 2%] |
| math->gsm8k | switch | 5 | -0.32 [-1.36, +0.79] | no | -0.057 [-0.071, -0.043] | 14% [12%, 16%] | 2% [1%, 2%] |
| math->gsm8k | kl_anchor | 5 | +0.05 [-0.82, +0.89] | yes | -0.006 [-0.013, -0.000] | 2% [0%, 3%] | 0% [0%, 0%] |
| math->gsm8k | l2_anchor | 5 | -0.11 [-1.00, +0.79] | yes | -0.003 [-0.010, +0.003] | 1% [-1%, 3%] | 0% [-0%, 1%] |
| math->gsm8k | l2sp_router | 5 | -0.08 [-1.23, +1.08] | no | -0.056 [-0.063, -0.047] | 14% [13%, 15%] | 2% [1%, 2%] |
| math->gsm8k | distill | 5 | -0.33 [-1.29, +0.61] | no | +0.059 [+0.053, +0.064] | -21% [-23%, -17%] | -6% [-7%, -6%] |
| math->gsm8k | frozen_router | 5 | +0.14 [-0.77, +1.09] | yes | -0.054 [-0.064, -0.044] | 14% [12%, 15%] | 2% [1%, 2%] |
| openbookqa->arc_challenge | ce | 5 | -0.32 [-1.55, +0.90] | no | -0.890 [-0.963, -0.816] | 69% [68%, 70%] | 23% [21%, 26%] |
| openbookqa->arc_challenge | switch | 5 | -0.34 [-2.12, +1.57] | no | -2.719 [-2.890, -2.570] | 87% [86%, 88%] | 41% [40%, 42%] |
| openbookqa->arc_challenge | kl_anchor | 5 | -0.07 [-0.97, +0.87] | yes | -0.005 [-0.019, +0.012] | 1% [-3%, 5%] | -1% [-2%, 1%] |
| openbookqa->arc_challenge | l2_anchor | 5 | -0.41 [-1.71, +0.89] | no | -0.575 [-0.622, -0.527] | 59% [57%, 60%] | 18% [16%, 20%] |
| openbookqa->arc_challenge | l2sp_router | 5 | +0.32 [-1.02, +1.69] | no | -1.037 [-1.218, -0.889] | 72% [69%, 75%] | 27% [23%, 31%] |
| openbookqa->arc_challenge | distill | 5 | +1.59 [-0.31, +3.43] | no | +0.315 [+0.288, +0.346] | -368% [-488%, -299%] | -60% [-63%, -58%] |
| openbookqa->arc_challenge | frozen_router | 5 | -0.07 [-1.45, +1.31] | no | -0.925 [-1.047, -0.818] | 70% [69%, 71%] | 24% [22%, 27%] |
| openbookqa->arc_easy | ce | 5 | -0.17 [-0.82, +0.49] | yes | -0.823 [-0.923, -0.735] | 71% [69%, 72%] | 25% [22%, 27%] |
| openbookqa->arc_easy | switch | 5 | -0.08 [-1.24, +1.09] | no | -2.529 [-2.694, -2.410] | 88% [87%, 89%] | 42% [41%, 43%] |
| openbookqa->arc_easy | kl_anchor | 5 | +0.18 [-0.57, +0.98] | yes | -0.004 [-0.016, +0.010] | 1% [-3%, 5%] | -1% [-2%, 1%] |
| openbookqa->arc_easy | l2_anchor | 5 | +0.13 [-0.63, +0.88] | yes | -0.523 [-0.570, -0.469] | 61% [59%, 62%] | 19% [16%, 20%] |
| openbookqa->arc_easy | l2sp_router | 5 | +0.19 [-0.80, +1.20] | no | -0.968 [-1.175, -0.802] | 74% [71%, 77%] | 29% [24%, 32%] |
| openbookqa->arc_easy | distill | 5 | +1.26 [-0.02, +2.61] | no | +0.272 [+0.247, +0.300] | -403% [-559%, -319%] | -63% [-66%, -61%] |
| openbookqa->arc_easy | frozen_router | 5 | +0.10 [-0.86, +1.04] | yes | -0.850 [-0.966, -0.738] | 71% [70%, 73%] | 25% [23%, 28%] |
| race_high->race_middle | ce | 5 | -0.19 [-1.60, +0.99] | no | -0.051 [-0.072, -0.030] | - | 12% [8%, 18%] |
| race_high->race_middle | switch | 5 | -0.06 [-1.21, +1.04] | no | -0.056 [-0.078, -0.034] | - | 13% [5%, 19%] |
| race_high->race_middle | kl_anchor | 5 | +0.36 [-0.74, +1.64] | no | -0.030 [-0.046, -0.012] | - | 12% [5%, 18%] |
| race_high->race_middle | l2_anchor | 5 | +0.61 [-0.22, +1.55] | no | -0.002 [-0.008, +0.004] | - | 1% [-1%, 3%] |
| race_high->race_middle | l2sp_router | 5 | +0.42 [-0.54, +1.38] | no | -0.042 [-0.059, -0.018] | - | 13% [7%, 18%] |
| race_high->race_middle | distill | 5 | +0.75 [-0.08, +1.64] | no | -0.019 [-0.029, -0.010] | - | 2% [-1%, 6%] |
| race_high->race_middle | frozen_router | 5 | +0.36 [-0.91, +1.60] | no | -0.044 [-0.059, -0.029] | - | 12% [8%, 17%] |
| race_middle->race_high | ce | 5 | -0.07 [-0.64, +0.51] | yes | -0.248 [-0.269, -0.224] | 65% [64%, 67%] | 15% [13%, 16%] |
| race_middle->race_high | switch | 5 | -0.17 [-0.79, +0.48] | yes | -0.261 [-0.298, -0.225] | 67% [65%, 68%] | 17% [13%, 19%] |
| race_middle->race_high | kl_anchor | 5 | -0.15 [-0.81, +0.50] | yes | -0.215 [-0.238, -0.181] | 62% [59%, 65%] | 14% [11%, 17%] |
| race_middle->race_high | l2_anchor | 5 | +0.35 [-0.35, +1.03] | yes | +0.190 [+0.171, +0.207] | - | -18% [-26%, -12%] |
| race_middle->race_high | l2sp_router | 5 | +0.38 [-0.45, +1.22] | no | -0.262 [-0.301, -0.222] | 67% [64%, 69%] | 17% [14%, 20%] |
| race_middle->race_high | distill | 5 | -0.03 [-0.79, +0.73] | yes | -0.152 [-0.182, -0.122] | 54% [48%, 58%] | 7% [3%, 10%] |
| race_middle->race_high | frozen_router | 5 | +0.15 [-0.47, +0.79] | yes | -0.252 [-0.281, -0.209] | 66% [64%, 67%] | 15% [14%, 17%] |

Backbone level (clusters = fine-tune datasets):

- vs ce: mean acc diff -0.05 pp, 95% CI [-0.45, +0.31], 90% CI [-0.39, +0.26] (9 pairs, 7 clusters)
- vs switch: mean acc diff -0.20 pp, 95% CI [-0.77, +0.27], 90% CI [-0.68, +0.20] (9 pairs, 7 clusters)
- vs kl_anchor: mean acc diff +0.08 pp, 95% CI [-0.22, +0.38], 90% CI [-0.17, +0.33] (9 pairs, 7 clusters)
- vs l2_anchor: mean acc diff +0.13 pp, 95% CI [-0.24, +0.51], 90% CI [-0.18, +0.44] (9 pairs, 7 clusters)
- vs l2sp_router: mean acc diff +0.14 pp, 95% CI [-0.26, +0.51], 90% CI [-0.19, +0.45] (9 pairs, 7 clusters)
- vs distill: mean acc diff +0.34 pp, 95% CI [-0.25, +1.00], 90% CI [-0.17, +0.89] (9 pairs, 7 clusters)
- vs frozen_router: mean acc diff -0.00 pp, 95% CI [-0.41, +0.39], 90% CI [-0.34, +0.33] (9 pairs, 7 clusters)

Backbone-level routing effects (relative reductions of Di-Pen vs ref; clusters = fine-tune datasets, then seeds):

- vs ce: drift 60% [28%, 70%], Jensen-Shannon 50% [16%, 68%], changed top-K assignments 13% [5%, 20%]; runs with lower drift 98% (9 pairs)
- vs switch: drift 81% [47%, 87%], Jensen-Shannon 74% [29%, 86%], changed top-K assignments 23% [7%, 35%]; runs with lower drift 100% (9 pairs)
- vs kl_anchor: drift 7% [-25%, 37%], Jensen-Shannon 9% [-3%, 27%], changed top-K assignments 3% [-1%, 8%]; runs with lower drift 58% (9 pairs)
- vs l2_anchor: drift 40% [-61%, 56%], Jensen-Shannon 32% [-7%, 54%], changed top-K assignments 6% [-4%, 13%]; runs with lower drift 60% (9 pairs)
- vs l2sp_router: drift 62% [27%, 72%], Jensen-Shannon 53% [16%, 70%], changed top-K assignments 14% [4%, 22%]; runs with lower drift 98% (9 pairs)
- vs distill: drift -24% [-158%, 39%], Jensen-Shannon -11% [-62%, 27%], changed top-K assignments -11% [-30%, 3%]; runs with lower drift 47% (9 pairs)
- vs frozen_router: drift 60% [26%, 70%], Jensen-Shannon 50% [16%, 68%], changed top-K assignments 13% [5%, 20%]; runs with lower drift 98% (9 pairs)
