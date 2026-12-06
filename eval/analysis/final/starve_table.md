## qwen

validation accuracy (mean of ARC-E/ARC-C val), seed 40:
- dipen_anchor lam0.0001: 75.35
- dipen_anchor lam0.0003: 75.95
- dipen_anchor lam0.001: 74.38
- dipen_anchor lam0.01: 79.06
- dipen_anchor lam0.1: 78.56
- kl_anchor lam0.01: 73.18
- kl_anchor lam0.03: 77.36
- kl_anchor lam0.1: 74.92
- kl_anchor lam10: 79.49
- kl_anchor lam1: 78.19

| method | n | ARC-E | ARC-C | worst | starved % | D |
|---|---|---|---|---|---|---|
| ce | 3 | 79.84±0.51 | 68.57±0.81 | 0.12 | 11.10 | 17.64 |
| kl_anchor | 3 | 83.49±0.79 | 72.21±1.32 | 0.62 | 0.00 | -0.04 |
| dipen_anchor | 3 | 83.33±0.79 | 72.81±0.34 | 0.66 | 0.00 | -0.12 |

## deepseekmoe

validation accuracy (mean of ARC-E/ARC-C val), seed 40:
- dipen_anchor lam0.0001: 67.21
- dipen_anchor lam0.0003: 68.31
- dipen_anchor lam0.001: 67.91
- dipen_anchor lam0.01: 66.01
- dipen_anchor lam0.1: 68.27
- dipen_anchor lam1e-05: 67.20
- dipen_anchor lam3e-05: 69.51
- kl_anchor lam0.001: 66.97
- kl_anchor lam0.003: 67.07
- kl_anchor lam0.01: 68.81
- kl_anchor lam0.03: 65.80
- kl_anchor lam0.1: 68.54
- kl_anchor lam10: 69.28
- kl_anchor lam1: 69.01

| method | n | ARC-E | ARC-C | worst | starved % | D |
|---|---|---|---|---|---|---|
| ce | 3 | 73.41±0.57 | 63.00±1.31 | 0.16 | 3.34 | 9.63 |
| kl_anchor | 3 | 74.54±1.22 | 63.79±0.73 | 0.78 | 0.00 | 0.16 |
| dipen_anchor | 3 | 73.91±1.20 | 63.71±0.47 | 0.73 | 0.00 | -0.19 |
