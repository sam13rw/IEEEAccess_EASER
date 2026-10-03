# smoke analysis (selected configs)

## val split

| backbone | ft -> eval | method | config | seeds | acc | ECE | Brier | usage CV | entropy |
|---|---|---|---|---|---|---|---|---|---|
| qwen | arc_challenge -> arc_challenge | ce | default | 3 | 0.7993 ± 0.0100 | 0.0600 ± 0.0164 | 0.2786 ± 0.0025 | - | - |
| qwen | arc_challenge -> arc_challenge | dipen_anchor | lam0.01 | 3 | 0.7993 ± 0.0033 | 0.0523 ± 0.0096 | 0.2732 ± 0.0080 | - | - |
| qwen | arc_challenge -> arc_challenge | dipen_token | lam0.001 | 3 | 0.8038 ± 0.0084 | 0.0577 ± 0.0184 | 0.2751 ± 0.0072 | - | - |
| qwen | arc_challenge -> arc_challenge | dipen_uniform | lam0.001 | 3 | 0.8027 ± 0.0100 | 0.0581 ± 0.0165 | 0.2748 ± 0.0095 | - | - |
| qwen | arc_challenge -> arc_challenge | switch | lam0.01 | 3 | 0.8004 ± 0.0051 | 0.0674 ± 0.0017 | 0.2775 ± 0.0020 | - | - |
| qwen | arc_challenge -> arc_easy | base | - | 1 | 0.8980 | 0.0704 | 0.1755 | - | - |
| qwen | arc_challenge -> arc_easy | ce | default | 3 | 0.9113 ± 0.0050 | 0.0374 ± 0.0135 | 0.1406 ± 0.0024 | - | - |
| qwen | arc_challenge -> arc_easy | dipen_anchor | lam0.01 | 3 | 0.9053 ± 0.0012 | 0.0327 ± 0.0110 | 0.1411 ± 0.0010 | - | - |
| qwen | arc_challenge -> arc_easy | dipen_token | lam0.001 | 3 | 0.9053 ± 0.0031 | 0.0428 ± 0.0131 | 0.1408 ± 0.0026 | - | - |
| qwen | arc_challenge -> arc_easy | dipen_uniform | lam0.001 | 3 | 0.9060 ± 0.0035 | 0.0357 ± 0.0101 | 0.1409 ± 0.0007 | - | - |
| qwen | arc_challenge -> arc_easy | switch | lam0.01 | 3 | 0.9093 ± 0.0031 | 0.0406 ± 0.0176 | 0.1418 ± 0.0004 | - | - |
| qwen | arc_easy -> arc_challenge | base | - | 1 | 0.7525 | 0.1826 | 0.4136 | - | - |
| qwen | arc_easy -> arc_challenge | ce | default | 3 | 0.8261 ± 0.0100 | 0.0591 ± 0.0088 | 0.2666 ± 0.0128 | - | - |
| qwen | arc_easy -> arc_challenge | dipen_anchor | lam0.001 | 3 | 0.8227 ± 0.0088 | 0.0576 ± 0.0111 | 0.2649 ± 0.0139 | - | - |
| qwen | arc_easy -> arc_challenge | dipen_token | lam0.0001 | 3 | 0.8149 ± 0.0255 | 0.0737 ± 0.0027 | 0.2774 ± 0.0186 | - | - |
| qwen | arc_easy -> arc_challenge | dipen_uniform | lam0.001 | 3 | 0.8305 ± 0.0019 | 0.0626 ± 0.0143 | 0.2636 ± 0.0092 | - | - |
| qwen | arc_easy -> arc_challenge | switch | lam0.1 | 3 | 0.8239 ± 0.0223 | 0.0716 ± 0.0031 | 0.2675 ± 0.0179 | - | - |
| qwen | arc_easy -> arc_easy | ce | default | 3 | 0.9207 ± 0.0012 | 0.0334 ± 0.0073 | 0.1264 ± 0.0047 | - | - |
| qwen | arc_easy -> arc_easy | dipen_anchor | lam0.001 | 3 | 0.9193 ± 0.0042 | 0.0330 ± 0.0010 | 0.1252 ± 0.0040 | - | - |
| qwen | arc_easy -> arc_easy | dipen_token | lam0.0001 | 3 | 0.9213 ± 0.0031 | 0.0278 ± 0.0029 | 0.1255 ± 0.0021 | - | - |
| qwen | arc_easy -> arc_easy | dipen_uniform | lam0.001 | 3 | 0.9227 ± 0.0061 | 0.0328 ± 0.0067 | 0.1209 ± 0.0029 | - | - |
| qwen | arc_easy -> arc_easy | switch | lam0.1 | 3 | 0.9240 ± 0.0035 | 0.0347 ± 0.0064 | 0.1216 ± 0.0012 | - | - |

## test split

| backbone | ft -> eval | method | config | seeds | acc | ECE | Brier | usage CV | entropy |
|---|---|---|---|---|---|---|---|---|---|
| qwen | arc_challenge -> arc_easy | base | - | 1 | 0.8851 | 0.0710 | 0.1883 | 0.236 | 0.841 |
| qwen | arc_challenge -> arc_easy | ce | default | 3 | 0.9011 ± 0.0026 | 0.0165 ± 0.0040 | 0.1449 ± 0.0044 | 0.231 | 0.855 |
| qwen | arc_challenge -> arc_easy | dipen_anchor | lam0.01 | 3 | 0.9005 ± 0.0039 | 0.0188 ± 0.0036 | 0.1460 ± 0.0045 | 0.232 | 0.851 |
| qwen | arc_challenge -> arc_easy | dipen_token | lam0.001 | 3 | 0.9012 ± 0.0038 | 0.0180 ± 0.0055 | 0.1451 ± 0.0039 | 0.231 | 0.851 |
| qwen | arc_challenge -> arc_easy | dipen_uniform | lam0.001 | 3 | 0.8986 ± 0.0049 | 0.0168 ± 0.0042 | 0.1455 ± 0.0059 | 0.223 | 0.854 |
| qwen | arc_challenge -> arc_easy | switch | lam0.01 | 3 | 0.9008 ± 0.0006 | 0.0184 ± 0.0059 | 0.1461 ± 0.0034 | 0.230 | 0.855 |
| qwen | arc_easy -> arc_challenge | base | - | 1 | 0.7389 | 0.1772 | 0.4285 | 0.223 | 0.842 |
| qwen | arc_easy -> arc_challenge | ce | default | 3 | 0.7762 ± 0.0064 | 0.0799 ± 0.0110 | 0.3201 ± 0.0048 | 0.229 | 0.854 |
| qwen | arc_easy -> arc_challenge | dipen_anchor | lam0.001 | 3 | 0.7810 ± 0.0054 | 0.0788 ± 0.0035 | 0.3167 ± 0.0037 | 0.228 | 0.854 |
| qwen | arc_easy -> arc_challenge | dipen_token | lam0.0001 | 3 | 0.7716 ± 0.0122 | 0.0826 ± 0.0056 | 0.3268 ± 0.0091 | 0.228 | 0.855 |
| qwen | arc_easy -> arc_challenge | dipen_uniform | lam0.001 | 3 | 0.7759 ± 0.0020 | 0.0841 ± 0.0035 | 0.3212 ± 0.0039 | 0.207 | 0.855 |
| qwen | arc_easy -> arc_challenge | switch | lam0.1 | 3 | 0.7776 ± 0.0050 | 0.0844 ± 0.0083 | 0.3202 ± 0.0013 | 0.222 | 0.865 |

## Paired comparisons (test split, example-level bootstrap over seed means)

| backbone | ft -> eval | comparison | metric | diff | 95% CI | p | p Holm |
|---|---|---|---|---|---|---|---|
| qwen | arc_challenge -> arc_easy | dipen_anchor-ce | accuracy | -0.0006 | [-0.0038, +0.0027] | 0.688 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-ce | ece | +0.0023 | [-0.0041, +0.0060] | 0.684 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-ce | brier | +0.0012 | [-0.0005, +0.0029] | 0.158 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-switch | accuracy | -0.0003 | [-0.0034, +0.0027] | 0.856 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-switch | ece | +0.0004 | [-0.0064, +0.0045] | 0.794 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-switch | brier | -0.0000 | [-0.0017, +0.0017] | 0.932 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-ce | accuracy | +0.0048 | [-0.0003, +0.0105] | 0.086 | 0.946 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-ce | ece | -0.0011 | [-0.0079, +0.0065] | 0.758 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-ce | brier | -0.0034 | [-0.0071, +0.0002] | 0.070 | 0.840 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-switch | accuracy | +0.0034 | [-0.0029, +0.0102] | 0.304 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-switch | ece | -0.0056 | [-0.0127, +0.0027] | 0.178 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-switch | brier | -0.0036 | [-0.0086, +0.0015] | 0.178 | 1.000 |
