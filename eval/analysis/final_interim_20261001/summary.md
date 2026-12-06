# final analysis (all configs)

## val split

| backbone | ft -> eval | method | config | seeds | acc | ECE | Brier | usage CV | entropy |
|---|---|---|---|---|---|---|---|---|---|
| deepseekmoe | arc_challenge -> arc_challenge | ce | default | 4 | 0.5644 ± 0.0224 | 0.0713 ± 0.0066 | 0.5701 ± 0.0264 | - | - |
| deepseekmoe | arc_challenge -> arc_challenge | dipen_anchor | lam0.001 | 4 | 0.5736 ± 0.0174 | 0.0856 ± 0.0186 | 0.5713 ± 0.0225 | - | - |
| deepseekmoe | arc_challenge -> arc_challenge | switch | lam0.1 | 4 | 0.5577 ± 0.0249 | 0.0856 ± 0.0166 | 0.5635 ± 0.0299 | - | - |
| deepseekmoe | arc_challenge -> arc_easy | ce | default | 4 | 0.7605 ± 0.0074 | 0.0632 ± 0.0096 | 0.3532 ± 0.0108 | - | - |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor | lam0.001 | 4 | 0.7595 ± 0.0025 | 0.0533 ± 0.0109 | 0.3518 ± 0.0090 | - | - |
| deepseekmoe | arc_challenge -> arc_easy | switch | lam0.1 | 4 | 0.7600 ± 0.0135 | 0.0577 ± 0.0051 | 0.3494 ± 0.0094 | - | - |
| deepseekmoe | arc_easy -> arc_challenge | ce | default | 4 | 0.6145 ± 0.0222 | 0.1066 ± 0.0108 | 0.5160 ± 0.0119 | - | - |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor | lam0.01 | 4 | 0.6154 ± 0.0125 | 0.0876 ± 0.0176 | 0.5215 ± 0.0133 | - | - |
| deepseekmoe | arc_easy -> arc_challenge | switch | lam0.1 | 4 | 0.6313 ± 0.0234 | 0.1001 ± 0.0176 | 0.4973 ± 0.0199 | - | - |
| deepseekmoe | arc_easy -> arc_easy | ce | default | 4 | 0.8225 ± 0.0057 | 0.0462 ± 0.0031 | 0.2684 ± 0.0038 | - | - |
| deepseekmoe | arc_easy -> arc_easy | dipen_anchor | lam0.01 | 4 | 0.8235 ± 0.0044 | 0.0465 ± 0.0043 | 0.2680 ± 0.0024 | - | - |
| deepseekmoe | arc_easy -> arc_easy | switch | lam0.1 | 4 | 0.8185 ± 0.0077 | 0.0431 ± 0.0069 | 0.2633 ± 0.0093 | - | - |
| deepseekmoe | boolq -> race_high | ce | default | 5 | 0.3808 ± 0.0112 | 0.0974 ± 0.0087 | 0.7299 ± 0.0111 | - | - |
| deepseekmoe | boolq -> race_high | dipen_anchor | lam0.001 | 5 | 0.3832 ± 0.0129 | 0.0965 ± 0.0100 | 0.7301 ± 0.0083 | - | - |
| deepseekmoe | boolq -> race_high | switch | lam0.1 | 5 | 0.3780 ± 0.0120 | 0.0997 ± 0.0086 | 0.7313 ± 0.0042 | - | - |
| deepseekmoe | boolq -> race_middle | ce | default | 5 | 0.4148 ± 0.0248 | 0.0880 ± 0.0229 | 0.7104 ± 0.0142 | - | - |
| deepseekmoe | boolq -> race_middle | dipen_anchor | lam0.001 | 5 | 0.4236 ± 0.0254 | 0.0852 ± 0.0149 | 0.7035 ± 0.0147 | - | - |
| deepseekmoe | boolq -> race_middle | switch | lam0.1 | 5 | 0.4220 ± 0.0164 | 0.0845 ± 0.0118 | 0.7063 ± 0.0095 | - | - |
| deepseekmoe | math -> gsm8k | ce | default | 5 | 0.0740 ± 0.0053 | 0.8372 ± 0.0027 | 0.7670 ± 0.0038 | - | - |
| deepseekmoe | math -> gsm8k | dipen_anchor | lam0.001 | 5 | 0.0732 ± 0.0061 | 0.8385 ± 0.0077 | 0.7692 ± 0.0084 | - | - |
| deepseekmoe | math -> gsm8k | switch | lam0.001 | 5 | 0.0732 ± 0.0101 | 0.8374 ± 0.0092 | 0.7670 ± 0.0069 | - | - |
| deepseekmoe | openbookqa -> arc_challenge | ce | default | 5 | 0.6314 ± 0.0156 | 0.0882 ± 0.0094 | 0.5029 ± 0.0098 | - | - |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor | lam0.01 | 5 | 0.6060 ± 0.0156 | 0.0880 ± 0.0128 | 0.5129 ± 0.0122 | - | - |
| deepseekmoe | openbookqa -> arc_challenge | switch | lam0.1 | 5 | 0.6421 ± 0.0071 | 0.0734 ± 0.0179 | 0.4909 ± 0.0116 | - | - |
| deepseekmoe | openbookqa -> arc_easy | ce | default | 5 | 0.7092 ± 0.0086 | 0.0856 ± 0.0070 | 0.4008 ± 0.0119 | - | - |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.7116 ± 0.0185 | 0.0727 ± 0.0125 | 0.3985 ± 0.0119 | - | - |
| deepseekmoe | openbookqa -> arc_easy | switch | lam0.1 | 5 | 0.7092 ± 0.0176 | 0.0689 ± 0.0205 | 0.3935 ± 0.0213 | - | - |
| deepseekmoe | race_high -> race_high | ce | default | 4 | 0.7575 ± 0.0111 | 0.0509 ± 0.0089 | 0.3546 ± 0.0087 | - | - |
| deepseekmoe | race_high -> race_high | dipen_anchor | lam0.01 | 4 | 0.7465 ± 0.0117 | 0.0472 ± 0.0078 | 0.3556 ± 0.0160 | - | - |
| deepseekmoe | race_high -> race_high | switch | lam0.01 | 4 | 0.7545 ± 0.0164 | 0.0502 ± 0.0106 | 0.3510 ± 0.0141 | - | - |
| deepseekmoe | race_high -> race_middle | ce | default | 4 | 0.7720 ± 0.0075 | 0.0459 ± 0.0095 | 0.3256 ± 0.0053 | - | - |
| deepseekmoe | race_high -> race_middle | dipen_anchor | lam0.01 | 4 | 0.7665 ± 0.0257 | 0.0485 ± 0.0102 | 0.3275 ± 0.0195 | - | - |
| deepseekmoe | race_high -> race_middle | switch | lam0.01 | 4 | 0.7725 ± 0.0111 | 0.0475 ± 0.0119 | 0.3246 ± 0.0121 | - | - |
| deepseekmoe | race_middle -> race_high | ce | default | 5 | 0.7584 ± 0.0125 | 0.0520 ± 0.0144 | 0.3524 ± 0.0107 | - | - |
| deepseekmoe | race_middle -> race_high | dipen_anchor | lam0.01 | 4 | 0.7635 ± 0.0148 | 0.0466 ± 0.0049 | 0.3441 ± 0.0099 | - | - |
| deepseekmoe | race_middle -> race_high | switch | lam0.01 | 5 | 0.7604 ± 0.0112 | 0.0511 ± 0.0126 | 0.3469 ± 0.0086 | - | - |
| deepseekmoe | race_middle -> race_middle | ce | default | 5 | 0.8076 ± 0.0070 | 0.0513 ± 0.0160 | 0.2901 ± 0.0041 | - | - |
| deepseekmoe | race_middle -> race_middle | dipen_anchor | lam0.01 | 4 | 0.8040 ± 0.0094 | 0.0406 ± 0.0083 | 0.2895 ± 0.0071 | - | - |
| deepseekmoe | race_middle -> race_middle | switch | lam0.01 | 5 | 0.8072 ± 0.0079 | 0.0425 ± 0.0097 | 0.2887 ± 0.0051 | - | - |
| qwen | arc_challenge -> arc_challenge | ce | default | 5 | 0.8033 ± 0.0133 | 0.0602 ± 0.0050 | 0.2757 ± 0.0145 | - | - |
| qwen | arc_challenge -> arc_challenge | dipen_anchor | lam0.01 | 5 | 0.8007 ± 0.0115 | 0.0552 ± 0.0145 | 0.2753 ± 0.0139 | - | - |
| qwen | arc_challenge -> arc_challenge | switch | lam0.1 | 5 | 0.8047 ± 0.0129 | 0.0524 ± 0.0077 | 0.2752 ± 0.0166 | - | - |
| qwen | arc_challenge -> arc_easy | base | - | 1 | 0.8980 | 0.0704 | 0.1755 | - | - |
| qwen | arc_challenge -> arc_easy | ce | default | 5 | 0.9088 ± 0.0076 | 0.0350 ± 0.0045 | 0.1391 ± 0.0043 | - | - |
| qwen | arc_challenge -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.9084 ± 0.0048 | 0.0329 ± 0.0110 | 0.1391 ± 0.0028 | - | - |
| qwen | arc_challenge -> arc_easy | switch | lam0.1 | 5 | 0.9124 ± 0.0074 | 0.0340 ± 0.0098 | 0.1377 ± 0.0051 | - | - |
| qwen | arc_easy -> arc_challenge | base | - | 1 | 0.7525 | 0.1826 | 0.4136 | - | - |
| qwen | arc_easy -> arc_challenge | ce | default | 5 | 0.8214 ± 0.0084 | 0.0742 ± 0.0106 | 0.2721 ± 0.0086 | - | - |
| qwen | arc_easy -> arc_challenge | dipen_anchor | lam0.001 | 5 | 0.8201 ± 0.0087 | 0.0649 ± 0.0035 | 0.2711 ± 0.0099 | - | - |
| qwen | arc_easy -> arc_challenge | switch | lam0.1 | 5 | 0.8261 ± 0.0100 | 0.0654 ± 0.0156 | 0.2660 ± 0.0110 | - | - |
| qwen | arc_easy -> arc_easy | ce | default | 5 | 0.9172 ± 0.0066 | 0.0336 ± 0.0063 | 0.1270 ± 0.0047 | - | - |
| qwen | arc_easy -> arc_easy | dipen_anchor | lam0.001 | 5 | 0.9224 ± 0.0055 | 0.0343 ± 0.0055 | 0.1261 ± 0.0051 | - | - |
| qwen | arc_easy -> arc_easy | switch | lam0.1 | 5 | 0.9200 ± 0.0058 | 0.0347 ± 0.0103 | 0.1246 ± 0.0046 | - | - |
| qwen | boolq -> race_high | base | - | 1 | 0.7860 | 0.0720 | 0.3174 | - | - |
| qwen | boolq -> race_high | ce | default | 5 | 0.8172 ± 0.0073 | 0.0675 ± 0.0170 | 0.2514 ± 0.0057 | - | - |
| qwen | boolq -> race_high | dipen_anchor | lam0.001 | 5 | 0.8196 ± 0.0074 | 0.0696 ± 0.0074 | 0.2555 ± 0.0038 | - | - |
| qwen | boolq -> race_high | switch | lam0.1 | 5 | 0.8196 ± 0.0070 | 0.0660 ± 0.0129 | 0.2532 ± 0.0060 | - | - |
| qwen | boolq -> race_middle | base | - | 1 | 0.8200 | 0.0769 | 0.2666 | - | - |
| qwen | boolq -> race_middle | ce | default | 5 | 0.8616 ± 0.0088 | 0.0679 ± 0.0088 | 0.2116 ± 0.0068 | - | - |
| qwen | boolq -> race_middle | dipen_anchor | lam0.001 | 5 | 0.8668 ± 0.0061 | 0.0684 ± 0.0032 | 0.2115 ± 0.0043 | - | - |
| qwen | boolq -> race_middle | switch | lam0.1 | 5 | 0.8672 ± 0.0033 | 0.0666 ± 0.0068 | 0.2099 ± 0.0067 | - | - |
| qwen | math -> gsm8k | base | - | 1 | 0.3160 | 0.5222 | 0.5130 | - | - |
| qwen | math -> gsm8k | ce | default | 5 | 0.6368 ± 0.0367 | 0.2889 ± 0.0324 | 0.3026 ± 0.0257 | - | - |
| qwen | math -> gsm8k | dipen_anchor | lam0.001 | 5 | 0.6340 ± 0.0385 | 0.2905 ± 0.0378 | 0.3045 ± 0.0293 | - | - |
| qwen | math -> gsm8k | switch | lam0.001 | 5 | 0.6380 ± 0.0486 | 0.2871 ± 0.0454 | 0.3007 ± 0.0387 | - | - |
| qwen | openbookqa -> arc_challenge | base | - | 1 | 0.7525 | 0.1826 | 0.4136 | - | - |
| qwen | openbookqa -> arc_challenge | ce | default | 5 | 0.7900 ± 0.0119 | 0.0845 ± 0.0063 | 0.3101 ± 0.0148 | - | - |
| qwen | openbookqa -> arc_challenge | dipen_anchor | lam0.01 | 5 | 0.7839 ± 0.0139 | 0.0857 ± 0.0092 | 0.3083 ± 0.0147 | - | - |
| qwen | openbookqa -> arc_challenge | switch | lam0.01 | 5 | 0.7873 ± 0.0122 | 0.0795 ± 0.0101 | 0.3065 ± 0.0078 | - | - |
| qwen | openbookqa -> arc_easy | base | - | 1 | 0.8980 | 0.0704 | 0.1755 | - | - |
| qwen | openbookqa -> arc_easy | ce | default | 5 | 0.8756 ± 0.0094 | 0.0427 ± 0.0051 | 0.1843 ± 0.0091 | - | - |
| qwen | openbookqa -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.8748 ± 0.0054 | 0.0351 ± 0.0077 | 0.1848 ± 0.0065 | - | - |
| qwen | openbookqa -> arc_easy | switch | lam0.01 | 5 | 0.8772 ± 0.0084 | 0.0357 ± 0.0055 | 0.1799 ± 0.0098 | - | - |
| qwen | race_high -> race_high | ce | default | 5 | 0.8612 ± 0.0076 | 0.0328 ± 0.0066 | 0.1989 ± 0.0113 | - | - |
| qwen | race_high -> race_high | dipen_anchor | lam0.1 | 5 | 0.8568 ± 0.0046 | 0.0354 ± 0.0086 | 0.2037 ± 0.0077 | - | - |
| qwen | race_high -> race_high | switch | lam0.001 | 5 | 0.8612 ± 0.0067 | 0.0352 ± 0.0086 | 0.2000 ± 0.0099 | - | - |
| qwen | race_high -> race_middle | base | - | 1 | 0.8200 | 0.0769 | 0.2666 | - | - |
| qwen | race_high -> race_middle | ce | default | 5 | 0.8680 ± 0.0014 | 0.0365 ± 0.0115 | 0.1938 ± 0.0062 | - | - |
| qwen | race_high -> race_middle | dipen_anchor | lam0.1 | 5 | 0.8652 ± 0.0036 | 0.0397 ± 0.0099 | 0.1972 ± 0.0075 | - | - |
| qwen | race_high -> race_middle | switch | lam0.001 | 5 | 0.8652 ± 0.0041 | 0.0382 ± 0.0097 | 0.1958 ± 0.0063 | - | - |
| qwen | race_middle -> race_high | base | - | 1 | 0.7860 | 0.0720 | 0.3174 | - | - |
| qwen | race_middle -> race_high | ce | default | 5 | 0.8416 ± 0.0043 | 0.0347 ± 0.0075 | 0.2180 ± 0.0047 | - | - |
| qwen | race_middle -> race_high | dipen_anchor | lam0.01 | 5 | 0.8436 ± 0.0059 | 0.0337 ± 0.0040 | 0.2171 ± 0.0069 | - | - |
| qwen | race_middle -> race_high | switch | lam0.01 | 5 | 0.8472 ± 0.0023 | 0.0338 ± 0.0088 | 0.2155 ± 0.0046 | - | - |
| qwen | race_middle -> race_middle | ce | default | 5 | 0.8764 ± 0.0071 | 0.0366 ± 0.0027 | 0.1856 ± 0.0039 | - | - |
| qwen | race_middle -> race_middle | dipen_anchor | lam0.01 | 5 | 0.8768 ± 0.0076 | 0.0343 ± 0.0057 | 0.1861 ± 0.0046 | - | - |
| qwen | race_middle -> race_middle | switch | lam0.01 | 5 | 0.8784 ± 0.0086 | 0.0386 ± 0.0089 | 0.1865 ± 0.0071 | - | - |

## test split

| backbone | ft -> eval | method | config | seeds | acc | ECE | Brier | usage CV | entropy |
|---|---|---|---|---|---|---|---|---|---|
| deepseekmoe | arc_challenge -> arc_easy | ce | default | 4 | 0.7561 ± 0.0068 | 0.0530 ± 0.0061 | 0.3505 ± 0.0089 | 0.370 | 0.835 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor | lam0.001 | 4 | 0.7583 ± 0.0031 | 0.0542 ± 0.0080 | 0.3486 ± 0.0091 | 0.370 | 0.835 |
| deepseekmoe | arc_challenge -> arc_easy | switch | lam0.1 | 4 | 0.7597 ± 0.0075 | 0.0607 ± 0.0075 | 0.3481 ± 0.0076 | 0.342 | 0.841 |
| deepseekmoe | arc_easy -> arc_challenge | ce | default | 4 | 0.5915 ± 0.0108 | 0.1246 ± 0.0118 | 0.5521 ± 0.0043 | 0.336 | 0.839 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor | lam0.01 | 4 | 0.5862 ± 0.0089 | 0.1214 ± 0.0099 | 0.5542 ± 0.0051 | 0.358 | 0.834 |
| deepseekmoe | arc_easy -> arc_challenge | switch | lam0.1 | 4 | 0.5962 ± 0.0101 | 0.1280 ± 0.0101 | 0.5437 ± 0.0036 | 0.290 | 0.849 |
| deepseekmoe | boolq -> race_high | ce | default | 4 | 0.4200 ± 0.0173 | 0.0572 ± 0.0136 | 0.6992 ± 0.0126 | 0.169 | 0.851 |
| deepseekmoe | boolq -> race_high | dipen_anchor | lam0.001 | 4 | 0.4260 ± 0.0144 | 0.0530 ± 0.0135 | 0.6943 ± 0.0124 | 0.168 | 0.852 |
| deepseekmoe | boolq -> race_high | switch | lam0.1 | 4 | 0.4216 ± 0.0154 | 0.0541 ± 0.0112 | 0.6950 ± 0.0097 | 0.170 | 0.852 |
| deepseekmoe | boolq -> race_middle | ce | default | 5 | 0.4389 ± 0.0156 | 0.0664 ± 0.0188 | 0.6798 ± 0.0142 | 0.206 | 0.853 |
| deepseekmoe | boolq -> race_middle | dipen_anchor | lam0.001 | 5 | 0.4428 ± 0.0174 | 0.0636 ± 0.0190 | 0.6738 ± 0.0120 | 0.206 | 0.853 |
| deepseekmoe | boolq -> race_middle | switch | lam0.1 | 5 | 0.4398 ± 0.0068 | 0.0660 ± 0.0177 | 0.6779 ± 0.0069 | 0.208 | 0.854 |
| deepseekmoe | math -> gsm8k | ce | default | 5 | 0.0667 ± 0.0073 | 0.8443 ± 0.0056 | 0.7741 ± 0.0047 | 0.413 | 0.836 |
| deepseekmoe | math -> gsm8k | dipen_anchor | lam0.001 | 5 | 0.0667 ± 0.0073 | 0.8439 ± 0.0056 | 0.7735 ± 0.0046 | 0.414 | 0.835 |
| deepseekmoe | math -> gsm8k | switch | lam0.001 | 5 | 0.0699 ± 0.0038 | 0.8413 ± 0.0037 | 0.7718 ± 0.0048 | 0.413 | 0.836 |
| deepseekmoe | openbookqa -> arc_challenge | ce | default | 5 | 0.6046 ± 0.0092 | 0.0870 ± 0.0102 | 0.5304 ± 0.0050 | 0.333 | 0.843 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor | lam0.01 | 5 | 0.6014 ± 0.0103 | 0.0806 ± 0.0106 | 0.5302 ± 0.0072 | 0.353 | 0.837 |
| deepseekmoe | openbookqa -> arc_challenge | switch | lam0.1 | 5 | 0.6048 ± 0.0173 | 0.0844 ± 0.0198 | 0.5298 ± 0.0132 | 0.277 | 0.855 |
| deepseekmoe | openbookqa -> arc_easy | ce | default | 5 | 0.7396 ± 0.0089 | 0.0453 ± 0.0075 | 0.3688 ± 0.0105 | 0.360 | 0.840 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.7379 ± 0.0101 | 0.0405 ± 0.0033 | 0.3698 ± 0.0079 | 0.386 | 0.833 |
| deepseekmoe | openbookqa -> arc_easy | switch | lam0.1 | 5 | 0.7386 ± 0.0112 | 0.0446 ± 0.0138 | 0.3691 ± 0.0160 | 0.295 | 0.853 |
| deepseekmoe | race_high -> race_middle | ce | default | 4 | 0.7862 ± 0.0080 | 0.0324 ± 0.0060 | 0.3157 ± 0.0086 | 0.198 | 0.854 |
| deepseekmoe | race_high -> race_middle | dipen_anchor | lam0.01 | 4 | 0.7850 ± 0.0196 | 0.0356 ± 0.0059 | 0.3144 ± 0.0158 | 0.196 | 0.853 |
| deepseekmoe | race_high -> race_middle | switch | lam0.01 | 4 | 0.7850 ± 0.0093 | 0.0343 ± 0.0074 | 0.3121 ± 0.0130 | 0.198 | 0.855 |
| deepseekmoe | race_middle -> race_high | ce | default | 3 | 0.7330 ± 0.0020 | 0.0439 ± 0.0039 | 0.3854 ± 0.0011 | 0.165 | 0.853 |
| deepseekmoe | race_middle -> race_high | dipen_anchor | lam0.01 | 3 | 0.7334 ± 0.0027 | 0.0332 ± 0.0077 | 0.3818 ± 0.0032 | 0.162 | 0.851 |
| deepseekmoe | race_middle -> race_high | switch | lam0.01 | 3 | 0.7341 ± 0.0033 | 0.0337 ± 0.0039 | 0.3846 ± 0.0021 | 0.167 | 0.853 |
| qwen | arc_challenge -> arc_easy | base | - | 1 | 0.8851 | 0.0710 | 0.1883 | 0.236 | 0.841 |
| qwen | arc_challenge -> arc_easy | ce | default | 5 | 0.8994 ± 0.0040 | 0.0183 ± 0.0061 | 0.1460 ± 0.0045 | 0.233 | 0.854 |
| qwen | arc_challenge -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.9025 ± 0.0059 | 0.0193 ± 0.0039 | 0.1447 ± 0.0059 | 0.233 | 0.851 |
| qwen | arc_challenge -> arc_easy | switch | lam0.1 | 5 | 0.9007 ± 0.0045 | 0.0169 ± 0.0057 | 0.1455 ± 0.0047 | 0.227 | 0.859 |
| qwen | arc_easy -> arc_challenge | base | - | 1 | 0.7389 | 0.1772 | 0.4285 | 0.223 | 0.842 |
| qwen | arc_easy -> arc_challenge | ce | default | 5 | 0.7725 ± 0.0065 | 0.0872 ± 0.0094 | 0.3241 ± 0.0041 | 0.226 | 0.856 |
| qwen | arc_easy -> arc_challenge | dipen_anchor | lam0.001 | 5 | 0.7778 ± 0.0071 | 0.0802 ± 0.0086 | 0.3213 ± 0.0030 | 0.226 | 0.854 |
| qwen | arc_easy -> arc_challenge | switch | lam0.1 | 5 | 0.7741 ± 0.0063 | 0.0849 ± 0.0176 | 0.3245 ± 0.0055 | 0.220 | 0.864 |
| qwen | boolq -> race_high | base | - | 1 | 0.7601 | 0.0867 | 0.3583 | 0.176 | 0.841 |
| qwen | boolq -> race_high | ce | default | 5 | 0.8154 ± 0.0035 | 0.0645 ± 0.0103 | 0.2733 ± 0.0055 | 0.196 | 0.857 |
| qwen | boolq -> race_high | dipen_anchor | lam0.001 | 5 | 0.8158 ± 0.0040 | 0.0657 ± 0.0072 | 0.2746 ± 0.0046 | 0.196 | 0.856 |
| qwen | boolq -> race_high | switch | lam0.1 | 5 | 0.8159 ± 0.0059 | 0.0640 ± 0.0126 | 0.2734 ± 0.0061 | 0.199 | 0.858 |
| qwen | boolq -> race_middle | base | - | 1 | 0.8113 | 0.0797 | 0.2809 | 0.184 | 0.835 |
| qwen | boolq -> race_middle | ce | default | 5 | 0.8414 ± 0.0031 | 0.0778 ± 0.0072 | 0.2315 ± 0.0064 | 0.193 | 0.852 |
| qwen | boolq -> race_middle | dipen_anchor | lam0.001 | 5 | 0.8421 ± 0.0015 | 0.0781 ± 0.0051 | 0.2337 ± 0.0038 | 0.194 | 0.851 |
| qwen | boolq -> race_middle | switch | lam0.1 | 5 | 0.8442 ± 0.0017 | 0.0755 ± 0.0057 | 0.2317 ± 0.0049 | 0.196 | 0.853 |
| qwen | math -> gsm8k | base | - | 1 | 0.1865 | 0.6485 | 0.5945 | 0.246 | 0.814 |
| qwen | math -> gsm8k | ce | default | 5 | 0.4414 ± 0.0461 | 0.4745 ± 0.0396 | 0.4649 ± 0.0317 | 0.250 | 0.807 |
| qwen | math -> gsm8k | dipen_anchor | lam0.001 | 5 | 0.4281 ± 0.0402 | 0.4807 ± 0.0374 | 0.4685 ± 0.0288 | 0.249 | 0.807 |
| qwen | math -> gsm8k | switch | lam0.001 | 5 | 0.4388 ± 0.0381 | 0.4765 ± 0.0337 | 0.4643 ± 0.0268 | 0.250 | 0.807 |
| qwen | openbookqa -> arc_challenge | base | - | 1 | 0.7389 | 0.1772 | 0.4285 | 0.223 | 0.842 |
| qwen | openbookqa -> arc_challenge | ce | default | 5 | 0.7770 ± 0.0082 | 0.0651 ± 0.0051 | 0.3113 ± 0.0028 | 0.229 | 0.861 |
| qwen | openbookqa -> arc_challenge | dipen_anchor | lam0.01 | 5 | 0.7792 ± 0.0042 | 0.0677 ± 0.0038 | 0.3136 ± 0.0037 | 0.228 | 0.855 |
| qwen | openbookqa -> arc_challenge | switch | lam0.01 | 5 | 0.7799 ± 0.0030 | 0.0664 ± 0.0086 | 0.3132 ± 0.0047 | 0.229 | 0.862 |
| qwen | openbookqa -> arc_easy | base | - | 1 | 0.8851 | 0.0710 | 0.1883 | 0.236 | 0.841 |
| qwen | openbookqa -> arc_easy | ce | default | 5 | 0.8747 ± 0.0096 | 0.0288 ± 0.0090 | 0.1824 ± 0.0100 | 0.239 | 0.859 |
| qwen | openbookqa -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.8753 ± 0.0044 | 0.0292 ± 0.0047 | 0.1824 ± 0.0059 | 0.240 | 0.853 |
| qwen | openbookqa -> arc_easy | switch | lam0.01 | 5 | 0.8786 ± 0.0046 | 0.0267 ± 0.0050 | 0.1786 ± 0.0062 | 0.238 | 0.861 |
| qwen | race_high -> race_middle | base | - | 1 | 0.8113 | 0.0797 | 0.2809 | 0.184 | 0.835 |
| qwen | race_high -> race_middle | ce | default | 5 | 0.8702 ± 0.0040 | 0.0217 ± 0.0065 | 0.1867 ± 0.0027 | 0.184 | 0.845 |
| qwen | race_high -> race_middle | dipen_anchor | lam0.1 | 5 | 0.8691 ± 0.0050 | 0.0245 ± 0.0082 | 0.1880 ± 0.0031 | 0.184 | 0.838 |
| qwen | race_high -> race_middle | switch | lam0.001 | 5 | 0.8701 ± 0.0022 | 0.0254 ± 0.0046 | 0.1850 ± 0.0030 | 0.183 | 0.844 |
| qwen | race_middle -> race_high | base | - | 1 | 0.7601 | 0.0867 | 0.3583 | 0.176 | 0.841 |
| qwen | race_middle -> race_high | ce | default | 5 | 0.8389 ± 0.0028 | 0.0137 ± 0.0035 | 0.2343 ± 0.0012 | 0.184 | 0.852 |
| qwen | race_middle -> race_high | dipen_anchor | lam0.01 | 5 | 0.8393 ± 0.0011 | 0.0135 ± 0.0040 | 0.2338 ± 0.0008 | 0.177 | 0.846 |
| qwen | race_middle -> race_high | switch | lam0.01 | 5 | 0.8377 ± 0.0017 | 0.0136 ± 0.0027 | 0.2344 ± 0.0012 | 0.188 | 0.854 |

## Paired comparisons (test split, example-level bootstrap over seed means)

| backbone | ft -> eval | comparison | metric | diff | 95% CI | p | p Holm |
|---|---|---|---|---|---|---|---|
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-ce | accuracy | +0.0022 | [-0.0014, +0.0057] | 0.246 | 1.000 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-ce | ece | +0.0012 | [-0.0039, +0.0051] | 0.798 | 1.000 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-ce | brier | -0.0019 | [-0.0034, -0.0004] | 0.016 | 1.000 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-switch | accuracy | -0.0014 | [-0.0054, +0.0032] | 0.594 | 1.000 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-switch | ece | -0.0064 | [-0.0106, -0.0012] | 0.018 | 1.000 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-switch | brier | +0.0005 | [-0.0017, +0.0025] | 0.692 | 1.000 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-ce | accuracy | -0.0053 | [-0.0132, +0.0021] | 0.182 | 1.000 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-ce | ece | -0.0032 | [-0.0117, +0.0051] | 0.460 | 1.000 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-ce | brier | +0.0020 | [-0.0036, +0.0074] | 0.494 | 1.000 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-switch | accuracy | -0.0100 | [-0.0196, +0.0000] | 0.052 | 1.000 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-switch | ece | -0.0066 | [-0.0168, +0.0035] | 0.208 | 1.000 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-switch | brier | +0.0105 | [+0.0028, +0.0183] | 0.010 | 1.000 |
| deepseekmoe | boolq -> race_high | dipen_anchor-ce | accuracy | +0.0059 | [+0.0016, +0.0106] | 0.012 | 1.000 |
| deepseekmoe | boolq -> race_high | dipen_anchor-ce | ece | -0.0042 | [-0.0094, +0.0008] | 0.092 | 1.000 |
| deepseekmoe | boolq -> race_high | dipen_anchor-ce | brier | -0.0049 | [-0.0062, -0.0035] | 0.001 | 0.108 |
| deepseekmoe | boolq -> race_high | dipen_anchor-switch | accuracy | +0.0044 | [-0.0007, +0.0091] | 0.078 | 1.000 |
| deepseekmoe | boolq -> race_high | dipen_anchor-switch | ece | -0.0011 | [-0.0058, +0.0042] | 0.746 | 1.000 |
| deepseekmoe | boolq -> race_high | dipen_anchor-switch | brier | -0.0006 | [-0.0020, +0.0007] | 0.378 | 1.000 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-ce | accuracy | +0.0039 | [-0.0018, +0.0096] | 0.198 | 1.000 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-ce | ece | -0.0028 | [-0.0094, +0.0061] | 0.584 | 1.000 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-ce | brier | -0.0060 | [-0.0080, -0.0042] | 0.001 | 0.108 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-switch | accuracy | +0.0029 | [-0.0028, +0.0091] | 0.332 | 1.000 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-switch | ece | -0.0024 | [-0.0099, +0.0059] | 0.562 | 1.000 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-switch | brier | -0.0041 | [-0.0060, -0.0024] | 0.001 | 0.108 |
| deepseekmoe | math -> gsm8k | dipen_anchor-ce | accuracy | +0.0000 | [-0.0056, +0.0055] | 0.978 | 1.000 |
| deepseekmoe | math -> gsm8k | dipen_anchor-ce | ece | -0.0004 | [-0.0056, +0.0052] | 0.930 | 1.000 |
| deepseekmoe | math -> gsm8k | dipen_anchor-ce | brier | -0.0006 | [-0.0050, +0.0038] | 0.850 | 1.000 |
| deepseekmoe | math -> gsm8k | dipen_anchor-switch | accuracy | -0.0032 | [-0.0089, +0.0027] | 0.300 | 1.000 |
| deepseekmoe | math -> gsm8k | dipen_anchor-switch | ece | +0.0026 | [-0.0036, +0.0085] | 0.390 | 1.000 |
| deepseekmoe | math -> gsm8k | dipen_anchor-switch | brier | +0.0017 | [-0.0036, +0.0067] | 0.498 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-ce | accuracy | -0.0032 | [-0.0119, +0.0044] | 0.398 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-ce | ece | -0.0064 | [-0.0147, +0.0042] | 0.304 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-ce | brier | -0.0002 | [-0.0064, +0.0057] | 0.984 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-switch | accuracy | -0.0034 | [-0.0130, +0.0065] | 0.514 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-switch | ece | -0.0038 | [-0.0138, +0.0070] | 0.572 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-switch | brier | +0.0004 | [-0.0079, +0.0086] | 0.896 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-ce | accuracy | -0.0017 | [-0.0070, +0.0031] | 0.518 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-ce | ece | -0.0048 | [-0.0112, +0.0011] | 0.112 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-ce | brier | +0.0010 | [-0.0031, +0.0051] | 0.628 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-switch | accuracy | -0.0008 | [-0.0062, +0.0052] | 0.818 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-switch | ece | -0.0041 | [-0.0113, +0.0017] | 0.150 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-switch | brier | +0.0007 | [-0.0045, +0.0064] | 0.818 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-ce | accuracy | -0.0012 | [-0.0073, +0.0050] | 0.752 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-ce | ece | +0.0031 | [-0.0065, +0.0111] | 0.692 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-ce | brier | -0.0012 | [-0.0056, +0.0031] | 0.574 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-switch | accuracy | +0.0000 | [-0.0063, +0.0066] | 0.956 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-switch | ece | +0.0013 | [-0.0083, +0.0088] | 0.932 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-switch | brier | +0.0023 | [-0.0023, +0.0067] | 0.292 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-ce | accuracy | +0.0004 | [-0.0045, +0.0051] | 0.910 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-ce | ece | -0.0107 | [-0.0150, -0.0027] | 0.004 | 0.420 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-ce | brier | -0.0036 | [-0.0075, +0.0001] | 0.058 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-switch | accuracy | -0.0008 | [-0.0053, +0.0038] | 0.714 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-switch | ece | -0.0005 | [-0.0070, +0.0052] | 0.848 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-switch | brier | -0.0029 | [-0.0061, +0.0006] | 0.104 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-ce | accuracy | +0.0031 | [+0.0005, +0.0058] | 0.020 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-ce | ece | +0.0010 | [-0.0037, +0.0046] | 0.894 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-ce | brier | -0.0013 | [-0.0029, +0.0000] | 0.054 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-switch | accuracy | +0.0019 | [-0.0010, +0.0048] | 0.230 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-switch | ece | +0.0025 | [-0.0030, +0.0054] | 0.506 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-switch | brier | -0.0008 | [-0.0027, +0.0010] | 0.348 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-ce | accuracy | +0.0053 | [+0.0010, +0.0097] | 0.016 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-ce | ece | -0.0070 | [-0.0104, +0.0005] | 0.060 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-ce | brier | -0.0028 | [-0.0055, -0.0001] | 0.048 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-switch | accuracy | +0.0038 | [-0.0019, +0.0090] | 0.182 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-switch | ece | -0.0047 | [-0.0100, +0.0025] | 0.196 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-switch | brier | -0.0032 | [-0.0073, +0.0016] | 0.174 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-ce | accuracy | +0.0004 | [-0.0025, +0.0030] | 0.792 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-ce | ece | +0.0012 | [-0.0010, +0.0043] | 0.228 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-ce | brier | +0.0013 | [-0.0003, +0.0029] | 0.098 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-switch | accuracy | -0.0001 | [-0.0026, +0.0024] | 0.932 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-switch | ece | +0.0017 | [-0.0012, +0.0042] | 0.250 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-switch | brier | +0.0012 | [-0.0002, +0.0029] | 0.100 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-ce | accuracy | +0.0007 | [-0.0021, +0.0039] | 0.682 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-ce | ece | +0.0003 | [-0.0035, +0.0033] | 0.962 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-ce | brier | +0.0022 | [-0.0001, +0.0044] | 0.054 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-switch | accuracy | -0.0021 | [-0.0054, +0.0007] | 0.204 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-switch | ece | +0.0027 | [-0.0013, +0.0052] | 0.216 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-switch | brier | +0.0020 | [-0.0002, +0.0042] | 0.068 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-ce | accuracy | -0.0133 | [-0.0244, -0.0023] | 0.016 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-ce | ece | +0.0062 | [-0.0048, +0.0177] | 0.274 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-ce | brier | +0.0035 | [-0.0058, +0.0127] | 0.448 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-switch | accuracy | -0.0108 | [-0.0214, +0.0006] | 0.062 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-switch | ece | +0.0043 | [-0.0070, +0.0146] | 0.446 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-switch | brier | +0.0042 | [-0.0049, +0.0131] | 0.350 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-ce | accuracy | +0.0022 | [-0.0038, +0.0077] | 0.436 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-ce | ece | +0.0025 | [-0.0033, +0.0095] | 0.342 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-ce | brier | +0.0023 | [-0.0022, +0.0066] | 0.312 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-switch | accuracy | -0.0007 | [-0.0063, +0.0048] | 0.760 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-switch | ece | +0.0012 | [-0.0057, +0.0071] | 0.748 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-switch | brier | +0.0003 | [-0.0041, +0.0049] | 0.844 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-ce | accuracy | +0.0005 | [-0.0029, +0.0038] | 0.764 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-ce | ece | +0.0004 | [-0.0043, +0.0038] | 0.960 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-ce | brier | -0.0001 | [-0.0027, +0.0024] | 0.964 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-switch | accuracy | -0.0034 | [-0.0067, -0.0003] | 0.040 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-switch | ece | +0.0025 | [-0.0020, +0.0060] | 0.312 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-switch | brier | +0.0038 | [+0.0013, +0.0065] | 0.004 | 0.420 |
| qwen | race_high -> race_middle | dipen_anchor-ce | accuracy | -0.0011 | [-0.0050, +0.0031] | 0.622 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-ce | ece | +0.0028 | [-0.0040, +0.0070] | 0.582 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-ce | brier | +0.0013 | [-0.0019, +0.0044] | 0.406 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-switch | accuracy | -0.0010 | [-0.0049, +0.0032] | 0.680 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-switch | ece | -0.0008 | [-0.0062, +0.0051] | 0.800 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-switch | brier | +0.0030 | [-0.0004, +0.0062] | 0.070 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-ce | accuracy | +0.0005 | [-0.0016, +0.0027] | 0.688 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-ce | ece | -0.0002 | [-0.0031, +0.0049] | 0.732 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-ce | brier | -0.0004 | [-0.0017, +0.0008] | 0.454 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-switch | accuracy | +0.0016 | [-0.0007, +0.0039] | 0.176 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-switch | ece | -0.0001 | [-0.0035, +0.0049] | 0.688 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-switch | brier | -0.0006 | [-0.0019, +0.0008] | 0.362 | 1.000 |
