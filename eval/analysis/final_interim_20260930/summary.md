# final analysis (all configs)

## val split

| backbone | ft -> eval | method | config | seeds | acc | ECE | Brier | usage CV | entropy |
|---|---|---|---|---|---|---|---|---|---|
| deepseekmoe | arc_challenge -> arc_challenge | ce | default | 2 | 0.5585 ± 0.0331 | 0.0727 ± 0.0041 | 0.5707 ± 0.0442 | - | - |
| deepseekmoe | arc_challenge -> arc_challenge | dipen_anchor | lam0.001 | 2 | 0.5803 ± 0.0166 | 0.0955 ± 0.0225 | 0.5708 ± 0.0375 | - | - |
| deepseekmoe | arc_challenge -> arc_challenge | switch | lam0.1 | 2 | 0.5502 ± 0.0402 | 0.0780 ± 0.0096 | 0.5665 ± 0.0507 | - | - |
| deepseekmoe | arc_challenge -> arc_easy | ce | default | 2 | 0.7600 ± 0.0000 | 0.0572 ± 0.0100 | 0.3486 ± 0.0134 | - | - |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor | lam0.001 | 2 | 0.7610 ± 0.0014 | 0.0495 ± 0.0149 | 0.3495 ± 0.0112 | - | - |
| deepseekmoe | arc_challenge -> arc_easy | switch | lam0.1 | 2 | 0.7540 ± 0.0141 | 0.0584 ± 0.0014 | 0.3526 ± 0.0101 | - | - |
| deepseekmoe | arc_easy -> arc_challenge | ce | default | 2 | 0.6204 ± 0.0355 | 0.0988 ± 0.0104 | 0.5061 ± 0.0055 | - | - |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor | lam0.01 | 2 | 0.6221 ± 0.0095 | 0.0731 ± 0.0099 | 0.5100 ± 0.0007 | - | - |
| deepseekmoe | arc_easy -> arc_challenge | switch | lam0.1 | 2 | 0.6371 ± 0.0307 | 0.0990 ± 0.0161 | 0.4875 ± 0.0173 | - | - |
| deepseekmoe | arc_easy -> arc_easy | ce | default | 2 | 0.8220 ± 0.0000 | 0.0441 ± 0.0025 | 0.2717 ± 0.0002 | - | - |
| deepseekmoe | arc_easy -> arc_easy | dipen_anchor | lam0.01 | 2 | 0.8270 ± 0.0014 | 0.0470 ± 0.0039 | 0.2682 ± 0.0013 | - | - |
| deepseekmoe | arc_easy -> arc_easy | switch | lam0.1 | 2 | 0.8120 ± 0.0028 | 0.0397 ± 0.0091 | 0.2711 ± 0.0025 | - | - |
| deepseekmoe | boolq -> race_high | ce | default | 2 | 0.3840 ± 0.0198 | 0.0925 ± 0.0058 | 0.7256 ± 0.0176 | - | - |
| deepseekmoe | boolq -> race_high | dipen_anchor | lam0.001 | 2 | 0.3760 ± 0.0028 | 0.0924 ± 0.0030 | 0.7295 ± 0.0099 | - | - |
| deepseekmoe | boolq -> race_high | switch | lam0.1 | 2 | 0.3790 ± 0.0071 | 0.0936 ± 0.0079 | 0.7299 ± 0.0046 | - | - |
| deepseekmoe | boolq -> race_middle | ce | default | 2 | 0.4190 ± 0.0184 | 0.0798 ± 0.0028 | 0.7048 ± 0.0164 | - | - |
| deepseekmoe | boolq -> race_middle | dipen_anchor | lam0.001 | 2 | 0.4290 ± 0.0240 | 0.0717 ± 0.0109 | 0.6969 ± 0.0102 | - | - |
| deepseekmoe | boolq -> race_middle | switch | lam0.1 | 2 | 0.4280 ± 0.0113 | 0.0728 ± 0.0090 | 0.7040 ± 0.0111 | - | - |
| deepseekmoe | math -> gsm8k | ce | default | 2 | 0.0700 ± 0.0028 | 0.8400 ± 0.0010 | 0.7684 ± 0.0011 | - | - |
| deepseekmoe | math -> gsm8k | dipen_anchor | lam0.001 | 2 | 0.0770 ± 0.0014 | 0.8345 ± 0.0030 | 0.7660 ± 0.0040 | - | - |
| deepseekmoe | math -> gsm8k | switch | lam0.001 | 2 | 0.0790 ± 0.0071 | 0.8316 ± 0.0056 | 0.7622 ± 0.0036 | - | - |
| deepseekmoe | openbookqa -> arc_challenge | ce | default | 2 | 0.6421 ± 0.0000 | 0.0952 ± 0.0081 | 0.5048 ± 0.0099 | - | - |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor | lam0.01 | 2 | 0.6171 ± 0.0118 | 0.0800 ± 0.0145 | 0.5053 ± 0.0062 | - | - |
| deepseekmoe | openbookqa -> arc_challenge | switch | lam0.1 | 2 | 0.6388 ± 0.0047 | 0.0826 ± 0.0316 | 0.5005 ± 0.0044 | - | - |
| deepseekmoe | openbookqa -> arc_easy | ce | default | 2 | 0.7070 ± 0.0127 | 0.0872 ± 0.0074 | 0.3914 ± 0.0159 | - | - |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor | lam0.01 | 2 | 0.7120 ± 0.0198 | 0.0737 ± 0.0042 | 0.3939 ± 0.0174 | - | - |
| deepseekmoe | openbookqa -> arc_easy | switch | lam0.1 | 2 | 0.6950 ± 0.0099 | 0.0833 ± 0.0298 | 0.4038 ± 0.0206 | - | - |
| deepseekmoe | race_high -> race_high | ce | default | 2 | 0.7670 ± 0.0014 | 0.0554 ± 0.0124 | 0.3483 ± 0.0056 | - | - |
| deepseekmoe | race_high -> race_high | dipen_anchor | lam0.01 | 2 | 0.7470 ± 0.0042 | 0.0411 ± 0.0056 | 0.3498 ± 0.0071 | - | - |
| deepseekmoe | race_high -> race_high | switch | lam0.01 | 2 | 0.7570 ± 0.0240 | 0.0514 ± 0.0167 | 0.3510 ± 0.0208 | - | - |
| deepseekmoe | race_high -> race_middle | ce | default | 2 | 0.7760 ± 0.0057 | 0.0393 ± 0.0057 | 0.3225 ± 0.0013 | - | - |
| deepseekmoe | race_high -> race_middle | dipen_anchor | lam0.01 | 2 | 0.7860 ± 0.0028 | 0.0460 ± 0.0033 | 0.3166 ± 0.0057 | - | - |
| deepseekmoe | race_high -> race_middle | switch | lam0.01 | 2 | 0.7730 ± 0.0156 | 0.0387 ± 0.0091 | 0.3212 ± 0.0109 | - | - |
| deepseekmoe | race_middle -> race_high | ce | default | 2 | 0.7620 ± 0.0000 | 0.0384 ± 0.0012 | 0.3466 ± 0.0001 | - | - |
| deepseekmoe | race_middle -> race_high | dipen_anchor | lam0.01 | 2 | 0.7650 ± 0.0240 | 0.0488 ± 0.0050 | 0.3410 ± 0.0145 | - | - |
| deepseekmoe | race_middle -> race_high | switch | lam0.01 | 2 | 0.7630 ± 0.0042 | 0.0503 ± 0.0178 | 0.3439 ± 0.0083 | - | - |
| deepseekmoe | race_middle -> race_middle | ce | default | 2 | 0.8010 ± 0.0042 | 0.0496 ± 0.0034 | 0.2873 ± 0.0031 | - | - |
| deepseekmoe | race_middle -> race_middle | dipen_anchor | lam0.01 | 2 | 0.7960 ± 0.0000 | 0.0460 ± 0.0028 | 0.2953 ± 0.0034 | - | - |
| deepseekmoe | race_middle -> race_middle | switch | lam0.01 | 2 | 0.8030 ± 0.0099 | 0.0422 ± 0.0130 | 0.2872 ± 0.0058 | - | - |
| qwen | arc_challenge -> arc_challenge | ce | default | 3 | 0.7971 ± 0.0051 | 0.0597 ± 0.0067 | 0.2778 ± 0.0058 | - | - |
| qwen | arc_challenge -> arc_challenge | dipen_anchor | lam0.01 | 3 | 0.8027 ± 0.0134 | 0.0492 ± 0.0102 | 0.2740 ± 0.0115 | - | - |
| qwen | arc_challenge -> arc_challenge | switch | lam0.1 | 3 | 0.7993 ± 0.0067 | 0.0529 ± 0.0108 | 0.2791 ± 0.0057 | - | - |
| qwen | arc_challenge -> arc_easy | base | - | 1 | 0.8980 | 0.0704 | 0.1755 | - | - |
| qwen | arc_challenge -> arc_easy | ce | default | 3 | 0.9060 ± 0.0020 | 0.0351 ± 0.0054 | 0.1418 ± 0.0014 | - | - |
| qwen | arc_challenge -> arc_easy | dipen_anchor | lam0.01 | 3 | 0.9053 ± 0.0012 | 0.0396 ± 0.0069 | 0.1405 ± 0.0017 | - | - |
| qwen | arc_challenge -> arc_easy | switch | lam0.1 | 3 | 0.9080 ± 0.0035 | 0.0380 ± 0.0063 | 0.1409 ± 0.0021 | - | - |
| qwen | arc_easy -> arc_challenge | base | - | 1 | 0.7525 | 0.1826 | 0.4136 | - | - |
| qwen | arc_easy -> arc_challenge | ce | default | 3 | 0.8216 ± 0.0019 | 0.0696 ± 0.0118 | 0.2693 ± 0.0094 | - | - |
| qwen | arc_easy -> arc_challenge | dipen_anchor | lam0.001 | 3 | 0.8194 ± 0.0121 | 0.0632 ± 0.0026 | 0.2680 ± 0.0124 | - | - |
| qwen | arc_easy -> arc_challenge | switch | lam0.1 | 3 | 0.8294 ± 0.0116 | 0.0625 ± 0.0095 | 0.2628 ± 0.0141 | - | - |
| qwen | arc_easy -> arc_easy | ce | default | 3 | 0.9153 ± 0.0076 | 0.0317 ± 0.0031 | 0.1244 ± 0.0040 | - | - |
| qwen | arc_easy -> arc_easy | dipen_anchor | lam0.001 | 3 | 0.9227 ± 0.0076 | 0.0335 ± 0.0045 | 0.1233 ± 0.0046 | - | - |
| qwen | arc_easy -> arc_easy | switch | lam0.1 | 3 | 0.9207 ± 0.0081 | 0.0291 ± 0.0093 | 0.1218 ± 0.0033 | - | - |
| qwen | boolq -> race_high | ce | default | 4 | 0.8160 ± 0.0078 | 0.0713 ± 0.0170 | 0.2525 ± 0.0060 | - | - |
| qwen | boolq -> race_high | dipen_anchor | lam0.001 | 3 | 0.8213 ± 0.0099 | 0.0733 ± 0.0065 | 0.2567 ± 0.0026 | - | - |
| qwen | boolq -> race_high | switch | lam0.1 | 3 | 0.8240 ± 0.0000 | 0.0636 ± 0.0088 | 0.2510 ± 0.0068 | - | - |
| qwen | boolq -> race_middle | ce | default | 4 | 0.8595 ± 0.0085 | 0.0703 ± 0.0082 | 0.2119 ± 0.0079 | - | - |
| qwen | boolq -> race_middle | dipen_anchor | lam0.001 | 3 | 0.8693 ± 0.0064 | 0.0691 ± 0.0032 | 0.2126 ± 0.0055 | - | - |
| qwen | boolq -> race_middle | switch | lam0.1 | 3 | 0.8667 ± 0.0042 | 0.0690 ± 0.0081 | 0.2107 ± 0.0091 | - | - |
| qwen | math -> gsm8k | ce | default | 4 | 0.6420 ± 0.0402 | 0.2866 ± 0.0369 | 0.2995 ± 0.0286 | - | - |
| qwen | math -> gsm8k | dipen_anchor | lam0.001 | 4 | 0.6365 ± 0.0440 | 0.2896 ± 0.0436 | 0.3042 ± 0.0338 | - | - |
| qwen | math -> gsm8k | switch | lam0.001 | 4 | 0.6380 ± 0.0561 | 0.2870 ± 0.0524 | 0.3003 ± 0.0447 | - | - |
| qwen | openbookqa -> arc_challenge | base | - | 1 | 0.7525 | 0.1826 | 0.4136 | - | - |
| qwen | openbookqa -> arc_challenge | ce | default | 3 | 0.7971 ± 0.0070 | 0.0809 ± 0.0053 | 0.3022 ± 0.0091 | - | - |
| qwen | openbookqa -> arc_challenge | dipen_anchor | lam0.01 | 3 | 0.7860 ± 0.0121 | 0.0886 ± 0.0080 | 0.3075 ± 0.0079 | - | - |
| qwen | openbookqa -> arc_challenge | switch | lam0.01 | 3 | 0.7938 ± 0.0108 | 0.0745 ± 0.0098 | 0.3028 ± 0.0080 | - | - |
| qwen | openbookqa -> arc_easy | base | - | 1 | 0.8980 | 0.0704 | 0.1755 | - | - |
| qwen | openbookqa -> arc_easy | ce | default | 3 | 0.8720 ± 0.0069 | 0.0423 ± 0.0042 | 0.1838 ± 0.0107 | - | - |
| qwen | openbookqa -> arc_easy | dipen_anchor | lam0.01 | 3 | 0.8733 ± 0.0070 | 0.0351 ± 0.0064 | 0.1874 ± 0.0077 | - | - |
| qwen | openbookqa -> arc_easy | switch | lam0.01 | 3 | 0.8713 ± 0.0031 | 0.0329 ± 0.0042 | 0.1849 ± 0.0077 | - | - |
| qwen | race_high -> race_high | ce | default | 3 | 0.8600 ± 0.0100 | 0.0343 ± 0.0038 | 0.2006 ± 0.0126 | - | - |
| qwen | race_high -> race_high | dipen_anchor | lam0.1 | 3 | 0.8580 ± 0.0053 | 0.0316 ± 0.0033 | 0.2050 ± 0.0105 | - | - |
| qwen | race_high -> race_high | switch | lam0.001 | 3 | 0.8587 ± 0.0081 | 0.0337 ± 0.0108 | 0.2030 ± 0.0108 | - | - |
| qwen | race_high -> race_middle | ce | default | 3 | 0.8680 ± 0.0020 | 0.0296 ± 0.0066 | 0.1912 ± 0.0070 | - | - |
| qwen | race_high -> race_middle | dipen_anchor | lam0.1 | 3 | 0.8653 ± 0.0042 | 0.0334 ± 0.0044 | 0.1933 ± 0.0068 | - | - |
| qwen | race_high -> race_middle | switch | lam0.001 | 3 | 0.8653 ± 0.0050 | 0.0320 ± 0.0066 | 0.1920 ± 0.0046 | - | - |
| qwen | race_middle -> race_high | ce | default | 3 | 0.8413 ± 0.0046 | 0.0296 ± 0.0041 | 0.2189 ± 0.0027 | - | - |
| qwen | race_middle -> race_high | dipen_anchor | lam0.01 | 3 | 0.8400 ± 0.0035 | 0.0348 ± 0.0053 | 0.2203 ± 0.0046 | - | - |
| qwen | race_middle -> race_high | switch | lam0.01 | 3 | 0.8480 ± 0.0020 | 0.0313 ± 0.0053 | 0.2153 ± 0.0038 | - | - |
| qwen | race_middle -> race_middle | ce | default | 3 | 0.8740 ± 0.0087 | 0.0378 ± 0.0030 | 0.1875 ± 0.0038 | - | - |
| qwen | race_middle -> race_middle | dipen_anchor | lam0.01 | 3 | 0.8727 ± 0.0050 | 0.0340 ± 0.0054 | 0.1883 ± 0.0033 | - | - |
| qwen | race_middle -> race_middle | switch | lam0.01 | 3 | 0.8767 ± 0.0114 | 0.0414 ± 0.0092 | 0.1891 ± 0.0076 | - | - |

## test split

| backbone | ft -> eval | method | config | seeds | acc | ECE | Brier | usage CV | entropy |
|---|---|---|---|---|---|---|---|---|---|
| deepseekmoe | arc_challenge -> arc_easy | ce | default | 2 | 0.7578 ± 0.0110 | 0.0563 ± 0.0016 | 0.3489 ± 0.0150 | 0.370 | 0.834 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor | lam0.001 | 2 | 0.7572 ± 0.0048 | 0.0520 ± 0.0091 | 0.3484 ± 0.0156 | 0.369 | 0.834 |
| deepseekmoe | arc_challenge -> arc_easy | switch | lam0.1 | 2 | 0.7546 ± 0.0071 | 0.0599 ± 0.0115 | 0.3531 ± 0.0085 | 0.345 | 0.839 |
| deepseekmoe | arc_easy -> arc_challenge | ce | default | 2 | 0.5845 ± 0.0121 | 0.1172 ± 0.0043 | 0.5490 ± 0.0035 | 0.338 | 0.839 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor | lam0.01 | 2 | 0.5811 ± 0.0109 | 0.1153 ± 0.0120 | 0.5526 ± 0.0060 | 0.359 | 0.834 |
| deepseekmoe | arc_easy -> arc_challenge | switch | lam0.1 | 2 | 0.5904 ± 0.0036 | 0.1236 ± 0.0152 | 0.5417 ± 0.0020 | 0.292 | 0.848 |
| deepseekmoe | boolq -> race_high | ce | default | 1 | 0.4122 | 0.0516 | 0.7041 | 0.169 | 0.851 |
| deepseekmoe | boolq -> race_high | dipen_anchor | lam0.001 | 1 | 0.4228 | 0.0420 | 0.6965 | 0.168 | 0.851 |
| deepseekmoe | boolq -> race_high | switch | lam0.1 | 1 | 0.4211 | 0.0400 | 0.6974 | 0.171 | 0.852 |
| deepseekmoe | boolq -> race_middle | ce | default | 2 | 0.4387 ± 0.0000 | 0.0618 ± 0.0094 | 0.6806 ± 0.0081 | 0.206 | 0.853 |
| deepseekmoe | boolq -> race_middle | dipen_anchor | lam0.001 | 2 | 0.4471 ± 0.0059 | 0.0521 ± 0.0005 | 0.6737 ± 0.0034 | 0.206 | 0.853 |
| deepseekmoe | boolq -> race_middle | switch | lam0.1 | 2 | 0.4387 ± 0.0079 | 0.0567 ± 0.0163 | 0.6772 ± 0.0054 | 0.209 | 0.853 |
| deepseekmoe | math -> gsm8k | ce | default | 2 | 0.0705 ± 0.0032 | 0.8409 ± 0.0059 | 0.7717 ± 0.0077 | 0.412 | 0.836 |
| deepseekmoe | math -> gsm8k | dipen_anchor | lam0.001 | 2 | 0.0697 ± 0.0107 | 0.8415 ± 0.0093 | 0.7720 ± 0.0072 | 0.413 | 0.835 |
| deepseekmoe | math -> gsm8k | switch | lam0.001 | 2 | 0.0690 ± 0.0032 | 0.8428 ± 0.0053 | 0.7736 ± 0.0062 | 0.412 | 0.836 |
| deepseekmoe | openbookqa -> arc_challenge | ce | default | 2 | 0.5981 ± 0.0024 | 0.0944 ± 0.0048 | 0.5333 ± 0.0023 | 0.335 | 0.843 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor | lam0.01 | 2 | 0.6024 ± 0.0024 | 0.0754 ± 0.0096 | 0.5295 ± 0.0018 | 0.353 | 0.837 |
| deepseekmoe | openbookqa -> arc_challenge | switch | lam0.1 | 2 | 0.5922 ± 0.0157 | 0.0958 ± 0.0328 | 0.5392 ± 0.0099 | 0.283 | 0.853 |
| deepseekmoe | openbookqa -> arc_easy | ce | default | 2 | 0.7416 ± 0.0161 | 0.0441 ± 0.0073 | 0.3644 ± 0.0174 | 0.362 | 0.840 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor | lam0.01 | 2 | 0.7403 ± 0.0185 | 0.0375 ± 0.0004 | 0.3677 ± 0.0152 | 0.386 | 0.833 |
| deepseekmoe | openbookqa -> arc_easy | switch | lam0.1 | 2 | 0.7311 ± 0.0101 | 0.0503 ± 0.0209 | 0.3782 ± 0.0179 | 0.302 | 0.851 |
| deepseekmoe | race_high -> race_middle | ce | default | 2 | 0.7911 ± 0.0098 | 0.0286 ± 0.0012 | 0.3120 ± 0.0130 | 0.198 | 0.855 |
| deepseekmoe | race_high -> race_middle | dipen_anchor | lam0.01 | 2 | 0.7974 ± 0.0030 | 0.0339 ± 0.0062 | 0.3057 ± 0.0028 | 0.196 | 0.853 |
| deepseekmoe | race_high -> race_middle | switch | lam0.01 | 2 | 0.7880 ± 0.0025 | 0.0311 ± 0.0088 | 0.3101 ± 0.0060 | 0.197 | 0.855 |
| deepseekmoe | race_middle -> race_high | ce | default | 1 | 0.7318 | 0.0407 | 0.3855 | 0.165 | 0.853 |
| deepseekmoe | race_middle -> race_high | dipen_anchor | lam0.01 | 1 | 0.7358 | 0.0244 | 0.3808 | 0.161 | 0.851 |
| deepseekmoe | race_middle -> race_high | switch | lam0.01 | 1 | 0.7330 | 0.0367 | 0.3869 | 0.166 | 0.853 |
| qwen | arc_challenge -> arc_easy | base | - | 1 | 0.8851 | 0.0710 | 0.1883 | 0.236 | 0.841 |
| qwen | arc_challenge -> arc_easy | ce | default | 3 | 0.8991 ± 0.0014 | 0.0194 ± 0.0068 | 0.1467 ± 0.0034 | 0.231 | 0.855 |
| qwen | arc_challenge -> arc_easy | dipen_anchor | lam0.01 | 3 | 0.9019 ± 0.0051 | 0.0215 ± 0.0007 | 0.1452 ± 0.0059 | 0.232 | 0.851 |
| qwen | arc_challenge -> arc_easy | switch | lam0.1 | 3 | 0.9003 ± 0.0036 | 0.0182 ± 0.0054 | 0.1466 ± 0.0040 | 0.226 | 0.859 |
| qwen | arc_easy -> arc_challenge | base | - | 1 | 0.7389 | 0.1772 | 0.4285 | 0.223 | 0.842 |
| qwen | arc_easy -> arc_challenge | ce | default | 3 | 0.7736 ± 0.0081 | 0.0851 ± 0.0016 | 0.3218 ± 0.0035 | 0.229 | 0.855 |
| qwen | arc_easy -> arc_challenge | dipen_anchor | lam0.001 | 3 | 0.7765 ± 0.0045 | 0.0835 ± 0.0085 | 0.3204 ± 0.0035 | 0.228 | 0.854 |
| qwen | arc_easy -> arc_challenge | switch | lam0.1 | 3 | 0.7728 ± 0.0083 | 0.0840 ± 0.0083 | 0.3226 ± 0.0045 | 0.222 | 0.865 |
| qwen | boolq -> race_high | ce | default | 3 | 0.8160 ± 0.0047 | 0.0656 ± 0.0117 | 0.2727 ± 0.0073 | 0.197 | 0.857 |
| qwen | boolq -> race_high | dipen_anchor | lam0.001 | 3 | 0.8176 ± 0.0043 | 0.0672 ± 0.0055 | 0.2735 ± 0.0044 | 0.195 | 0.856 |
| qwen | boolq -> race_high | switch | lam0.1 | 3 | 0.8188 ± 0.0030 | 0.0647 ± 0.0089 | 0.2711 ± 0.0055 | 0.198 | 0.857 |
| qwen | boolq -> race_middle | ce | default | 4 | 0.8416 ± 0.0035 | 0.0787 ± 0.0080 | 0.2322 ± 0.0072 | 0.193 | 0.851 |
| qwen | boolq -> race_middle | dipen_anchor | lam0.001 | 3 | 0.8429 ± 0.0014 | 0.0791 ± 0.0059 | 0.2340 ± 0.0050 | 0.192 | 0.851 |
| qwen | boolq -> race_middle | switch | lam0.1 | 3 | 0.8447 ± 0.0007 | 0.0764 ± 0.0066 | 0.2310 ± 0.0065 | 0.194 | 0.853 |
| qwen | math -> gsm8k | ce | default | 4 | 0.4420 ± 0.0532 | 0.4750 ± 0.0457 | 0.4650 ± 0.0366 | 0.250 | 0.807 |
| qwen | math -> gsm8k | dipen_anchor | lam0.001 | 3 | 0.4258 ± 0.0546 | 0.4873 ± 0.0495 | 0.4741 ± 0.0383 | 0.249 | 0.807 |
| qwen | math -> gsm8k | switch | lam0.001 | 4 | 0.4403 ± 0.0438 | 0.4765 ± 0.0389 | 0.4644 ± 0.0309 | 0.250 | 0.806 |
| qwen | openbookqa -> arc_challenge | base | - | 1 | 0.7389 | 0.1772 | 0.4285 | 0.223 | 0.842 |
| qwen | openbookqa -> arc_challenge | ce | default | 3 | 0.7767 ± 0.0113 | 0.0669 ± 0.0062 | 0.3100 ± 0.0027 | 0.230 | 0.861 |
| qwen | openbookqa -> arc_challenge | dipen_anchor | lam0.01 | 3 | 0.7770 ± 0.0042 | 0.0701 ± 0.0011 | 0.3122 ± 0.0043 | 0.228 | 0.855 |
| qwen | openbookqa -> arc_challenge | switch | lam0.01 | 3 | 0.7804 ± 0.0040 | 0.0630 ± 0.0101 | 0.3109 ± 0.0029 | 0.229 | 0.862 |
| qwen | openbookqa -> arc_easy | base | - | 1 | 0.8851 | 0.0710 | 0.1883 | 0.236 | 0.841 |
| qwen | openbookqa -> arc_easy | ce | default | 3 | 0.8758 ± 0.0051 | 0.0279 ± 0.0118 | 0.1808 ± 0.0086 | 0.240 | 0.859 |
| qwen | openbookqa -> arc_easy | dipen_anchor | lam0.01 | 3 | 0.8751 ± 0.0053 | 0.0321 ± 0.0036 | 0.1834 ± 0.0068 | 0.240 | 0.853 |
| qwen | openbookqa -> arc_easy | switch | lam0.01 | 3 | 0.8760 ± 0.0034 | 0.0259 ± 0.0069 | 0.1810 ± 0.0069 | 0.238 | 0.860 |
| qwen | race_high -> race_middle | ce | default | 3 | 0.8716 ± 0.0045 | 0.0181 ± 0.0059 | 0.1850 ± 0.0015 | 0.184 | 0.845 |
| qwen | race_high -> race_middle | dipen_anchor | lam0.1 | 3 | 0.8721 ± 0.0035 | 0.0187 ± 0.0013 | 0.1860 ± 0.0015 | 0.184 | 0.838 |
| qwen | race_high -> race_middle | switch | lam0.001 | 3 | 0.8707 ± 0.0020 | 0.0230 ± 0.0036 | 0.1828 ± 0.0003 | 0.182 | 0.844 |
| qwen | race_middle -> race_high | ce | default | 3 | 0.8391 ± 0.0025 | 0.0140 ± 0.0033 | 0.2341 ± 0.0012 | 0.185 | 0.852 |
| qwen | race_middle -> race_high | dipen_anchor | lam0.01 | 3 | 0.8395 ± 0.0009 | 0.0143 ± 0.0046 | 0.2344 ± 0.0003 | 0.177 | 0.846 |
| qwen | race_middle -> race_high | switch | lam0.01 | 3 | 0.8377 ± 0.0019 | 0.0141 ± 0.0036 | 0.2349 ± 0.0015 | 0.189 | 0.854 |

## Paired comparisons (test split, example-level bootstrap over seed means)

| backbone | ft -> eval | comparison | metric | diff | 95% CI | p | p Holm |
|---|---|---|---|---|---|---|---|
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-ce | accuracy | -0.0006 | [-0.0057, +0.0044] | 0.846 | 1.000 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-ce | ece | -0.0043 | [-0.0108, +0.0021] | 0.190 | 1.000 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-ce | brier | -0.0004 | [-0.0024, +0.0017] | 0.722 | 1.000 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-switch | accuracy | +0.0025 | [-0.0032, +0.0082] | 0.390 | 1.000 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-switch | ece | -0.0079 | [-0.0141, -0.0012] | 0.024 | 1.000 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-switch | brier | -0.0046 | [-0.0074, -0.0020] | 0.004 | 0.424 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-ce | accuracy | -0.0034 | [-0.0141, +0.0068] | 0.522 | 1.000 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-ce | ece | -0.0019 | [-0.0135, +0.0120] | 0.870 | 1.000 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-ce | brier | +0.0036 | [-0.0030, +0.0101] | 0.316 | 1.000 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-switch | accuracy | -0.0094 | [-0.0218, +0.0026] | 0.130 | 1.000 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-switch | ece | -0.0083 | [-0.0215, +0.0050] | 0.208 | 1.000 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-switch | brier | +0.0109 | [+0.0015, +0.0195] | 0.026 | 1.000 |
| deepseekmoe | boolq -> race_high | dipen_anchor-ce | accuracy | +0.0106 | [+0.0014, +0.0203] | 0.030 | 1.000 |
| deepseekmoe | boolq -> race_high | dipen_anchor-ce | ece | -0.0095 | [-0.0217, +0.0009] | 0.064 | 1.000 |
| deepseekmoe | boolq -> race_high | dipen_anchor-ce | brier | -0.0076 | [-0.0101, -0.0050] | 0.001 | 0.108 |
| deepseekmoe | boolq -> race_high | dipen_anchor-switch | accuracy | +0.0017 | [-0.0086, +0.0114] | 0.750 | 1.000 |
| deepseekmoe | boolq -> race_high | dipen_anchor-switch | ece | +0.0020 | [-0.0117, +0.0119] | 0.838 | 1.000 |
| deepseekmoe | boolq -> race_high | dipen_anchor-switch | brier | -0.0009 | [-0.0038, +0.0018] | 0.498 | 1.000 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-ce | accuracy | +0.0084 | [-0.0021, +0.0192] | 0.110 | 1.000 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-ce | ece | -0.0097 | [-0.0201, +0.0071] | 0.246 | 1.000 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-ce | brier | -0.0069 | [-0.0100, -0.0038] | 0.001 | 0.108 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-switch | accuracy | +0.0084 | [-0.0014, +0.0178] | 0.102 | 1.000 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-switch | ece | -0.0046 | [-0.0171, +0.0078] | 0.434 | 1.000 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-switch | brier | -0.0035 | [-0.0066, -0.0008] | 0.008 | 0.840 |
| deepseekmoe | math -> gsm8k | dipen_anchor-ce | accuracy | -0.0008 | [-0.0099, +0.0076] | 0.896 | 1.000 |
| deepseekmoe | math -> gsm8k | dipen_anchor-ce | ece | +0.0006 | [-0.0077, +0.0096] | 0.882 | 1.000 |
| deepseekmoe | math -> gsm8k | dipen_anchor-ce | brier | +0.0003 | [-0.0069, +0.0081] | 0.936 | 1.000 |
| deepseekmoe | math -> gsm8k | dipen_anchor-switch | accuracy | +0.0008 | [-0.0091, +0.0102] | 0.970 | 1.000 |
| deepseekmoe | math -> gsm8k | dipen_anchor-switch | ece | -0.0013 | [-0.0106, +0.0082] | 0.820 | 1.000 |
| deepseekmoe | math -> gsm8k | dipen_anchor-switch | brier | -0.0016 | [-0.0096, +0.0061] | 0.740 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-ce | accuracy | +0.0043 | [-0.0090, +0.0175] | 0.540 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-ce | ece | -0.0189 | [-0.0306, -0.0009] | 0.036 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-ce | brier | -0.0038 | [-0.0132, +0.0068] | 0.524 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-switch | accuracy | +0.0102 | [-0.0064, +0.0247] | 0.214 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-switch | ece | -0.0204 | [-0.0321, -0.0013] | 0.034 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-switch | brier | -0.0097 | [-0.0210, +0.0025] | 0.128 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-ce | accuracy | -0.0013 | [-0.0093, +0.0065] | 0.748 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-ce | ece | -0.0066 | [-0.0155, +0.0042] | 0.240 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-ce | brier | +0.0033 | [-0.0035, +0.0096] | 0.286 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-switch | accuracy | +0.0093 | [+0.0011, +0.0181] | 0.026 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-switch | ece | -0.0129 | [-0.0219, -0.0022] | 0.024 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-switch | brier | -0.0105 | [-0.0183, -0.0025] | 0.012 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-ce | accuracy | +0.0063 | [-0.0017, +0.0153] | 0.140 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-ce | ece | +0.0053 | [-0.0091, +0.0168] | 0.512 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-ce | brier | -0.0063 | [-0.0120, -0.0009] | 0.018 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-switch | accuracy | +0.0094 | [+0.0003, +0.0188] | 0.036 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-switch | ece | +0.0027 | [-0.0107, +0.0136] | 0.730 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-switch | brier | -0.0044 | [-0.0108, +0.0013] | 0.156 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-ce | accuracy | +0.0040 | [-0.0049, +0.0123] | 0.390 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-ce | ece | -0.0163 | [-0.0247, -0.0014] | 0.024 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-ce | brier | -0.0048 | [-0.0111, +0.0022] | 0.166 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-switch | accuracy | +0.0029 | [-0.0052, +0.0109] | 0.512 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-switch | ece | -0.0123 | [-0.0223, -0.0022] | 0.022 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-switch | brier | -0.0061 | [-0.0127, +0.0006] | 0.068 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-ce | accuracy | +0.0028 | [-0.0004, +0.0058] | 0.100 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-ce | ece | +0.0021 | [-0.0048, +0.0063] | 0.774 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-ce | brier | -0.0015 | [-0.0030, +0.0000] | 0.058 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-switch | accuracy | +0.0017 | [-0.0017, +0.0052] | 0.350 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-switch | ece | +0.0033 | [-0.0036, +0.0070] | 0.520 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-switch | brier | -0.0015 | [-0.0034, +0.0004] | 0.130 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-ce | accuracy | +0.0028 | [-0.0028, +0.0094] | 0.374 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-ce | ece | -0.0015 | [-0.0080, +0.0070] | 0.908 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-ce | brier | -0.0013 | [-0.0049, +0.0024] | 0.474 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-switch | accuracy | +0.0037 | [-0.0034, +0.0100] | 0.286 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-switch | ece | -0.0004 | [-0.0084, +0.0077] | 0.830 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-switch | brier | -0.0022 | [-0.0073, +0.0034] | 0.450 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-ce | accuracy | +0.0016 | [-0.0019, +0.0048] | 0.362 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-ce | ece | +0.0016 | [-0.0014, +0.0055] | 0.298 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-ce | brier | +0.0008 | [-0.0015, +0.0031] | 0.432 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-switch | accuracy | -0.0012 | [-0.0046, +0.0018] | 0.464 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-switch | ece | +0.0026 | [-0.0006, +0.0060] | 0.126 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-switch | brier | +0.0024 | [+0.0005, +0.0047] | 0.018 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-ce | accuracy | +0.0021 | [-0.0021, +0.0065] | 0.336 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-ce | ece | +0.0002 | [-0.0042, +0.0046] | 0.844 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-ce | brier | +0.0010 | [-0.0018, +0.0039] | 0.528 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-switch | accuracy | -0.0019 | [-0.0063, +0.0021] | 0.360 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-switch | ece | +0.0027 | [-0.0025, +0.0061] | 0.394 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-switch | brier | +0.0030 | [-0.0000, +0.0060] | 0.054 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-ce | accuracy | -0.0162 | [-0.0303, -0.0023] | 0.028 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-ce | ece | +0.0064 | [-0.0068, +0.0213] | 0.366 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-ce | brier | +0.0049 | [-0.0074, +0.0169] | 0.440 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-switch | accuracy | -0.0094 | [-0.0240, +0.0045] | 0.190 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-switch | ece | +0.0032 | [-0.0104, +0.0179] | 0.616 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-switch | brier | +0.0039 | [-0.0074, +0.0160] | 0.506 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-ce | accuracy | +0.0003 | [-0.0063, +0.0071] | 0.960 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-ce | ece | +0.0032 | [-0.0032, +0.0122] | 0.228 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-ce | brier | +0.0021 | [-0.0031, +0.0072] | 0.382 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-switch | accuracy | -0.0034 | [-0.0097, +0.0023] | 0.244 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-switch | ece | +0.0070 | [-0.0003, +0.0145] | 0.052 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-switch | brier | +0.0013 | [-0.0032, +0.0056] | 0.584 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-ce | accuracy | -0.0007 | [-0.0048, +0.0031] | 0.740 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-ce | ece | +0.0042 | [-0.0024, +0.0074] | 0.266 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-ce | brier | +0.0026 | [-0.0004, +0.0053] | 0.086 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-switch | accuracy | -0.0008 | [-0.0046, +0.0025] | 0.634 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-switch | ece | +0.0063 | [+0.0003, +0.0102] | 0.038 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-switch | brier | +0.0024 | [-0.0001, +0.0053] | 0.064 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-ce | accuracy | +0.0005 | [-0.0042, +0.0051] | 0.872 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-ce | ece | +0.0005 | [-0.0079, +0.0074] | 0.982 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-ce | brier | +0.0010 | [-0.0022, +0.0043] | 0.532 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-switch | accuracy | +0.0014 | [-0.0033, +0.0065] | 0.574 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-switch | ece | -0.0043 | [-0.0106, +0.0055] | 0.526 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-switch | brier | +0.0032 | [-0.0001, +0.0065] | 0.060 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-ce | accuracy | +0.0005 | [-0.0021, +0.0032] | 0.778 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-ce | ece | +0.0002 | [-0.0046, +0.0068] | 0.688 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-ce | brier | +0.0002 | [-0.0014, +0.0018] | 0.782 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-switch | accuracy | +0.0018 | [-0.0012, +0.0049] | 0.216 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-switch | ece | +0.0002 | [-0.0043, +0.0068] | 0.620 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-switch | brier | -0.0005 | [-0.0021, +0.0012] | 0.550 | 1.000 |
