# final analysis (selected configs)

## val split

| backbone | ft -> eval | method | config | seeds | acc | ECE | Brier | usage CV | entropy |
|---|---|---|---|---|---|---|---|---|---|
| deepseekmoe | arc_challenge -> arc_challenge | dipen_anchor | lam0.001 | 5 | 0.5692 ± 0.0179 | 0.0777 ± 0.0238 | 0.5724 ± 0.0196 | - | - |
| deepseekmoe | arc_challenge -> arc_challenge | switch | lam0.1 | 5 | 0.5565 ± 0.0218 | 0.0846 ± 0.0146 | 0.5633 ± 0.0259 | - | - |
| deepseekmoe | arc_challenge -> arc_easy | base | - | 1 | 0.4760 | 0.0692 | 0.6341 | - | - |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor | lam0.001 | 5 | 0.7560 ± 0.0081 | 0.0524 ± 0.0097 | 0.3555 ± 0.0113 | - | - |
| deepseekmoe | arc_challenge -> arc_easy | switch | lam0.1 | 5 | 0.7612 ± 0.0120 | 0.0553 ± 0.0069 | 0.3493 ± 0.0081 | - | - |
| deepseekmoe | arc_easy -> arc_challenge | base | - | 1 | 0.3144 | 0.1236 | 0.7399 | - | - |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor | lam0.01 | 5 | 0.6174 ± 0.0117 | 0.0866 ± 0.0154 | 0.5162 ± 0.0165 | - | - |
| deepseekmoe | arc_easy -> arc_challenge | switch | lam0.1 | 5 | 0.6308 ± 0.0203 | 0.1011 ± 0.0154 | 0.4952 ± 0.0179 | - | - |
| deepseekmoe | arc_easy -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.8236 ± 0.0038 | 0.0465 ± 0.0037 | 0.2665 ± 0.0039 | - | - |
| deepseekmoe | arc_easy -> arc_easy | switch | lam0.1 | 5 | 0.8180 ± 0.0068 | 0.0454 ± 0.0079 | 0.2630 ± 0.0081 | - | - |
| deepseekmoe | boolq -> race_high | base | - | 1 | 0.3220 | 0.0336 | 0.7401 | - | - |
| deepseekmoe | boolq -> race_high | dipen_anchor | lam0.001 | 5 | 0.3832 ± 0.0129 | 0.0965 ± 0.0100 | 0.7301 ± 0.0083 | - | - |
| deepseekmoe | boolq -> race_high | switch | lam0.1 | 5 | 0.3780 ± 0.0120 | 0.0997 ± 0.0086 | 0.7313 ± 0.0042 | - | - |
| deepseekmoe | boolq -> race_middle | base | - | 1 | 0.3300 | 0.0520 | 0.7260 | - | - |
| deepseekmoe | boolq -> race_middle | dipen_anchor | lam0.001 | 5 | 0.4236 ± 0.0254 | 0.0852 ± 0.0149 | 0.7035 ± 0.0147 | - | - |
| deepseekmoe | boolq -> race_middle | switch | lam0.1 | 5 | 0.4220 ± 0.0164 | 0.0845 ± 0.0118 | 0.7063 ± 0.0095 | - | - |
| deepseekmoe | math -> gsm8k | base | - | 1 | 0.0360 | 0.8392 | 0.7457 | - | - |
| deepseekmoe | math -> gsm8k | dipen_anchor | lam0.001 | 5 | 0.0732 ± 0.0061 | 0.8385 ± 0.0077 | 0.7692 ± 0.0084 | - | - |
| deepseekmoe | math -> gsm8k | switch | lam0.001 | 5 | 0.0732 ± 0.0101 | 0.8374 ± 0.0092 | 0.7670 ± 0.0069 | - | - |
| deepseekmoe | openbookqa -> arc_challenge | base | - | 1 | 0.3144 | 0.1236 | 0.7399 | - | - |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor | lam0.01 | 5 | 0.6060 ± 0.0156 | 0.0880 ± 0.0128 | 0.5129 ± 0.0122 | - | - |
| deepseekmoe | openbookqa -> arc_challenge | switch | lam0.1 | 5 | 0.6421 ± 0.0071 | 0.0734 ± 0.0179 | 0.4909 ± 0.0116 | - | - |
| deepseekmoe | openbookqa -> arc_easy | base | - | 1 | 0.4760 | 0.0692 | 0.6341 | - | - |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.7116 ± 0.0185 | 0.0727 ± 0.0125 | 0.3985 ± 0.0119 | - | - |
| deepseekmoe | openbookqa -> arc_easy | switch | lam0.1 | 5 | 0.7092 ± 0.0176 | 0.0689 ± 0.0205 | 0.3935 ± 0.0213 | - | - |
| deepseekmoe | race_high -> race_high | dipen_anchor | lam0.01 | 5 | 0.7468 ± 0.0102 | 0.0466 ± 0.0069 | 0.3567 ± 0.0140 | - | - |
| deepseekmoe | race_high -> race_high | switch | lam0.01 | 5 | 0.7540 ± 0.0142 | 0.0492 ± 0.0095 | 0.3517 ± 0.0123 | - | - |
| deepseekmoe | race_high -> race_middle | base | - | 1 | 0.3300 | 0.0520 | 0.7260 | - | - |
| deepseekmoe | race_high -> race_middle | dipen_anchor | lam0.01 | 5 | 0.7676 ± 0.0224 | 0.0487 ± 0.0088 | 0.3306 ± 0.0182 | - | - |
| deepseekmoe | race_high -> race_middle | switch | lam0.01 | 5 | 0.7720 ± 0.0097 | 0.0464 ± 0.0106 | 0.3269 ± 0.0116 | - | - |
| deepseekmoe | race_middle -> race_high | base | - | 1 | 0.3220 | 0.0336 | 0.7401 | - | - |
| deepseekmoe | race_middle -> race_high | dipen_anchor | lam0.01 | 5 | 0.7584 ± 0.0172 | 0.0473 ± 0.0045 | 0.3499 ± 0.0154 | - | - |
| deepseekmoe | race_middle -> race_high | switch | lam0.01 | 5 | 0.7604 ± 0.0112 | 0.0511 ± 0.0126 | 0.3469 ± 0.0086 | - | - |
| deepseekmoe | race_middle -> race_middle | dipen_anchor | lam0.01 | 5 | 0.8060 ± 0.0093 | 0.0420 ± 0.0079 | 0.2889 ± 0.0063 | - | - |
| deepseekmoe | race_middle -> race_middle | switch | lam0.01 | 5 | 0.8072 ± 0.0079 | 0.0425 ± 0.0097 | 0.2887 ± 0.0051 | - | - |
| qwen | arc_challenge -> arc_challenge | dipen_anchor | lam0.01 | 5 | 0.8007 ± 0.0115 | 0.0552 ± 0.0145 | 0.2753 ± 0.0139 | - | - |
| qwen | arc_challenge -> arc_challenge | switch | lam0.1 | 5 | 0.8047 ± 0.0129 | 0.0524 ± 0.0077 | 0.2752 ± 0.0166 | - | - |
| qwen | arc_challenge -> arc_easy | base | - | 1 | 0.8980 | 0.0704 | 0.1755 | - | - |
| qwen | arc_challenge -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.9084 ± 0.0048 | 0.0329 ± 0.0110 | 0.1391 ± 0.0028 | - | - |
| qwen | arc_challenge -> arc_easy | switch | lam0.1 | 5 | 0.9124 ± 0.0074 | 0.0340 ± 0.0098 | 0.1377 ± 0.0051 | - | - |
| qwen | arc_easy -> arc_challenge | base | - | 1 | 0.7525 | 0.1826 | 0.4136 | - | - |
| qwen | arc_easy -> arc_challenge | dipen_anchor | lam0.001 | 5 | 0.8201 ± 0.0087 | 0.0649 ± 0.0035 | 0.2711 ± 0.0099 | - | - |
| qwen | arc_easy -> arc_challenge | switch | lam0.1 | 5 | 0.8261 ± 0.0100 | 0.0654 ± 0.0156 | 0.2660 ± 0.0110 | - | - |
| qwen | arc_easy -> arc_easy | dipen_anchor | lam0.001 | 5 | 0.9224 ± 0.0055 | 0.0343 ± 0.0055 | 0.1261 ± 0.0051 | - | - |
| qwen | arc_easy -> arc_easy | switch | lam0.1 | 5 | 0.9200 ± 0.0058 | 0.0347 ± 0.0103 | 0.1246 ± 0.0046 | - | - |
| qwen | boolq -> race_high | base | - | 1 | 0.7860 | 0.0720 | 0.3174 | - | - |
| qwen | boolq -> race_high | dipen_anchor | lam0.001 | 5 | 0.8196 ± 0.0074 | 0.0696 ± 0.0074 | 0.2555 ± 0.0038 | - | - |
| qwen | boolq -> race_high | switch | lam0.1 | 5 | 0.8196 ± 0.0070 | 0.0660 ± 0.0129 | 0.2532 ± 0.0060 | - | - |
| qwen | boolq -> race_middle | base | - | 1 | 0.8200 | 0.0769 | 0.2666 | - | - |
| qwen | boolq -> race_middle | dipen_anchor | lam0.001 | 5 | 0.8668 ± 0.0061 | 0.0684 ± 0.0032 | 0.2115 ± 0.0043 | - | - |
| qwen | boolq -> race_middle | switch | lam0.1 | 5 | 0.8672 ± 0.0033 | 0.0666 ± 0.0068 | 0.2099 ± 0.0067 | - | - |
| qwen | math -> gsm8k | base | - | 1 | 0.3160 | 0.5222 | 0.5130 | - | - |
| qwen | math -> gsm8k | dipen_anchor | lam0.001 | 5 | 0.6340 ± 0.0385 | 0.2905 ± 0.0378 | 0.3045 ± 0.0293 | - | - |
| qwen | math -> gsm8k | switch | lam0.001 | 5 | 0.6380 ± 0.0486 | 0.2871 ± 0.0454 | 0.3007 ± 0.0387 | - | - |
| qwen | openbookqa -> arc_challenge | base | - | 1 | 0.7525 | 0.1826 | 0.4136 | - | - |
| qwen | openbookqa -> arc_challenge | dipen_anchor | lam0.01 | 5 | 0.7839 ± 0.0139 | 0.0857 ± 0.0092 | 0.3083 ± 0.0147 | - | - |
| qwen | openbookqa -> arc_challenge | switch | lam0.01 | 5 | 0.7873 ± 0.0122 | 0.0795 ± 0.0101 | 0.3065 ± 0.0078 | - | - |
| qwen | openbookqa -> arc_easy | base | - | 1 | 0.8980 | 0.0704 | 0.1755 | - | - |
| qwen | openbookqa -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.8748 ± 0.0054 | 0.0351 ± 0.0077 | 0.1848 ± 0.0065 | - | - |
| qwen | openbookqa -> arc_easy | switch | lam0.01 | 5 | 0.8772 ± 0.0084 | 0.0357 ± 0.0055 | 0.1799 ± 0.0098 | - | - |
| qwen | race_high -> race_high | dipen_anchor | lam0.1 | 5 | 0.8568 ± 0.0046 | 0.0354 ± 0.0086 | 0.2037 ± 0.0077 | - | - |
| qwen | race_high -> race_high | switch | lam0.001 | 5 | 0.8612 ± 0.0067 | 0.0352 ± 0.0086 | 0.2000 ± 0.0099 | - | - |
| qwen | race_high -> race_middle | base | - | 1 | 0.8200 | 0.0769 | 0.2666 | - | - |
| qwen | race_high -> race_middle | dipen_anchor | lam0.1 | 5 | 0.8652 ± 0.0036 | 0.0397 ± 0.0099 | 0.1972 ± 0.0075 | - | - |
| qwen | race_high -> race_middle | switch | lam0.001 | 5 | 0.8652 ± 0.0041 | 0.0382 ± 0.0097 | 0.1958 ± 0.0063 | - | - |
| qwen | race_middle -> race_high | base | - | 1 | 0.7860 | 0.0720 | 0.3174 | - | - |
| qwen | race_middle -> race_high | dipen_anchor | lam0.01 | 5 | 0.8436 ± 0.0059 | 0.0337 ± 0.0040 | 0.2171 ± 0.0069 | - | - |
| qwen | race_middle -> race_high | switch | lam0.01 | 5 | 0.8472 ± 0.0023 | 0.0338 ± 0.0088 | 0.2155 ± 0.0046 | - | - |
| qwen | race_middle -> race_middle | dipen_anchor | lam0.01 | 5 | 0.8768 ± 0.0076 | 0.0343 ± 0.0057 | 0.1861 ± 0.0046 | - | - |
| qwen | race_middle -> race_middle | switch | lam0.01 | 5 | 0.8784 ± 0.0086 | 0.0386 ± 0.0089 | 0.1865 ± 0.0071 | - | - |

## test split

| backbone | ft -> eval | method | config | seeds | acc | ECE | Brier | usage CV | entropy |
|---|---|---|---|---|---|---|---|---|---|
| deepseekmoe | arc_challenge -> arc_easy | base | - | 1 | 0.4651 | 0.0496 | 0.6374 | 0.409 | 0.826 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor | lam0.001 | 5 | 0.7549 ± 0.0081 | 0.0547 ± 0.0070 | 0.3535 ± 0.0135 | 0.372 | 0.834 |
| deepseekmoe | arc_challenge -> arc_easy | switch | lam0.1 | 5 | 0.7606 ± 0.0068 | 0.0604 ± 0.0065 | 0.3479 ± 0.0066 | 0.342 | 0.840 |
| deepseekmoe | arc_easy -> arc_challenge | base | - | 1 | 0.3609 | 0.0604 | 0.7260 | 0.372 | 0.830 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor | lam0.01 | 5 | 0.5898 ± 0.0111 | 0.1213 ± 0.0086 | 0.5515 ± 0.0075 | 0.359 | 0.834 |
| deepseekmoe | arc_easy -> arc_challenge | switch | lam0.1 | 5 | 0.6014 ± 0.0145 | 0.1261 ± 0.0097 | 0.5397 ± 0.0095 | 0.288 | 0.849 |
| deepseekmoe | boolq -> race_high | base | - | 1 | 0.3342 | 0.0245 | 0.7272 | 0.163 | 0.848 |
| deepseekmoe | boolq -> race_high | dipen_anchor | lam0.001 | 5 | 0.4280 ± 0.0133 | 0.0498 ± 0.0137 | 0.6926 ± 0.0114 | 0.168 | 0.851 |
| deepseekmoe | boolq -> race_high | switch | lam0.1 | 5 | 0.4224 ± 0.0135 | 0.0516 ± 0.0112 | 0.6944 ± 0.0085 | 0.170 | 0.852 |
| deepseekmoe | boolq -> race_middle | base | - | 1 | 0.3586 | 0.0183 | 0.7252 | 0.206 | 0.849 |
| deepseekmoe | boolq -> race_middle | dipen_anchor | lam0.001 | 5 | 0.4428 ± 0.0174 | 0.0636 ± 0.0190 | 0.6738 ± 0.0120 | 0.206 | 0.853 |
| deepseekmoe | boolq -> race_middle | switch | lam0.1 | 5 | 0.4398 ± 0.0068 | 0.0660 ± 0.0177 | 0.6779 ± 0.0069 | 0.208 | 0.854 |
| deepseekmoe | math -> gsm8k | base | - | 1 | 0.0311 | 0.8438 | 0.7496 | 0.418 | 0.830 |
| deepseekmoe | math -> gsm8k | dipen_anchor | lam0.001 | 5 | 0.0667 ± 0.0073 | 0.8439 ± 0.0056 | 0.7735 ± 0.0046 | 0.414 | 0.835 |
| deepseekmoe | math -> gsm8k | switch | lam0.001 | 5 | 0.0699 ± 0.0038 | 0.8413 ± 0.0037 | 0.7718 ± 0.0048 | 0.413 | 0.836 |
| deepseekmoe | openbookqa -> arc_challenge | base | - | 1 | 0.3609 | 0.0604 | 0.7260 | 0.372 | 0.830 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor | lam0.01 | 5 | 0.6014 ± 0.0103 | 0.0806 ± 0.0106 | 0.5302 ± 0.0072 | 0.353 | 0.837 |
| deepseekmoe | openbookqa -> arc_challenge | switch | lam0.1 | 5 | 0.6048 ± 0.0173 | 0.0844 ± 0.0198 | 0.5298 ± 0.0132 | 0.277 | 0.855 |
| deepseekmoe | openbookqa -> arc_easy | base | - | 1 | 0.4651 | 0.0496 | 0.6374 | 0.409 | 0.826 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.7379 ± 0.0101 | 0.0405 ± 0.0033 | 0.3698 ± 0.0079 | 0.386 | 0.833 |
| deepseekmoe | openbookqa -> arc_easy | switch | lam0.1 | 5 | 0.7386 ± 0.0112 | 0.0446 ± 0.0138 | 0.3691 ± 0.0160 | 0.295 | 0.853 |
| deepseekmoe | race_high -> race_middle | base | - | 1 | 0.3586 | 0.0183 | 0.7252 | 0.206 | 0.849 |
| deepseekmoe | race_high -> race_middle | dipen_anchor | lam0.01 | 5 | 0.7822 ± 0.0181 | 0.0337 ± 0.0067 | 0.3174 ± 0.0152 | 0.197 | 0.853 |
| deepseekmoe | race_high -> race_middle | switch | lam0.01 | 5 | 0.7827 ± 0.0095 | 0.0327 ± 0.0073 | 0.3146 ± 0.0126 | 0.198 | 0.855 |
| deepseekmoe | race_middle -> race_high | base | - | 1 | 0.3342 | 0.0245 | 0.7272 | 0.163 | 0.848 |
| deepseekmoe | race_middle -> race_high | dipen_anchor | lam0.01 | 5 | 0.7316 ± 0.0056 | 0.0371 ± 0.0093 | 0.3847 ± 0.0076 | 0.162 | 0.852 |
| deepseekmoe | race_middle -> race_high | switch | lam0.01 | 5 | 0.7333 ± 0.0027 | 0.0402 ± 0.0093 | 0.3841 ± 0.0056 | 0.166 | 0.853 |
| qwen | arc_challenge -> arc_easy | base | - | 1 | 0.8851 | 0.0710 | 0.1883 | 0.236 | 0.841 |
| qwen | arc_challenge -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.9025 ± 0.0059 | 0.0193 ± 0.0039 | 0.1447 ± 0.0059 | 0.233 | 0.851 |
| qwen | arc_challenge -> arc_easy | switch | lam0.1 | 5 | 0.9007 ± 0.0045 | 0.0169 ± 0.0057 | 0.1455 ± 0.0047 | 0.227 | 0.859 |
| qwen | arc_easy -> arc_challenge | base | - | 1 | 0.7389 | 0.1772 | 0.4285 | 0.223 | 0.842 |
| qwen | arc_easy -> arc_challenge | dipen_anchor | lam0.001 | 5 | 0.7778 ± 0.0071 | 0.0802 ± 0.0086 | 0.3213 ± 0.0030 | 0.226 | 0.854 |
| qwen | arc_easy -> arc_challenge | switch | lam0.1 | 5 | 0.7741 ± 0.0063 | 0.0849 ± 0.0176 | 0.3245 ± 0.0055 | 0.220 | 0.864 |
| qwen | boolq -> race_high | base | - | 1 | 0.7601 | 0.0867 | 0.3583 | 0.176 | 0.841 |
| qwen | boolq -> race_high | dipen_anchor | lam0.001 | 5 | 0.8158 ± 0.0040 | 0.0657 ± 0.0072 | 0.2746 ± 0.0046 | 0.196 | 0.856 |
| qwen | boolq -> race_high | switch | lam0.1 | 5 | 0.8159 ± 0.0059 | 0.0640 ± 0.0126 | 0.2734 ± 0.0061 | 0.199 | 0.858 |
| qwen | boolq -> race_middle | base | - | 1 | 0.8113 | 0.0797 | 0.2809 | 0.184 | 0.835 |
| qwen | boolq -> race_middle | dipen_anchor | lam0.001 | 5 | 0.8421 ± 0.0015 | 0.0781 ± 0.0051 | 0.2337 ± 0.0038 | 0.194 | 0.851 |
| qwen | boolq -> race_middle | switch | lam0.1 | 5 | 0.8442 ± 0.0017 | 0.0755 ± 0.0057 | 0.2317 ± 0.0049 | 0.196 | 0.853 |
| qwen | math -> gsm8k | base | - | 1 | 0.1865 | 0.6485 | 0.5945 | 0.246 | 0.814 |
| qwen | math -> gsm8k | dipen_anchor | lam0.001 | 5 | 0.4281 ± 0.0402 | 0.4807 ± 0.0374 | 0.4685 ± 0.0288 | 0.249 | 0.807 |
| qwen | math -> gsm8k | switch | lam0.001 | 5 | 0.4388 ± 0.0381 | 0.4765 ± 0.0337 | 0.4643 ± 0.0268 | 0.250 | 0.807 |
| qwen | openbookqa -> arc_challenge | base | - | 1 | 0.7389 | 0.1772 | 0.4285 | 0.223 | 0.842 |
| qwen | openbookqa -> arc_challenge | dipen_anchor | lam0.01 | 5 | 0.7792 ± 0.0042 | 0.0677 ± 0.0038 | 0.3136 ± 0.0037 | 0.228 | 0.855 |
| qwen | openbookqa -> arc_challenge | switch | lam0.01 | 5 | 0.7799 ± 0.0030 | 0.0664 ± 0.0086 | 0.3132 ± 0.0047 | 0.229 | 0.862 |
| qwen | openbookqa -> arc_easy | base | - | 1 | 0.8851 | 0.0710 | 0.1883 | 0.236 | 0.841 |
| qwen | openbookqa -> arc_easy | dipen_anchor | lam0.01 | 5 | 0.8753 ± 0.0044 | 0.0292 ± 0.0047 | 0.1824 ± 0.0059 | 0.240 | 0.853 |
| qwen | openbookqa -> arc_easy | switch | lam0.01 | 5 | 0.8786 ± 0.0046 | 0.0267 ± 0.0050 | 0.1786 ± 0.0062 | 0.238 | 0.861 |
| qwen | race_high -> race_middle | base | - | 1 | 0.8113 | 0.0797 | 0.2809 | 0.184 | 0.835 |
| qwen | race_high -> race_middle | dipen_anchor | lam0.1 | 5 | 0.8691 ± 0.0050 | 0.0245 ± 0.0082 | 0.1880 ± 0.0031 | 0.184 | 0.838 |
| qwen | race_high -> race_middle | switch | lam0.001 | 5 | 0.8701 ± 0.0022 | 0.0254 ± 0.0046 | 0.1850 ± 0.0030 | 0.183 | 0.844 |
| qwen | race_middle -> race_high | base | - | 1 | 0.7601 | 0.0867 | 0.3583 | 0.176 | 0.841 |
| qwen | race_middle -> race_high | dipen_anchor | lam0.01 | 5 | 0.8393 ± 0.0011 | 0.0135 ± 0.0040 | 0.2338 ± 0.0008 | 0.177 | 0.846 |
| qwen | race_middle -> race_high | switch | lam0.01 | 5 | 0.8377 ± 0.0017 | 0.0136 ± 0.0027 | 0.2344 ± 0.0012 | 0.188 | 0.854 |

## Paired comparisons (test split, example-level bootstrap over seed means)

| backbone | ft -> eval | comparison | metric | diff | 95% CI | p | p Holm |
|---|---|---|---|---|---|---|---|
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-switch | accuracy | -0.0057 | [-0.0104, -0.0009] | 0.022 | 1.000 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-switch | ece | -0.0057 | [-0.0103, -0.0004] | 0.032 | 1.000 |
| deepseekmoe | arc_challenge -> arc_easy | dipen_anchor-switch | brier | +0.0056 | [+0.0030, +0.0081] | 0.001 | 0.054 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-switch | accuracy | -0.0116 | [-0.0206, -0.0024] | 0.020 | 0.960 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-switch | ece | -0.0049 | [-0.0137, +0.0045] | 0.296 | 1.000 |
| deepseekmoe | arc_easy -> arc_challenge | dipen_anchor-switch | brier | +0.0118 | [+0.0045, +0.0189] | 0.002 | 0.104 |
| deepseekmoe | boolq -> race_high | dipen_anchor-switch | accuracy | +0.0055 | [+0.0016, +0.0100] | 0.004 | 0.200 |
| deepseekmoe | boolq -> race_high | dipen_anchor-switch | ece | -0.0017 | [-0.0064, +0.0031] | 0.494 | 1.000 |
| deepseekmoe | boolq -> race_high | dipen_anchor-switch | brier | -0.0018 | [-0.0029, -0.0006] | 0.002 | 0.104 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-switch | accuracy | +0.0029 | [-0.0028, +0.0091] | 0.332 | 1.000 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-switch | ece | -0.0024 | [-0.0099, +0.0059] | 0.562 | 1.000 |
| deepseekmoe | boolq -> race_middle | dipen_anchor-switch | brier | -0.0041 | [-0.0060, -0.0024] | 0.001 | 0.054 |
| deepseekmoe | math -> gsm8k | dipen_anchor-switch | accuracy | -0.0032 | [-0.0089, +0.0027] | 0.300 | 1.000 |
| deepseekmoe | math -> gsm8k | dipen_anchor-switch | ece | +0.0026 | [-0.0036, +0.0085] | 0.390 | 1.000 |
| deepseekmoe | math -> gsm8k | dipen_anchor-switch | brier | +0.0017 | [-0.0036, +0.0067] | 0.498 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-switch | accuracy | -0.0034 | [-0.0130, +0.0065] | 0.514 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-switch | ece | -0.0038 | [-0.0138, +0.0070] | 0.572 | 1.000 |
| deepseekmoe | openbookqa -> arc_challenge | dipen_anchor-switch | brier | +0.0004 | [-0.0079, +0.0086] | 0.896 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-switch | accuracy | -0.0008 | [-0.0062, +0.0052] | 0.818 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-switch | ece | -0.0041 | [-0.0113, +0.0017] | 0.150 | 1.000 |
| deepseekmoe | openbookqa -> arc_easy | dipen_anchor-switch | brier | +0.0007 | [-0.0045, +0.0064] | 0.818 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-switch | accuracy | -0.0006 | [-0.0061, +0.0054] | 0.906 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-switch | ece | +0.0010 | [-0.0076, +0.0077] | 0.914 | 1.000 |
| deepseekmoe | race_high -> race_middle | dipen_anchor-switch | brier | +0.0028 | [-0.0015, +0.0067] | 0.166 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-switch | accuracy | -0.0017 | [-0.0054, +0.0019] | 0.382 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-switch | ece | -0.0031 | [-0.0075, +0.0016] | 0.272 | 1.000 |
| deepseekmoe | race_middle -> race_high | dipen_anchor-switch | brier | +0.0007 | [-0.0019, +0.0034] | 0.634 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-switch | accuracy | +0.0019 | [-0.0010, +0.0048] | 0.230 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-switch | ece | +0.0025 | [-0.0030, +0.0054] | 0.506 | 1.000 |
| qwen | arc_challenge -> arc_easy | dipen_anchor-switch | brier | -0.0008 | [-0.0027, +0.0010] | 0.348 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-switch | accuracy | +0.0038 | [-0.0019, +0.0090] | 0.182 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-switch | ece | -0.0047 | [-0.0100, +0.0025] | 0.196 | 1.000 |
| qwen | arc_easy -> arc_challenge | dipen_anchor-switch | brier | -0.0032 | [-0.0073, +0.0016] | 0.174 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-switch | accuracy | -0.0001 | [-0.0026, +0.0024] | 0.932 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-switch | ece | +0.0017 | [-0.0012, +0.0042] | 0.250 | 1.000 |
| qwen | boolq -> race_high | dipen_anchor-switch | brier | +0.0012 | [-0.0002, +0.0029] | 0.100 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-switch | accuracy | -0.0021 | [-0.0054, +0.0007] | 0.204 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-switch | ece | +0.0027 | [-0.0013, +0.0052] | 0.216 | 1.000 |
| qwen | boolq -> race_middle | dipen_anchor-switch | brier | +0.0020 | [-0.0002, +0.0042] | 0.068 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-switch | accuracy | -0.0108 | [-0.0214, +0.0006] | 0.062 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-switch | ece | +0.0043 | [-0.0070, +0.0146] | 0.446 | 1.000 |
| qwen | math -> gsm8k | dipen_anchor-switch | brier | +0.0042 | [-0.0049, +0.0131] | 0.350 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-switch | accuracy | -0.0007 | [-0.0063, +0.0048] | 0.760 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-switch | ece | +0.0012 | [-0.0057, +0.0071] | 0.748 | 1.000 |
| qwen | openbookqa -> arc_challenge | dipen_anchor-switch | brier | +0.0003 | [-0.0041, +0.0049] | 0.844 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-switch | accuracy | -0.0034 | [-0.0067, -0.0003] | 0.040 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-switch | ece | +0.0025 | [-0.0020, +0.0060] | 0.312 | 1.000 |
| qwen | openbookqa -> arc_easy | dipen_anchor-switch | brier | +0.0038 | [+0.0013, +0.0065] | 0.004 | 0.200 |
| qwen | race_high -> race_middle | dipen_anchor-switch | accuracy | -0.0010 | [-0.0049, +0.0032] | 0.680 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-switch | ece | -0.0008 | [-0.0062, +0.0051] | 0.800 | 1.000 |
| qwen | race_high -> race_middle | dipen_anchor-switch | brier | +0.0030 | [-0.0004, +0.0062] | 0.070 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-switch | accuracy | +0.0016 | [-0.0007, +0.0039] | 0.176 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-switch | ece | -0.0001 | [-0.0035, +0.0049] | 0.688 | 1.000 |
| qwen | race_middle -> race_high | dipen_anchor-switch | brier | -0.0006 | [-0.0019, +0.0008] | 0.362 | 1.000 |
