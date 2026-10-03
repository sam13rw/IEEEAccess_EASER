## qwen
pair | drift CE | drift Switch | drift Di-Pen | disp CE | disp Switch | disp Di-Pen
arc_challenge->arc_easy | 0.288 | 0.348 | 0.085 | 0.0642 | 0.0467 | 0.0244
arc_easy->arc_challenge | 0.371 | 0.939 | 0.259 | 0.0601 | 0.0487 | 0.0524
boolq->race_high | 0.746 | 0.919 | 0.717 | 0.0240 | 0.0247 | 0.0255
boolq->race_middle | 0.517 | 0.676 | 0.491 | 0.0258 | 0.0265 | 0.0278
math->gsm8k | 0.392 | 0.395 | 0.370 | 0.0058 | 0.0057 | 0.0058
openbookqa->arc_challenge | 0.614 | 0.719 | 0.080 | 0.0625 | 0.0655 | 0.0251
openbookqa->arc_easy | 0.566 | 0.662 | 0.066 | 0.0676 | 0.0719 | 0.0265
race_high->race_middle | 0.009 | 0.007 | -0.004 | 0.0216 | 0.0212 | 0.0028
race_middle->race_high | 0.314 | 0.445 | 0.066 | 0.0260 | 0.0287 | 0.0106
drift lower than ce: 9/9 pairs, mean ratio 0.43
dispersion lower than ce: 7/9 pairs, mean ratio 0.64
per-run drift lower than ce: 40/45 (Wilcoxon p=3.7e-09)
drift lower than switch: 9/9 pairs, mean ratio 0.31
dispersion lower than switch: 5/9 pairs, mean ratio 0.66
per-run drift lower than switch: 45/45 (Wilcoxon p=5.7e-14)
Switch drift above CE: 8/9 pairs, 38/45 runs (Wilcoxon p=1.1e-08)
changed assignments: CE 0.1221, Switch 0.1266, Di-Pen 0.1059; Di-Pen reduction vs CE 13.2%, vs Switch 16.3%
token overlap higher than ce in 24/24 layers (24 significant after Bonferroni)
token overlap higher than switch in 24/24 layers (23 significant after Bonferroni)
seed SD of token overlap: CE 0.0054, Switch 0.0053, Di-Pen 0.0047; Di-Pen lower than CE in 5/7, than Switch in 5/7 fine-tune sets

## deepseekmoe
pair | drift CE | drift Switch | drift Di-Pen | disp CE | disp Switch | disp Di-Pen
arc_challenge->arc_easy | 0.184 | 0.346 | 0.161 | 0.0386 | 0.0379 | 0.0388
arc_easy->arc_challenge | 0.718 | 1.649 | 0.249 | 0.0504 | 0.0553 | 0.0226
boolq->race_high | 0.174 | 0.289 | 0.151 | 0.0266 | 0.0236 | 0.0251
boolq->race_middle | 0.090 | 0.227 | 0.062 | 0.0317 | 0.0282 | 0.0299
math->gsm8k | 0.403 | 0.402 | 0.345 | 0.0139 | 0.0138 | 0.0128
openbookqa->arc_challenge | 1.291 | 3.120 | 0.401 | 0.0853 | 0.0981 | 0.0277
openbookqa->arc_easy | 1.163 | 2.868 | 0.339 | 0.0964 | 0.1118 | 0.0300
race_high->race_middle | -0.010 | -0.005 | -0.061 | 0.0459 | 0.0471 | 0.0221
race_middle->race_high | 0.379 | 0.393 | 0.132 | 0.0320 | 0.0365 | 0.0141
drift lower than ce: 9/9 pairs, mean ratio 0.57
dispersion lower than ce: 8/9 pairs, mean ratio 0.65
per-run drift lower than ce: 44/45 (Wilcoxon p=1.1e-13)
drift lower than switch: 9/9 pairs, mean ratio 0.36
dispersion lower than switch: 6/9 pairs, mean ratio 0.65
per-run drift lower than switch: 45/45 (Wilcoxon p=5.7e-14)
Switch drift above CE: 8/9 pairs, 36/45 runs (Wilcoxon p=2.0e-09)
changed assignments: CE 0.1091, Switch 0.1218, Di-Pen 0.0960; Di-Pen reduction vs CE 12.0%, vs Switch 21.2%
token overlap higher than ce in 27/27 layers (27 significant after Bonferroni)
token overlap higher than switch in 27/27 layers (27 significant after Bonferroni)
seed SD of token overlap: CE 0.0082, Switch 0.0074, Di-Pen 0.0073; Di-Pen lower than CE in 3/7, than Switch in 5/7 fine-tune sets

pooled drift lower than ce: 18/18 (sign test p=3.8e-06)
pooled dispersion lower than ce: 15/18 (sign test p=3.8e-03)
pooled drift lower than switch: 18/18 (sign test p=3.8e-06)
pooled dispersion lower than switch: 11/18 (sign test p=2.4e-01)
pooled Switch drift above CE: 16/18 (sign test p=6.6e-04)
