# Appendix A verification (eval/theory_checks.py)

## Gradients

- n_trials: 200
- grad_closed_form_vs_autograd_float32_max_rel_err: 7.05e-07
- hessian_closed_form_vs_autograd_float64_max_rel_err: 1.33e-10
- chain_softmax_usage_kl_vs_finite_diff_float64_max_rel_err: 1.69e-07
- training_wrapper_vs_direct_abs_diff: 6.36e-07

## Polygamma bounds (50 digits)

- psi1_lower_bound_holds: True
- minus_psi2_upper_bound_holds: True
- min_of_4y4_h_half_for_y_gt_half: 1.235426561333947
- grid: 401 log-spaced points on [1e-4, 1e6], 50 digits

## Priors: coordinates outside alpha m_j >= 1/2

| prior | coords | alpha m < 1/2 | share | min alpha m | min x* | min x*/m | runs' usage > x* | max usage/x* |
|---|---|---|---|---|---|---|---|---|
| deepseekmoe_arc_challenge | 1728 | 17 | 0.0098 | 0.375 | 0.0219 | 4.1 | 0 | 0.27 |
| deepseekmoe_arc_easy | 1728 | 31 | 0.0179 | 0.353 | 0.0185 | 2.7 | 0 | 0.38 |
| deepseekmoe_boolq | 1728 | 2 | 0.0012 | 0.373 | 0.0217 | 4.1 | 0 | 0.73 |
| deepseekmoe_math | 1728 | 6 | 0.0035 | 0.346 | 0.0176 | 3.6 | 0 | 0.33 |
| deepseekmoe_openbookqa | 1728 | 26 | 0.0150 | 0.334 | 0.0161 | 3.4 | 0 | 0.46 |
| deepseekmoe_race_high | 1728 | 0 | 0.0000 | 0.543 | - | - | 0 | - |
| deepseekmoe_race_middle | 1728 | 5 | 0.0029 | 0.463 | 0.0699 | 10.6 | 0 | 0.14 |
| qwen_arc_challenge | 1440 | 2 | 0.0014 | 0.472 | 0.0907 | 13.5 | 0 | 0.09 |
| qwen_arc_easy | 1440 | 2 | 0.0014 | 0.429 | 0.0382 | 6.2 | 0 | 0.27 |
| qwen_boolq | 1440 | 1 | 0.0007 | 0.463 | 0.0696 | 10.5 | 0 | 0.21 |
| qwen_math | 1440 | 0 | 0.0000 | 0.581 | - | - | 0 | - |
| qwen_openbookqa | 1440 | 5 | 0.0035 | 0.426 | 0.0364 | 6.0 | 0 | 0.22 |
| qwen_race_high | 1440 | 0 | 0.0000 | 0.533 | - | - | 0 | - |
| qwen_race_middle | 1440 | 0 | 0.0000 | 0.518 | - | - | 0 | - |

Max single-expert usage observed in any final run: {"qwen": 0.04933543503284454, "deepseekmoe": 0.07817496359348297}
