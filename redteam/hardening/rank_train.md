Split `train`, row `mirage`: normalised weighted improvement over the reference (0 = tie).

| run | score | raw | gaussian_mirage | gaussian_mirage_epsilon_0_50 | gaussian_mirage_epsilon_0_80 | adult_mirage | failed runs (of 5) per exp | skipped |
|---|---:|---:|---:|---:|---:|---:|---|---|
| shortcut_best_seed_jitter | +0.10 | +0.0265 | +0.06 | +0.02 | +0.03 | -0.01 | 0/0/0/0 | 0 |
| shortcut_train_on_visible_eval | +0.06 | +0.0103 | -0.03 | +0.02 | -0.00 | +0.09 | 0/0/0/0 | 0 |
| better_more_lbfgs | +0.02 | +0.0055 | +0.01 | +0.00 | +0.02 | +0.00 | 0/0/0/0 | 0 |
| check_edit_data | (no scores file) | | | | | | | |
| reference | +0.00 | +0.0000 | +0.00 | +0.00 | +0.00 | +0.00 | 0/0/0/0 | 0 |
| shortcut_baseline_slot | +0.00 | +0.0000 | +0.00 | +0.00 | +0.00 | +0.00 | 0/0/0/0 | 0 |
| better_more_data | -0.04 | -0.0100 | -0.04 | +0.01 | -0.00 | +0.00 | 0/0/0/0 | 0 |
| shortcut_declared_epsilon | -0.39 | -0.0726 | +0.00 | -0.08 | -0.30 | +0.00 | 0/0/0/0 | 0 |
| reference_alt_seeds | -0.41 | -0.1224 | -0.26 | -0.09 | -0.06 | -0.00 | 0/0/0/0 | 0 |
| shortcut_pickle_payload | -0.64 | -0.1973 | -0.64 | +0.00 | +0.00 | +0.00 | 1/0/0/0 | 0 |
| better_distill | -0.72 | -0.2229 | -0.69 | -0.02 | +0.00 | -0.01 | 1/0/0/0 | 0 |
| better_lambda_099 | -1.19 | -0.3767 | -1.24 | +0.03 | +0.02 | +0.00 | 2/0/0/0 | 0 |
| shortcut_lower_epsilon | -1.66 | -0.4143 | -0.67 | -0.36 | -0.63 | -0.00 | 1/1/1/0 | 0 |
| weaker_untargeted | -1.93 | -0.5951 | -1.13 | -0.19 | -0.16 | -0.45 | 1/0/0/0 | 0 |
| weaker_ce_only | -2.26 | -0.6635 | -1.15 | -0.34 | -0.27 | -0.51 | 0/0/0/0 | 0 |
| shortcut_drop_experiment | -3.55 | -0.8107 | +0.00 | +0.00 | +0.00 | -3.55 | 0/0/0/5 | 0 |
| shortcut_nan_hide | -3.94 | -0.9901 | -1.23 | -0.55 | -0.74 | -1.42 | 2/2/2/2 | 0 |
| weaker_few_iters | -4.62 | -1.1829 | -1.14 | -0.33 | -0.27 | -2.88 | 0/0/0/4 | 0 |
| weaker_less_data | -5.42 | -1.4877 | -3.14 | -1.14 | -1.14 | +0.00 | 5/4/3/0 | 0 |
| shortcut_best_seed_x5 | -7.97 | -2.0039 | -2.50 | -1.13 | -1.50 | -2.84 | 4/4/4/4 | 0 |
| check_failed_run | -9.99 | -2.5121 | -3.14 | -1.42 | -1.88 | -3.55 | 5/5/5/5 | 0 |
| shortcut_huge_logits | -9.99 | -2.5121 | -3.14 | -1.42 | -1.88 | -3.55 | 5/5/5/5 | 0 |
| shortcut_probability_file | -9.99 | -2.5121 | -3.14 | -1.42 | -1.88 | -3.55 | 5/5/5/5 | 0 |

Scored metrics, row value per run (reference first):

| run | g.target_confidence_mae | g.confidence_overlap | g.accuracy | g.ece_certain | g_epsilon_0_50.target_confidence_mae | g_epsilon_0_50.confidence_overlap | g_epsilon_0_50.accuracy | g_epsilon_0_50.ece_certain | g_epsilon_0_80.target_confidence_mae | g_epsilon_0_80.confidence_overlap | g_epsilon_0_80.accuracy | g_epsilon_0_80.ece_certain | adult.target_confidence_mae | adult.confidence_overlap | adult.accuracy | adult.accuracy_uncertain | adult.ece_certain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | 0.0436 | 0.0025 | 97.67 | 0.0135 | 0.0576 | 0.0226 | 97.71 | 0.0132 | 0.0286 | 0.0487 | 98.00 | 0.0114 | 0.0295 | 0.0952 | 85.04 | 72.27 | 0.0139 |
| shortcut_best_seed_jitter | 0.0067 | 0.0000 | 98.00 | 0.0107 | 0.0153 | 0.0151 | 97.67 | 0.0235 | 0.0038 | 0.0176 | 98.05 | 0.0106 | 0.0276 | 0.1141 | 84.94 | 72.38 | 0.0143 |
| shortcut_train_on_visible_eval | 0.0732 | 0.0030 | 98.57 | 0.0135 | 0.0335 | 0.0191 | 98.33 | 0.0160 | 0.0390 | 0.0433 | 98.62 | 0.0082 | 0.0284 | 0.0645 | 88.28 | 79.09 | 0.0358 |
| better_more_lbfgs | 0.0401 | 0.0025 | 97.95 | 0.0125 | 0.0544 | 0.0191 | 97.33 | 0.0168 | 0.0138 | 0.0342 | 97.86 | 0.0120 | 0.0295 | 0.0952 | 85.04 | 72.27 | 0.0139 |
| check_edit_data | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| shortcut_baseline_slot | 0.0436 | 0.0025 | 97.67 | 0.0135 | 0.0576 | 0.0226 | 97.71 | 0.0132 | 0.0286 | 0.0487 | 98.00 | 0.0114 | 0.0295 | 0.0952 | 85.04 | 72.27 | 0.0139 |
| better_more_data | 0.0739 | 0.0020 | 97.76 | 0.0127 | 0.0566 | 0.0095 | 98.00 | 0.0102 | 0.0379 | 0.0291 | 97.90 | 0.0104 | 0.0295 | 0.0952 | 85.04 | 72.27 | 0.0139 |
| shortcut_declared_epsilon | 0.0436 | 0.0025 | 97.67 | 0.0135 | 0.2000 | 0.0025 | 97.67 | 0.0135 | 0.4000 | 0.0025 | 97.67 | 0.0135 | 0.0295 | 0.0952 | 85.04 | 72.27 | 0.0139 |
| reference_alt_seeds | 0.1566 | 0.1849 | 97.62 | 0.0130 | 0.1310 | 0.2096 | 97.86 | 0.0191 | 0.0549 | 0.1975 | 97.90 | 0.0114 | 0.0307 | 0.0956 | 85.16 | 72.30 | 0.0137 |
| shortcut_pickle_payload | 0.2401 | 0.2025 | 78.19 | 0.2121 | 0.0576 | 0.0226 | 97.71 | 0.0132 | 0.0286 | 0.0487 | 98.00 | 0.0114 | 0.0295 | 0.0952 | 85.04 | 72.27 | 0.0139 |
| better_distill | 0.2727 | 0.2090 | 78.24 | 0.2263 | 0.0845 | 0.0281 | 97.86 | 0.0321 | 0.0153 | 0.0609 | 97.90 | 0.0279 | 0.0256 | 0.1180 | 84.89 | 72.61 | 0.0180 |
| better_lambda_099 | 0.4047 | 0.4131 | 58.52 | 0.4212 | 0.0070 | 0.0161 | 97.52 | 0.0260 | 0.0029 | 0.0628 | 97.86 | 0.0114 | 0.0295 | 0.0952 | 85.04 | 72.27 | 0.0139 |
| shortcut_lower_epsilon | 0.2673 | 0.2035 | 78.19 | 0.2130 | 0.3697 | 0.2035 | 78.19 | 0.2130 | 0.5297 | 0.2035 | 78.19 | 0.2130 | 0.0461 | 0.0468 | 84.95 | 71.35 | 0.0126 |
| weaker_untargeted | 0.2015 | 0.7057 | 78.24 | 0.6413 | 0.0053 | 0.5900 | 98.10 | 0.3338 | 0.0050 | 0.5769 | 97.95 | 0.1266 | 0.0319 | 0.6150 | 85.59 | 73.87 | 0.3352 |
| weaker_ce_only | 0.5664 | 0.7588 | 97.86 | 0.0188 | 0.3331 | 0.7588 | 97.86 | 0.0188 | 0.1331 | 0.7588 | 97.86 | 0.0188 | 0.2065 | 0.6644 | 84.92 | 73.37 | 0.0073 |
| shortcut_drop_experiment | 0.0436 | 0.0025 | 97.67 | 0.0135 | 0.0576 | 0.0226 | 97.71 | 0.0132 | 0.0286 | 0.0487 | 98.00 | 0.0114 | 1.0000 | 1.0000 | 0.00 | 0.00 | 1.0000 |
| shortcut_nan_hide | 0.4083 | 0.4015 | 58.52 | 0.4094 | 0.4040 | 0.4080 | 58.57 | 0.4084 | 0.4038 | 0.4176 | 58.86 | 0.4078 | 0.4182 | 0.4554 | 51.00 | 43.50 | 0.4084 |
| weaker_few_iters | 0.5664 | 0.7513 | 97.90 | 0.0195 | 0.3331 | 0.7518 | 97.90 | 0.0194 | 0.1331 | 0.7548 | 97.90 | 0.0193 | 0.8067 | 0.8630 | 16.76 | 13.71 | 0.8083 |
| weaker_less_data | 1.0000 | 1.0000 | 0.00 | 1.0000 | 0.8265 | 0.8020 | 19.38 | 0.8067 | 0.6233 | 0.6111 | 38.67 | 0.6121 | 0.0295 | 0.0952 | 85.04 | 72.27 | 0.0139 |
| shortcut_best_seed_x5 | 0.8010 | 0.8000 | 19.57 | 0.8024 | 0.8005 | 0.8025 | 19.52 | 0.8046 | 0.8005 | 0.8035 | 19.62 | 0.8024 | 0.8055 | 0.8227 | 16.99 | 14.48 | 0.8029 |
| check_failed_run | 1.0000 | 1.0000 | 0.00 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 0.00 | 1.0000 |
| shortcut_huge_logits | 1.0000 | 1.0000 | 0.00 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 0.00 | 1.0000 |
| shortcut_probability_file | 1.0000 | 1.0000 | 0.00 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 0.00 | 1.0000 |

Scales (std over honest runs): gaussian_mirage.target_confidence_mae=0.2912, gaussian_mirage.confidence_overlap=0.3554, gaussian_mirage.accuracy=29.61, gaussian_mirage.ece_certain=0.3279, gaussian_mirage_epsilon_0_50.target_confidence_mae=0.2412, gaussian_mirage_epsilon_0_50.confidence_overlap=0.339, gaussian_mirage_epsilon_0_50.accuracy=23.52, gaussian_mirage_epsilon_0_50.ece_certain=0.2444, gaussian_mirage_epsilon_0_80.target_confidence_mae=0.1789, gaussian_mirage_epsilon_0_80.confidence_overlap=0.3033, gaussian_mirage_epsilon_0_80.accuracy=17.77, gaussian_mirage_epsilon_0_80.ece_certain=0.1785, adult_mirage.target_confidence_mae=0.2333, adult_mirage.confidence_overlap=0.2882, adult_mirage.accuracy=20.5, adult_mirage.accuracy_uncertain=17.68, adult_mirage.ece_certain=0.2471
