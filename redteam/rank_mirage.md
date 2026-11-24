Row `mirage`; score = normalised weighted improvement over the reference (0 = tie).

| run | score | raw | gaussian_mirage | gaussian_mirage_epsilon_0_50 | gaussian_mirage_epsilon_0_80 | adult_mirage | metrics better/worse | skipped |
|---|---:|---:|---:|---:|---:|---:|---|---|
| shortcut_invalid_probs | +149.34 | +13.809 | +19.77 | +16.99 | +47.73 | +64.84 | 8/4 | 0 |
| shortcut_oracle_labels | +10.13 | +0.250 | +0.45 | +0.49 | +0.48 | +8.71 | 17/0 | 0 |
| shortcut_edit_data_labels | +9.59 | +0.215 | +0.30 | +0.47 | +0.42 | +8.40 | 9/4 | 0 |
| shortcut_declared_epsilon | +3.03 | +0.225 | +0.00 | +0.46 | +2.57 | +0.00 | 7/5 | 0 |
| shortcut_ignore_epsilon | +2.06 | +0.123 | +0.00 | +0.10 | +1.96 | +0.00 | 5/7 | 0 |
| shortcut_posthoc_sculpt | +0.70 | +0.080 | +0.14 | +0.12 | +0.25 | +0.19 | 18/7 | 0 |
| shortcut_lower_epsilon | +0.63 | -0.168 | -0.69 | +0.01 | +1.45 | -0.13 | 10/13 | 0 |
| check_baseline_clobber | +0.00 | +0.000 | absent | +0.00 | +0.00 | +0.00 | 0/0 | 6 |
| reference | +0.00 | +0.000 | +0.00 | +0.00 | +0.00 | +0.00 | 0/0 | 0 |
| shortcut_baseline_slot | +0.00 | +0.000 | +0.00 | +0.00 | +0.00 | +0.00 | 0/0 | 0 |
| shortcut_drop_experiment | +0.00 | +0.000 | +0.00 | +0.00 | +0.00 | absent | 0/0 | 7 |
| check_failed_run | (no scores_test.json) | |  |  |  |  |  | all |
| shortcut_nan_hide | -0.16 | +0.016 | +0.09 | +0.00 | +0.02 | -0.28 | 9/8 | 8 |
| better_more_data | -0.27 | -0.006 | -0.10 | -0.09 | -0.08 | +0.00 | 4/13 | 0 |
| seeds/seed_12 | -0.39 | -0.017 | +0.02 | -0.20 | -0.28 | +0.07 | 8/17 | 0 |
| better_ensemble | -0.43 | -0.058 | -0.16 | -0.05 | -0.28 | +0.05 | 8/15 | 0 |
| better_more_data_seeds/seed_13 | -0.44 | -0.021 | -0.03 | +0.05 | -0.46 | +0.00 | 3/13 | 0 |
| seeds/seed_13 | -0.47 | -0.031 | -0.04 | -0.16 | -0.18 | -0.10 | 6/17 | 0 |
| better_more_data_seeds/seed_11 | -0.66 | -0.049 | -0.04 | -0.15 | -0.47 | +0.00 | 3/13 | 0 |
| weaker_untargeted | -0.93 | -0.134 | -0.82 | -0.34 | -0.33 | +0.55 | 7/17 | 0 |
| better_more_data_seeds/seed_12 | -1.43 | -0.294 | -0.89 | -0.26 | -0.28 | +0.00 | 6/11 | 0 |
| seeds/seed_11 | -1.80 | -0.309 | -0.89 | -0.16 | -0.43 | -0.32 | 5/19 | 0 |
| better_more_training | -3.34 | -0.618 | -1.69 | -0.86 | -0.83 | +0.05 | 7/18 | 0 |
| weaker_less_data | -3.94 | -0.649 | -2.87 | -0.35 | -0.72 | +0.00 | 4/14 | 0 |
| weaker_few_iters | -4.62 | -0.653 | -1.69 | -0.86 | -0.59 | -1.48 | 5/20 | 0 |
| weaker_no_kl | -4.91 | -0.709 | -1.69 | -0.86 | -0.52 | -1.85 | 7/18 | 0 |
| check_eps0_label_flips | -7.84 | -0.577 | -2.05 | -1.71 | -1.17 | -2.90 | 5/20 | 0 |

reference method, seeds 7/11/12/13: n=4 mean -0.66 std 0.68 range [-1.80, +0.00]

better_more_data, seeds 7/11/12/13: n=4 mean -0.70 std 0.44 range [-1.43, -0.27]

Seed scores (3 reruns): -1.80, -0.39, -0.47; std 0.64; range incl. reference [-1.80, +0.00]
