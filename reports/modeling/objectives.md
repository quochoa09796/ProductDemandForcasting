# Study: objectives

Selection rule: mean WRMSSE_CA1_hier over origins d_1885 (valid) and d_1857 (Easter backtest); Test never used.

Scores are selection scores (early stopping on the scored window) and optimistic.

| variant | WRMSSE_CA1_L12@1857 | WRMSSE_CA1_L12@1885 | WRMSSE_CA1_hier@1857 | WRMSSE_CA1_hier@1885 | selection_mean_hier |
|---|---|---|---|---|---|
| poisson | 0.8032 | 0.7960 | 0.5630 | 0.4481 | 0.5055 |
| tweedie_1.1 | 0.8045 | 0.7935 | 0.5703 | 0.4457 | 0.5080 |
| tweedie_1.3 | 0.8083 | 0.7970 | 0.5792 | 0.4665 | 0.5229 |
| regression_l2 | 0.8035 | 0.7947 | 0.5865 | 0.4824 | 0.5345 |
| tweedie_1.5 | 0.8082 | 0.7980 | 0.5907 | 0.4792 | 0.5350 |

## All runs

| variant | origin_d | split | WRMSSE_CA1_hier | WRMSSE_CA1_L12 | L_store_total | L_category | L_department | L_item | store_bias_pct | best_iteration | early_stopping_triggered | train_seconds | peak_rss_mb | n_fallback_rows | run_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| regression_l2 | 1885 | valid | 0.4824 | 0.7947 | 0.2984 | 0.3628 | 0.4736 | 0.7947 | -1.2920 | 174 | True | 17.5400 | 6407.4000 | 26 | 20261116T034957Z_objectives_regression_l2_valid_531bb9 |
| regression_l2 | 1857 | backtest_d1857 | 0.5865 | 0.8035 | 0.4372 | 0.5220 | 0.5834 | 0.8035 | -1.3450 | 153 | True | 33.3800 | 6407.4000 | 64 | 20261116T035034Z_objectives_regression_l2_backtest_d1857_f1539c |
| poisson | 1885 | valid | 0.4481 | 0.7960 | 0.2517 | 0.3289 | 0.4156 | 0.7960 | -0.1430 | 717 | True | 196.0500 | 6407.4000 | 26 | 20261116T035355Z_objectives_poisson_valid_330eda |
| poisson | 1857 | backtest_d1857 | 0.5630 | 0.8032 | 0.4036 | 0.4922 | 0.5530 | 0.8032 | -1.3530 | 386 | True | 94.3300 | 6407.4000 | 64 | 20261116T035535Z_objectives_poisson_backtest_d1857_e35e31 |
| tweedie_1.1 | 1885 | valid | 0.4457 | 0.7935 | 0.2482 | 0.3248 | 0.4163 | 0.7935 | 0.1350 | 468 | True | 105.6600 | 6407.4000 | 26 | 20261116T035726Z_objectives_tweedie_1.1_valid_7ea44a |
| tweedie_1.1 | 1857 | backtest_d1857 | 0.5703 | 0.8045 | 0.4188 | 0.4999 | 0.5578 | 0.8045 | -1.8340 | 202 | True | 57.6300 | 6407.4000 | 64 | 20261116T035828Z_objectives_tweedie_1.1_backtest_d1857_49abbe |
| tweedie_1.3 | 1885 | valid | 0.4665 | 0.7970 | 0.2820 | 0.3463 | 0.4409 | 0.7970 | -1.5620 | 162 | True | 50.2600 | 6407.4000 | 26 | 20261116T035923Z_objectives_tweedie_1.3_valid_7abb96 |
| tweedie_1.3 | 1857 | backtest_d1857 | 0.5792 | 0.8083 | 0.4290 | 0.5113 | 0.5683 | 0.8083 | -1.7250 | 138 | True | 46.1300 | 6407.4000 | 64 | 20261116T040013Z_objectives_tweedie_1.3_backtest_d1857_5a22e9 |
| tweedie_1.5 | 1885 | valid | 0.4792 | 0.7980 | 0.3008 | 0.3630 | 0.4552 | 0.7980 | -1.5150 | 122 | True | 44.2300 | 6407.4000 | 26 | 20261116T040101Z_objectives_tweedie_1.5_valid_88ca50 |
| tweedie_1.5 | 1857 | backtest_d1857 | 0.5907 | 0.8082 | 0.4425 | 0.5270 | 0.5850 | 0.8082 | -1.5570 | 122 | True | 44.5900 | 6407.4000 | 64 | 20261116T040150Z_objectives_tweedie_1.5_backtest_d1857_86c736 |
