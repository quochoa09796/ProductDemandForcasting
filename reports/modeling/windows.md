# Study: windows

Selection rule: mean WRMSSE_CA1_hier over origins d_1885 (valid) and d_1857 (Easter backtest); Test never used.

Scores are selection scores (early stopping on the scored window) and optimistic.

| variant | WRMSSE_CA1_L12@1857 | WRMSSE_CA1_L12@1885 | WRMSSE_CA1_hier@1857 | WRMSSE_CA1_hier@1885 | selection_mean_hier |
|---|---|---|---|---|---|
| all | 0.8045 | 0.7935 | 0.5703 | 0.4457 | 0.5080 |
| 730 | 0.8060 | 0.7932 | 0.5871 | 0.4586 | 0.5229 |
| 500 | 0.8074 | 0.7970 | 0.5813 | 0.4709 | 0.5261 |

## All runs

| variant | origin_d | split | WRMSSE_CA1_hier | WRMSSE_CA1_L12 | L_store_total | L_category | L_department | L_item | store_bias_pct | best_iteration | early_stopping_triggered | train_seconds | peak_rss_mb | n_fallback_rows | run_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 1885 | valid | 0.4457 | 0.7935 | 0.2482 | 0.3248 | 0.4163 | 0.7935 | 0.1350 | 468 | True | 114.1000 | 5049.4000 | 26 | 20261116T043409Z_windows_all_valid_e18cab |
| all | 1857 | backtest_d1857 | 0.5703 | 0.8045 | 0.4188 | 0.4999 | 0.5578 | 0.8045 | -1.8340 | 202 | True | 82.4700 | 4930.2000 | 64 | 20261116T043540Z_windows_all_backtest_d1857_3963aa |
| 730 | 1885 | valid | 0.4586 | 0.7932 | 0.2634 | 0.3369 | 0.4410 | 0.7932 | -0.9780 | 185 | True | 50.8800 | 4318.6000 | 26 | 20261116T043639Z_windows_730_valid_4b8456 |
| 730 | 1857 | backtest_d1857 | 0.5871 | 0.8060 | 0.4328 | 0.5250 | 0.5846 | 0.8060 | -1.9330 | 113 | True | 28.8500 | 4054.7000 | 64 | 20261116T043716Z_windows_730_backtest_d1857_b6c591 |
| 500 | 1885 | valid | 0.4709 | 0.7970 | 0.2745 | 0.3500 | 0.4620 | 0.7970 | -1.0130 | 111 | True | 27.7600 | 3971.8000 | 26 | 20261116T043751Z_windows_500_valid_ccc64c |
| 500 | 1857 | backtest_d1857 | 0.5813 | 0.8074 | 0.4175 | 0.5189 | 0.5816 | 0.8074 | -1.5220 | 119 | True | 27.7900 | 3583.2000 | 64 | 20261116T043826Z_windows_500_backtest_d1857_c0524a |
