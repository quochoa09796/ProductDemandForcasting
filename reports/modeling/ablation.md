# Study: ablation

Selection rule: mean WRMSSE_CA1_hier over origins d_1885 (valid) and d_1857 (Easter backtest); Test never used.

Scores are selection scores (early stopping on the scored window) and optimistic.

| variant | WRMSSE_CA1_L12@1857 | WRMSSE_CA1_L12@1885 | WRMSSE_CA1_hier@1857 | WRMSSE_CA1_hier@1885 | selection_mean_hier |
|---|---|---|---|---|---|
| L1_full_minus_lag | 0.8037 | 0.7945 | 0.5645 | 0.4443 | 0.5044 |
| M5_full_model | 0.8045 | 0.7935 | 0.5703 | 0.4457 | 0.5080 |
| L4_full_minus_price | 0.8042 | 0.7973 | 0.5690 | 0.4480 | 0.5085 |
| L2_full_minus_rolling | 0.8092 | 0.8014 | 0.5478 | 0.4737 | 0.5108 |
| M4_lag_rolling_plus_calendar_snap_event | 0.8040 | 0.7961 | 0.5728 | 0.4513 | 0.5120 |
| M2_lag_group | 0.8233 | 0.8153 | 0.7360 | 0.6693 | 0.7027 |
| M0_naive_seasonal_lag28 | 1.1078 | 1.0906 | 0.8594 | 0.7246 | 0.7920 |
| M3_lag_plus_rolling | 0.8217 | 0.8105 | 0.8744 | 0.8245 | 0.8494 |
| L3_full_minus_calendar_snap_event | 0.8224 | 0.8122 | 0.8772 | 0.8393 | 0.8582 |
| M1_baseline_static_Plus_lag28 | 0.8621 | 0.8519 | 0.9279 | 0.8612 | 0.8945 |

## All runs

| variant | origin_d | split | WRMSSE_CA1_hier | WRMSSE_CA1_L12 | L_store_total | L_category | L_department | L_item | store_bias_pct | best_iteration | early_stopping_triggered | train_seconds | peak_rss_mb | n_fallback_rows | run_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_baseline_static_Plus_lag28 | 1885 | valid | 0.8612 | 0.8519 | 0.8473 | 0.8607 | 0.8849 | 0.8519 | 1.1930 | 97.0000 | True | 36.1900 | 4476.0000 | 26.0000 | 20261116T040233Z_ablation_M1_baseline_static_Plus_lag28_valid_76043b |
| M1_baseline_static_Plus_lag28 | 1857 | backtest_d1857 | 0.9279 | 0.8621 | 0.9285 | 0.9440 | 0.9771 | 0.8621 | 2.5400 | 145.0000 | True | 45.3600 | 4476.0000 | 64.0000 | 20261116T040322Z_ablation_M1_baseline_static_Plus_lag28_backtest_d1857_762b31 |
| M2_lag_group | 1885 | valid | 0.6693 | 0.8153 | 0.5877 | 0.6086 | 0.6655 | 0.8153 | -0.8450 | 148.0000 | True | 47.8000 | 4476.0000 | 26.0000 | 20261116T040414Z_ablation_M2_lag_group_valid_443052 |
| M2_lag_group | 1857 | backtest_d1857 | 0.7360 | 0.8233 | 0.6667 | 0.7042 | 0.7500 | 0.8233 | -0.0970 | 206.0000 | True | 57.3000 | 4476.0000 | 64.0000 | 20261116T040516Z_ablation_M2_lag_group_backtest_d1857_a244a3 |
| M3_lag_plus_rolling | 1885 | valid | 0.8245 | 0.8105 | 0.8207 | 0.8194 | 0.8473 | 0.8105 | -2.3250 | 157.0000 | True | 49.6200 | 4476.0000 | 26.0000 | 20261116T040610Z_ablation_M3_lag_plus_rolling_valid_f0e626 |
| M3_lag_plus_rolling | 1857 | backtest_d1857 | 0.8744 | 0.8217 | 0.8718 | 0.8919 | 0.9123 | 0.8217 | -1.6470 | 120.0000 | True | 40.0000 | 4476.0000 | 64.0000 | 20261116T040654Z_ablation_M3_lag_plus_rolling_backtest_d1857_9d12ec |
| M4_lag_rolling_plus_calendar_snap_event | 1885 | valid | 0.4513 | 0.7961 | 0.2568 | 0.3306 | 0.4217 | 0.7961 | -0.4640 | 313.0000 | True | 76.6300 | 4476.0000 | 26.0000 | 20261116T040814Z_ablation_M4_lag_rolling_plus_calendar_snap_event_valid_fd402a |
| M4_lag_rolling_plus_calendar_snap_event | 1857 | backtest_d1857 | 0.5728 | 0.8040 | 0.4170 | 0.5044 | 0.5657 | 0.8040 | -2.0570 | 178.0000 | True | 53.9700 | 4476.0000 | 64.0000 | 20261116T040912Z_ablation_M4_lag_rolling_plus_calendar_snap_event_backtest_d1857_3e87a4 |
| M5_full_model | 1885 | valid | 0.4457 | 0.7935 | 0.2482 | 0.3248 | 0.4163 | 0.7935 | 0.1350 | 468.0000 | True | 100.2500 | 4476.0000 | 26.0000 | 20261116T041057Z_ablation_M5_full_model_valid_2516c5 |
| M5_full_model | 1857 | backtest_d1857 | 0.5703 | 0.8045 | 0.4188 | 0.4999 | 0.5578 | 0.8045 | -1.8340 | 202.0000 | True | 63.1700 | 4628.3000 | 64.0000 | 20261116T041206Z_ablation_M5_full_model_backtest_d1857_36a6c8 |
| L1_full_minus_lag | 1885 | valid | 0.4443 | 0.7945 | 0.2438 | 0.3231 | 0.4156 | 0.7945 | -0.6110 | 500.0000 | True | 105.9000 | 4628.3000 | 26.0000 | 20261116T041357Z_ablation_L1_full_minus_lag_valid_c8c942 |
| L1_full_minus_lag | 1857 | backtest_d1857 | 0.5645 | 0.8037 | 0.4121 | 0.4938 | 0.5485 | 0.8037 | -1.9090 | 246.0000 | True | 63.4100 | 4628.3000 | 64.0000 | 20261116T041505Z_ablation_L1_full_minus_lag_backtest_d1857_63a422 |
| L2_full_minus_rolling | 1885 | valid | 0.4737 | 0.8014 | 0.2918 | 0.3700 | 0.4316 | 0.8014 | 2.4470 | 2997.0000 | True | 487.5200 | 4628.3000 | 26.0000 | 20261116T042331Z_ablation_L2_full_minus_rolling_valid_33fabd |
| L2_full_minus_rolling | 1857 | backtest_d1857 | 0.5478 | 0.8092 | 0.4087 | 0.4626 | 0.5107 | 0.8092 | -3.3870 | 1325.0000 | True | 239.5000 | 4628.3000 | 64.0000 | 20261116T042738Z_ablation_L2_full_minus_rolling_backtest_d1857_2f5893 |
| L3_full_minus_calendar_snap_event | 1885 | valid | 0.8393 | 0.8122 | 0.8422 | 0.8377 | 0.8648 | 0.8122 | -2.4120 | 188.0000 | True | 55.8400 | 4628.3000 | 26.0000 | 20261116T042839Z_ablation_L3_full_minus_calendar_snap_event_valid_6f8edd |
| L3_full_minus_calendar_snap_event | 1857 | backtest_d1857 | 0.8772 | 0.8224 | 0.8776 | 0.8956 | 0.9133 | 0.8224 | -1.6020 | 149.0000 | True | 48.8000 | 4628.3000 | 64.0000 | 20261116T042933Z_ablation_L3_full_minus_calendar_snap_event_backtest_d1857_348c76 |
| L4_full_minus_price | 1885 | valid | 0.4480 | 0.7973 | 0.2526 | 0.3250 | 0.4173 | 0.7973 | -0.5120 | 234.0000 | True | 71.6600 | 4628.3000 | 26.0000 | 20261116T043049Z_ablation_L4_full_minus_price_valid_25b2df |
| L4_full_minus_price | 1857 | backtest_d1857 | 0.5690 | 0.8042 | 0.4137 | 0.4970 | 0.5613 | 0.8042 | -2.1910 | 209.0000 | True | 65.1300 | 4628.3000 | 64.0000 | 20261116T043158Z_ablation_L4_full_minus_price_backtest_d1857_7a0299 |
| M0_naive_seasonal_lag28 | 1885 | valid | 0.7246 | 1.0906 | 0.5054 | 0.5953 | 0.7071 | 1.0906 |  |  |  |  |  |  |  |
| M0_naive_seasonal_lag28 | 1857 | backtest_d1857 | 0.8594 | 1.1078 | 0.7078 | 0.7748 | 0.8471 | 1.1078 |  |  |  |  |  |  |  |
