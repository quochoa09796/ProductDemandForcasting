# Final one-time Test evaluation (origin d_1913, horizon d_1914..d_1941)

Model run: `20261116T045139Z_lgbm_final_test_d2f7bc`, fixed 743 boosting rounds, refit on d_71..d_1913.

These are Test results. They were not used for any selection and must not be used for further tuning.

| model | store_total | category | department | item | WRMSSE_CA1_hier |
|---|---|---|---|---|---|
| lgbm:lgbm_final | 0.3525 | 0.4356 | 0.4786 | 0.7981 | 0.5162 |
| baseline:zero | 5.6268 | 5.1937 | 4.8864 | 1.3147 | 4.2554 |
| baseline:lag28_naive | 0.5006 | 0.5581 | 0.6039 | 1.1006 | 0.6908 |
| baseline:seasonal_naive_7 | 0.4725 | 0.5362 | 0.5829 | 1.0476 | 0.6598 |
| baseline:ma28_flat | 1.0811 | 1.0544 | 1.0353 | 0.8317 | 1.0006 |
| baseline:roll_mean_7_lag28 | 1.1025 | 1.0740 | 1.0570 | 0.8892 | 1.0307 |

Store bias: -4.88% | fallback rows: 0 | grid complete: True
