# Model-selection protocol (declared before results were used)

Recorded 2026-11-16, after the objectives study finished and **before** the ablation and
training-window results were available.

1. Ranking metric for every study: mean `WRMSSE_CA1_hier` over the two development origins
   d_1885 (Validation, d_1886..d_1913) and d_1857 (Easter backtest, d_1858..d_1885).
   Lower is better. Both are selection scores (early stopping on the scored window).
2. Each study varies one factor around `configs/lgbm_base.yaml` (Tweedie 1.1, all history, 48 features).
3. Final candidate = winner of each study combined. A confirmation run of that combination at both
   origins is required. If its mean hier is worse than the best single tested variant, the best single
   tested variant becomes the final configuration instead.
4. Fixed iteration count for the refit = `best_iteration` of the final configuration at origin d_1885
   (the development origin closest to Test). The refit adds 28 days (+1.5% rows), so no scaling is applied.
5. Test (d_1914..d_1941) is not read for any of the above.

Observed before this note was written: objectives study only. Poisson ranked first (0.5055) vs
Tweedie 1.1 (0.5080): a 0.5% gap, with Tweedie 1.1 better at d_1885 and Poisson better at d_1857.
The rule is applied as written; the gap is reported as inconclusive.
