"""Analytical baseline forecasts that use only history at or before the forecast origin.

All baselines are computed from `sales_clean` restricted to d_num <= origin_d, on a dense
ids x days float64 matrix (NaN before an item's release). For origin T and h = 1..28:

- zero:                yhat = 0
- lag28_naive (M0):    yhat(T+h) = y(T+h-28)                      (always <= T)
- seasonal_naive_7:    yhat(T+h) = y(T-7 + ((h-1) mod 7) + 1)      (last week repeated)
- ma28_flat:           yhat(T+h) = mean(y(T-27..T))                (same value for all h)
- roll_mean_7_lag28:   yhat(T+h) = mean(y(T+h-34..T+h-28))         (the `roll_mean_7` feature:
                       a 7-day mean that slides with the target day, lagged 28 days; it is NOT
                       "the mean of the last 7 days before the origin")

Pre-release days: lag/seasonal baselines read them as 0 (prepare_data guarantees pre-release
sales are 0); mean baselines average only released days (same as the feature's min_periods=1).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.features.build_features import HORIZON_DAYS

BASELINE_NAMES: tuple[str, ...] = (
    "zero",
    "lag28_naive",
    "seasonal_naive_7",
    "ma28_flat",
    "roll_mean_7_lag28",
)


def _history_matrix(sales_clean: pd.DataFrame, origin_d: int) -> tuple[pd.Index, np.ndarray]:
    hist = sales_clean.loc[sales_clean["d_num"] <= origin_d, ["id", "d_num", "sales"]]
    ids = pd.Index(sorted(hist["id"].astype(str).unique()))
    mat = np.full((len(ids), origin_d), np.nan, dtype=np.float64)
    mat[ids.get_indexer(hist["id"].astype(str)), hist["d_num"].to_numpy(dtype=np.int64) - 1] = hist["sales"].to_numpy(dtype=np.float64)
    return ids, mat


def _col(day: int) -> int:
    return day - 1


def make_baseline_forecasts(
    sales_clean: pd.DataFrame,
    origin_d: int,
    *,
    horizon: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """Return [id, d_num, <one column per baseline>] for the full ids x horizon grid."""
    if horizon > 28:
        raise ValueError("lag28_naive needs horizon <= 28 to stay at or before the origin")
    ids, mat = _history_matrix(sales_clean, origin_d)
    if origin_d < 34:  # roll_mean_7_lag28 at h=1 reads day origin+1-34
        raise ValueError("baselines need origin_d >= 34")
    filled = np.nan_to_num(mat, nan=0.0)

    days = np.arange(origin_d + 1, origin_d + horizon + 1)
    n_ids, n_h = len(ids), len(days)
    out = {name: np.zeros((n_ids, n_h)) for name in BASELINE_NAMES}

    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        ma28 = np.nanmean(mat[:, _col(origin_d - 27): _col(origin_d) + 1], axis=1)
        for j, t in enumerate(days):
            h = t - origin_d
            out["lag28_naive"][:, j] = filled[:, _col(t - 28)]
            out["seasonal_naive_7"][:, j] = filled[:, _col(origin_d - 7 + ((h - 1) % 7) + 1)]
            out["ma28_flat"][:, j] = ma28
            out["roll_mean_7_lag28"][:, j] = np.nanmean(mat[:, _col(t - 34): _col(t - 28) + 1], axis=1)
    for name in ("ma28_flat", "roll_mean_7_lag28"):
        out[name] = np.nan_to_num(out[name], nan=0.0)  # all-NaN window = item not yet released -> 0 sales

    frame = pd.DataFrame({"id": np.repeat(ids.to_numpy(), n_h), "d_num": np.tile(days, n_ids)})
    for name in BASELINE_NAMES:
        frame[name] = out[name].reshape(-1)
    return frame


def evaluate_baselines(baselines: pd.DataFrame, actuals: pd.DataFrame, evaluator) -> pd.DataFrame:
    """Score every baseline column with a WRMSSE evaluator; one row per baseline."""
    rows = []
    for name in BASELINE_NAMES:
        res = evaluator.score(baselines[["id", "d_num", name]].rename(columns={name: "pred"}), actuals)
        rows.append({"model": f"baseline:{name}", **res.level_scores, "WRMSSE_CA1_hier": res.wrmsse_ca1_hier})
    return pd.DataFrame(rows)
