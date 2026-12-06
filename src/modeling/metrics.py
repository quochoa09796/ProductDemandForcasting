"""CA_1 hierarchical WRMSSE evaluator (M5 metric restricted to a single store).

Definition (M5 competition, Makridakis et al. 2022), for one series *i* with history
y_1..y_n up to the forecast origin n and horizon h:

    RMSSE_i = sqrt( (1/h) * sum_{t=n+1}^{n+h} (y_t - yhat_t)^2
                    / ( (1/(n - t0_i)) * sum_{t=t0_i+1}^{n} (y_t - y_{t-1})^2 ) )

    t0_i  = first day with non-zero sales of series i (full history, never truncated).
    w_i   = revenue of series i over days (origin - 28, origin], divided by the total revenue
            of its level. Revenue = sales * sell_price. Weights sum to 1 within each level.
    WRMSSE_level = sum_i w_i * RMSSE_i

Single-store scope (CA_1): the 12 M5 levels collapse to 4 distinct levels
(L1=L2=L3 store total, L4=L6=L8 category, L5=L7=L9 department, L10=L11=L12 item).
Each distinct level appears 3 times in the M5 average, so

    WRMSSE_CA1_hier = mean(WRMSSE_total, WRMSSE_category, WRMSSE_department, WRMSSE_item)

This is a project-specific metric. It is NOT comparable to the official 42,840-series M5
leaderboard score.

Guarantees enforced by this module:
- Weights and scales are built only from rows with d_num <= origin (horizon actuals are passed
  separately to `score`, so they cannot influence weights or scales).
- Sales are cast to float64 before differencing (int16 squares overflow when |diff| > 181).
- A series with weight > 0 and an undefined (n < 2 after first sale) or zero scale raises
  `UndefinedScaleError`. There is no silent fallback. Zero-weight series contribute exactly 0.
- Predictions and actuals are aligned on the (id, d_num) key; row order is irrelevant.
- Negative predictions are clipped at 0 before aggregation (sales cannot be negative).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

LEVELS: tuple[str, ...] = ("total", "cat_id", "dept_id", "id")
LEVEL_NAMES: dict[str, str] = {
    "total": "store_total",
    "cat_id": "category",
    "dept_id": "department",
    "id": "item",
}
TOTAL_KEY = "TOTAL"
METRIC_DEFINITION = (
    "WRMSSE_CA1_hier = mean over 4 levels (store total, category, department, item) of "
    "sum_i w_i*RMSSE_i; w_i = revenue share over (origin-28, origin]; scale = mean squared "
    "first difference from first non-zero sale to origin (float64); predictions clipped at 0 "
    "and aggregated by sum. CA_1-only, not comparable to the official M5 leaderboard."
)

_REQUIRED_HISTORY_COLS = ("id", "cat_id", "dept_id", "store_id", "d_num", "sales", "sell_price")


class UndefinedScaleError(ValueError):
    """A series with positive weight has an undefined or zero RMSSE scale."""


class PredictionGridError(ValueError):
    """Predictions/actuals do not form a valid, key-aligned forecast grid."""


@dataclass
class WRMSSEResult:
    """Scores of one forecast against one evaluator."""

    origin_d: int
    level_scores: dict[str, float]
    wrmsse_ca1_hier: float | None
    wrmsse_ca1_l12: float | None
    per_series: pd.DataFrame
    n_rows: int
    grid_complete: bool
    n_missing_grid_rows: int
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin_d": self.origin_d,
            "WRMSSE_CA1_hier": self.wrmsse_ca1_hier,
            "WRMSSE_CA1_L12": self.wrmsse_ca1_l12,
            "level_scores": dict(self.level_scores),
            "n_rows": self.n_rows,
            "grid_complete": self.grid_complete,
            "n_missing_grid_rows": self.n_missing_grid_rows,
            "notes": list(self.notes),
            "metric_definition": METRIC_DEFINITION,
        }


def _series_scales(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (scale, n_points_from_first_sale) for each row of a float64 days matrix.

    `matrix[r, j]` is the sales of series r on day j+1 (0 for days before release).
    Scale = mean of squared first differences starting at the first non-zero day.
    Rows with fewer than 2 points after the first sale get scale NaN.
    """
    if matrix.dtype != np.float64:
        raise TypeError("scale matrix must be float64 (int16 squares overflow)")
    n_series, n_days = matrix.shape
    nonzero = matrix > 0
    has_sale = nonzero.any(axis=1)
    first = np.where(has_sale, nonzero.argmax(axis=1), n_days)
    n_points = n_days - first

    d2 = np.diff(matrix, axis=1) ** 2  # d2[:, k] = (y_{k+1} - y_k)^2, k = 0..n_days-2
    k = np.arange(n_days - 1)
    mask = k[None, :] >= first[:, None]
    n_diffs = mask.sum(axis=1)
    sums = (d2 * mask).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(n_diffs >= 1, sums / np.maximum(n_diffs, 1), np.nan)
    return scale, n_points


@dataclass
class WRMSSEEvaluator:
    """Weights and scales for one forecast origin. Build with `build_wrmsse_evaluator`."""

    origin_d: int
    horizon: int
    levels: tuple[str, ...]
    hierarchy: pd.DataFrame  # index id (str) -> cat_id, dept_id (str)
    weights: dict[str, pd.Series]
    scales: dict[str, pd.Series]
    n_history_points: dict[str, pd.Series]
    weight_window_days: int

    @property
    def horizon_days(self) -> range:
        return range(self.origin_d + 1, self.origin_d + self.horizon + 1)

    @property
    def item_ids(self) -> pd.Index:
        return self.hierarchy.index

    def expected_grid(self) -> pd.DataFrame:
        """Every (id, d_num) the evaluator expects a forecast for."""
        ids = np.repeat(self.item_ids.to_numpy(), self.horizon)
        days = np.tile(np.arange(self.origin_d + 1, self.origin_d + self.horizon + 1), len(self.item_ids))
        return pd.DataFrame({"id": ids, "d_num": days})

    def _series_key(self, frame: pd.DataFrame, level: str) -> pd.Series:
        if level == "total":
            return pd.Series(TOTAL_KEY, index=frame.index)
        if level == "id":
            return frame["id"]
        return frame["id"].map(self.hierarchy[level])

    def score(
        self,
        predictions: pd.DataFrame,
        actuals: pd.DataFrame,
        *,
        pred_col: str = "pred",
        actual_col: str = "sales",
        allow_incomplete_grid: bool = False,
    ) -> WRMSSEResult:
        """Score a forecast. Both frames are keyed by (id, d_num); row order is irrelevant.

        `allow_incomplete_grid=True` permits a subset of the expected ids x horizon grid
        (both frames must still cover exactly the same keys). The number of missing rows is
        reported in the result. It exists only to reproduce evaluations on datasets that
        legitimately lack rows; model-selection runs should use the complete grid.
        """
        pred = _validate_keyed_frame(predictions, pred_col, "predictions")
        act = _validate_keyed_frame(actuals, actual_col, "actuals")

        for name, frame in (("predictions", pred), ("actuals", act)):
            bad_days = ~frame["d_num"].isin(list(self.horizon_days))
            if bad_days.any():
                raise PredictionGridError(
                    f"{name} contain {int(bad_days.sum())} rows outside the horizon "
                    f"d_{self.origin_d + 1}..d_{self.origin_d + self.horizon}"
                )
            unknown = set(frame["id"].unique()) - set(self.item_ids)
            if unknown:
                raise PredictionGridError(
                    f"{name} contain {len(unknown)} ids unknown at origin d_{self.origin_d}, "
                    f"e.g. {sorted(unknown)[:3]}"
                )

        merged = act.merge(pred, on=["id", "d_num"], how="outer", indicator=True, validate="one_to_one")
        if (merged["_merge"] != "both").any():
            n_only_act = int((merged["_merge"] == "left_only").sum())
            n_only_pred = int((merged["_merge"] == "right_only").sum())
            raise PredictionGridError(
                f"prediction/actual keys differ: {n_only_act} actual rows without prediction, "
                f"{n_only_pred} prediction rows without actual"
            )
        merged = merged.drop(columns="_merge")

        n_expected = len(self.item_ids) * self.horizon
        n_missing = n_expected - len(merged)
        notes: list[str] = []
        if n_missing:
            if not allow_incomplete_grid:
                raise PredictionGridError(
                    f"incomplete forecast grid: {len(merged)} of {n_expected} (id, d_num) rows "
                    "present; pass allow_incomplete_grid=True only to reproduce a known subset"
                )
            notes.append(f"incomplete grid: {n_missing} of {n_expected} rows missing (explicitly allowed)")

        y = merged[actual_col].astype("float64")
        yhat = merged[pred_col].astype("float64").clip(lower=0.0)
        if (merged[pred_col].astype("float64") < 0).any():
            notes.append("negative predictions clipped at 0")
        base = pd.DataFrame({"id": merged["id"], "d_num": merged["d_num"], "y": y, "yhat": yhat})

        level_scores: dict[str, float] = {}
        per_series_parts: list[pd.DataFrame] = []
        for level in self.levels:
            key = self._series_key(base, level)
            agg = base.assign(series=key.to_numpy()).groupby(["series", "d_num"], sort=False)[["y", "yhat"]].sum()
            mse = ((agg["y"] - agg["yhat"]) ** 2).groupby(level="series").mean()
            w = self.weights[level]
            s = self.scales[level]
            positive = w.index[w > 0]
            missing_positive = positive.difference(mse.index)
            if len(missing_positive):
                raise PredictionGridError(
                    f"level {level!r}: {len(missing_positive)} positive-weight series have no rows "
                    f"(e.g. {list(missing_positive[:3])})"
                )
            mse = mse.reindex(w.index)
            with np.errstate(invalid="ignore", divide="ignore"):
                rmsse = np.sqrt(mse / s)
            contrib = pd.Series(0.0, index=w.index)
            contrib[positive] = w[positive] * rmsse[positive]
            if not np.isfinite(contrib.to_numpy()).all():
                raise UndefinedScaleError(f"level {level!r}: non-finite contribution for a positive-weight series")
            level_scores[LEVEL_NAMES[level]] = float(contrib.sum())
            per_series_parts.append(
                pd.DataFrame(
                    {
                        "level": LEVEL_NAMES[level],
                        "series": w.index,
                        "weight": w.to_numpy(),
                        "scale": s.to_numpy(),
                        "mse": mse.to_numpy(),
                        "rmsse": rmsse.to_numpy(),
                        "contribution": contrib.to_numpy(),
                    }
                )
            )

        is_default = tuple(self.levels) == LEVELS
        hier = float(np.mean(list(level_scores.values()))) if is_default else None
        l12 = level_scores.get("item")
        return WRMSSEResult(
            origin_d=self.origin_d,
            level_scores=level_scores,
            wrmsse_ca1_hier=hier,
            wrmsse_ca1_l12=l12,
            per_series=pd.concat(per_series_parts, ignore_index=True),
            n_rows=len(merged),
            grid_complete=n_missing == 0,
            n_missing_grid_rows=int(n_missing),
            notes=notes,
        )


def _validate_keyed_frame(frame: pd.DataFrame, value_col: str, name: str) -> pd.DataFrame:
    missing = [c for c in ("id", "d_num", value_col) if c not in frame.columns]
    if missing:
        raise PredictionGridError(f"{name} missing columns {missing}")
    out = pd.DataFrame(
        {
            "id": frame["id"].astype(str).to_numpy(),
            "d_num": frame["d_num"].astype("int64").to_numpy(),
            value_col: frame[value_col].astype("float64").to_numpy(),
        }
    )
    if out.duplicated(["id", "d_num"]).any():
        raise PredictionGridError(f"{name} contain {int(out.duplicated(['id', 'd_num']).sum())} duplicate (id, d_num) keys")
    if not np.isfinite(out[value_col].to_numpy()).all():
        raise PredictionGridError(f"{name} column {value_col!r} contains NaN or Inf")
    return out


def build_wrmsse_evaluator(
    sales_clean: pd.DataFrame,
    origin_d: int,
    levels: tuple[str, ...] = LEVELS,
    *,
    horizon: int = 28,
    weight_window_days: int = 28,
) -> WRMSSEEvaluator:
    """Build weights and scales from history with d_num <= origin_d.

    `sales_clean` is the long table from `data/processed/sales_clean.parquet` (pre-release rows
    removed, one row per (id, d_num)). Rows after the origin are dropped before any computation,
    so passing the full table is safe.
    """
    unknown_levels = [lv for lv in levels if lv not in LEVELS]
    if unknown_levels or len(set(levels)) != len(levels):
        raise ValueError(f"levels must be distinct values from {LEVELS}, got {levels}")
    missing = [c for c in _REQUIRED_HISTORY_COLS if c not in sales_clean.columns]
    if missing:
        raise KeyError(f"sales_clean missing columns {missing}")
    if sales_clean["store_id"].nunique() != 1:
        raise ValueError("evaluator supports a single store; the 4-level hierarchy is only valid then")

    hist = sales_clean.loc[sales_clean["d_num"] <= origin_d, list(_REQUIRED_HISTORY_COLS)].copy()
    if hist.empty:
        raise ValueError(f"no history at or before origin d_{origin_d}")
    for col in ("id", "cat_id", "dept_id"):
        hist[col] = hist[col].astype(str)
    if hist.duplicated(["id", "d_num"]).any():
        raise ValueError("sales_clean has duplicate (id, d_num) keys")
    hist["d_num"] = hist["d_num"].astype("int64")
    hist["sales"] = hist["sales"].astype("float64")
    hist["sell_price"] = hist["sell_price"].astype("float64")
    if (hist["sales"] < 0).any() or not np.isfinite(hist[["sales", "sell_price"]].to_numpy()).all():
        raise ValueError("history has negative sales or non-finite sales/prices")

    hierarchy = hist.groupby("id")[["cat_id", "dept_id"]].agg(lambda s: s.unique())
    for col in ("cat_id", "dept_id"):
        if hierarchy[col].map(len).ne(1).any():
            raise ValueError(f"id -> {col} mapping is not unique")
        hierarchy[col] = hierarchy[col].map(lambda a: a[0])
    hierarchy = hierarchy.sort_index()
    ids = hierarchy.index

    # Dense float64 sales matrix (ids x days 1..origin); pre-release days are 0 sales.
    row = ids.get_indexer(hist["id"])
    sales_mat = np.zeros((len(ids), origin_d), dtype=np.float64)
    sales_mat[row, hist["d_num"].to_numpy() - 1] = hist["sales"].to_numpy()

    in_window = hist["d_num"] > origin_d - weight_window_days
    revenue = (hist.loc[in_window, "sales"] * hist.loc[in_window, "sell_price"]).groupby(hist.loc[in_window, "id"]).sum()
    revenue = revenue.reindex(ids, fill_value=0.0)

    weights: dict[str, pd.Series] = {}
    scales: dict[str, pd.Series] = {}
    n_points: dict[str, pd.Series] = {}
    for level in levels:
        if level == "id":
            keys = pd.Index(ids)
            mat, rev = sales_mat, revenue
        else:
            group = pd.Series(TOTAL_KEY, index=ids) if level == "total" else hierarchy[level]
            keys = pd.Index(sorted(group.unique()))
            codes = keys.get_indexer(group.to_numpy())
            mat = np.zeros((len(keys), origin_d), dtype=np.float64)
            np.add.at(mat, codes, sales_mat)
            rev = revenue.groupby(group.to_numpy()).sum().reindex(keys)
        total_rev = float(rev.sum())
        if total_rev <= 0:
            raise ValueError(f"level {level!r}: zero total revenue in the weight window")
        w = pd.Series(rev.to_numpy() / total_rev, index=keys, name="weight")
        sc, npts = _series_scales(mat)
        s = pd.Series(sc, index=keys, name="scale")
        bad = (w > 0) & ~(s > 0)  # NaN (undefined) or 0 scale
        if bad.any():
            raise UndefinedScaleError(
                f"level {level!r}: {int(bad.sum())} positive-weight series have undefined or zero scale "
                f"(e.g. {list(s.index[bad][:3])}); no fallback is applied"
            )
        weights[level], scales[level] = w, s
        n_points[level] = pd.Series(npts, index=keys, name="n_points")

    return WRMSSEEvaluator(
        origin_d=int(origin_d),
        horizon=int(horizon),
        levels=tuple(levels),
        hierarchy=hierarchy,
        weights=weights,
        scales=scales,
        n_history_points=n_points,
        weight_window_days=int(weight_window_days),
    )
