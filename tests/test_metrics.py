"""Unit tests for src/modeling/metrics.py (CA_1 hierarchical WRMSSE).

Synthetic tests use hand-computed values. The regression fixture uses the real parquet files
and reproduces the values recorded in the modeling readiness review (§5.3).
"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.modeling.metrics import (
    PredictionGridError,
    UndefinedScaleError,
    build_wrmsse_evaluator,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def _history(rows: list[tuple[str, str, str, int, float, float]], sales_dtype: str = "float64") -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["id", "cat_id", "dept_id", "d_num", "sales", "sell_price"])
    df["store_id"] = "S1"
    df["sales"] = df["sales"].astype(sales_dtype)
    return df


def _toy_history() -> pd.DataFrame:
    """Two items, days 1..4 (origin 4), plus horizon days 5..6 that must be ignored by the builder.

    A (cat C1, dept C1_1): sales 0,2,4,2  price 1.0  -> first sale d2, diffs (2,-2), scale 4
    B (cat C1, dept C1_2): sales 1,1,3,1  price 2.0  -> first sale d1, diffs (0,2,-2), scale 8/3
    Weight window (2, 4] = days 3,4: rev A = 4+2 = 6, rev B = (3+1)*2 = 8.
    Total: 1,3,7,3 -> diffs (2,4,-4) -> scale 36/3 = 12.
    """
    rows = []
    for d, s in enumerate([0, 2, 4, 2], start=1):
        rows.append(("A", "C1", "C1_1", d, s, 1.0))
    for d, s in enumerate([1, 1, 3, 1], start=1):
        rows.append(("B", "C1", "C1_2", d, s, 2.0))
    # horizon rows (future): present in the table on purpose
    rows += [("A", "C1", "C1_1", 5, 3, 1.0), ("A", "C1", "C1_1", 6, 1, 1.0)]
    rows += [("B", "C1", "C1_2", 5, 2, 2.0), ("B", "C1", "C1_2", 6, 2, 2.0)]
    return _history(rows)


def _toy_frames():
    actual = pd.DataFrame({"id": ["A", "A", "B", "B"], "d_num": [5, 6, 5, 6], "sales": [3, 1, 2, 2]})
    pred = pd.DataFrame({"id": ["A", "A", "B", "B"], "d_num": [5, 6, 5, 6], "pred": [1.0, 1.0, 2.0, 5.0]})
    return actual, pred


class TestWRMSSE(unittest.TestCase):
    def _toy_eval(self, hist=None):
        return build_wrmsse_evaluator(hist if hist is not None else _toy_history(), origin_d=4, horizon=2, weight_window_days=2)

    def test_01_hand_computed_two_series(self) -> None:
        ev = self._toy_eval()
        self.assertAlmostEqual(ev.weights["id"]["A"], 6 / 14, delta=1e-12)
        self.assertAlmostEqual(ev.weights["id"]["B"], 8 / 14, delta=1e-12)
        self.assertAlmostEqual(ev.scales["id"]["A"], 4.0, delta=1e-12)
        self.assertAlmostEqual(ev.scales["id"]["B"], 8 / 3, delta=1e-12)
        self.assertAlmostEqual(ev.scales["total"]["TOTAL"], 12.0, delta=1e-12)

        actual, pred = _toy_frames()
        res = ev.score(pred, actual)
        # A: mse (4+0)/2 = 2 -> sqrt(2/4); B: mse (0+9)/2 = 4.5 -> sqrt(4.5/(8/3))
        item = 6 / 14 * math.sqrt(0.5) + 8 / 14 * math.sqrt(4.5 / (8 / 3))
        # total: actual (5,3) vs pred (3,6) -> mse (4+9)/2 = 6.5 -> sqrt(6.5/12); category == total
        total = math.sqrt(6.5 / 12)
        self.assertAlmostEqual(res.level_scores["item"], item, delta=1e-9)
        self.assertAlmostEqual(res.level_scores["department"], item, delta=1e-9)  # one item per dept
        self.assertAlmostEqual(res.level_scores["category"], total, delta=1e-9)
        self.assertAlmostEqual(res.level_scores["store_total"], total, delta=1e-9)
        self.assertAlmostEqual(res.wrmsse_ca1_hier, (2 * total + 2 * item) / 4, delta=1e-9)
        self.assertAlmostEqual(res.wrmsse_ca1_l12, item, delta=1e-9)
        # mean of 4 level scores, not mean over all series of all levels
        self.assertAlmostEqual(res.wrmsse_ca1_hier, float(np.mean(list(res.level_scores.values()))), delta=1e-12)

    def test_02_horizon_actuals_do_not_change_weights_or_scales(self) -> None:
        ev1 = self._toy_eval()
        hist2 = _toy_history()
        future = hist2["d_num"] > 4
        hist2.loc[future, "sales"] = 999.0
        hist2.loc[future, "sell_price"] = 77.0
        ev2 = self._toy_eval(hist2)
        for level in ev1.levels:
            pd.testing.assert_series_equal(ev1.weights[level], ev2.weights[level])
            pd.testing.assert_series_equal(ev1.scales[level], ev2.scales[level])

    def test_03_leading_zeros_do_not_change_scale(self) -> None:
        a = _history([("X", "C", "C_1", d, s, 1.0) for d, s in enumerate([2, 4, 2, 5], start=1)])
        b = _history([("X", "C", "C_1", d, s, 1.0) for d, s in enumerate([0, 0, 0, 2, 4, 2, 5], start=1)])
        sa = build_wrmsse_evaluator(a, origin_d=4, horizon=1).scales["id"]["X"]
        sb = build_wrmsse_evaluator(b, origin_d=7, horizon=1).scales["id"]["X"]
        self.assertAlmostEqual(sa, (4 + 4 + 9) / 3, delta=1e-12)
        self.assertAlmostEqual(sa, sb, delta=1e-12)

    def test_04_int16_input_matches_float64(self) -> None:
        rows = [("X", "C", "C_1", d, s, 1.0) for d, s in enumerate([0, 300, 10, 400], start=1)]
        e16 = build_wrmsse_evaluator(_history(rows, "int16"), origin_d=4, horizon=1)
        e64 = build_wrmsse_evaluator(_history(rows, "float64"), origin_d=4, horizon=1)
        expected = (290.0**2 + 390.0**2) / 2  # 118100; int16 squaring would overflow
        self.assertAlmostEqual(e16.scales["id"]["X"], expected, delta=1e-9)
        self.assertAlmostEqual(e64.scales["id"]["X"], expected, delta=1e-9)
        self.assertEqual(int((np.array([290], dtype="int16") ** 2)[0]) == 84100, False)  # documents the overflow

    def test_05_zero_weight_and_undefined_scale(self) -> None:
        rows = [("A", "C1", "C1_1", d, s, 1.0) for d, s in enumerate([1, 2, 1, 2], start=1)]
        # Z released on day 3, never sold: weight 0 and undefined scale -> contributes 0, no error.
        rows += [("Z", "C1", "C1_1", 3, 0, 1.0), ("Z", "C1", "C1_1", 4, 0, 1.0)]
        ev = build_wrmsse_evaluator(_history(rows), origin_d=4, horizon=1, weight_window_days=2)
        self.assertEqual(ev.weights["id"]["Z"], 0.0)
        self.assertTrue(np.isnan(ev.scales["id"]["Z"]))
        actual = pd.DataFrame({"id": ["A", "Z"], "d_num": [5, 5], "sales": [1, 3]})
        pred = pd.DataFrame({"id": ["A", "Z"], "d_num": [5, 5], "pred": [1.0, 0.0]})
        res = ev.score(pred, actual)
        z = res.per_series.query("level == 'item' and series == 'Z'").iloc[0]
        self.assertEqual(z["contribution"], 0.0)
        self.assertTrue(np.isfinite(res.wrmsse_ca1_hier))

        # P: first sale on the origin day only (1 point) with positive weight -> must raise.
        rows_p = rows + [("P", "C1", "C1_1", 4, 5, 1.0)]
        with self.assertRaises(UndefinedScaleError):
            build_wrmsse_evaluator(_history(rows_p), origin_d=4, horizon=1, weight_window_days=2)
        # K: constant positive history -> scale 0 with positive weight -> must raise (no 0 -> 1 swap).
        rows_k = rows + [("K", "C2", "C2_1", d, 2, 1.0) for d in range(1, 5)]
        with self.assertRaises(UndefinedScaleError):
            build_wrmsse_evaluator(_history(rows_k), origin_d=4, horizon=1, weight_window_days=2)

    def test_06_shuffled_rows_same_score_and_key_validation(self) -> None:
        ev = self._toy_eval()
        actual, pred = _toy_frames()
        base = ev.score(pred, actual).wrmsse_ca1_hier
        shuffled = ev.score(pred.sample(frac=1, random_state=1), actual.sample(frac=1, random_state=2)).wrmsse_ca1_hier
        self.assertEqual(base, shuffled)

        with self.assertRaises(PredictionGridError):  # duplicate key
            ev.score(pd.concat([pred, pred.iloc[[0]]]), actual)
        with self.assertRaises(PredictionGridError):  # missing row (incomplete grid / key mismatch)
            ev.score(pred.iloc[1:], actual)
        with self.assertRaises(PredictionGridError):  # outside horizon
            bad = pred.copy(); bad.loc[0, "d_num"] = 7
            ev.score(bad, actual)
        with self.assertRaises(PredictionGridError):  # NaN prediction
            bad = pred.copy(); bad.loc[0, "pred"] = np.nan
            ev.score(bad, actual)
        with self.assertRaises(PredictionGridError):  # incomplete grid even when keys match
            ev.score(pred.iloc[1:], actual.iloc[1:])
        sub = ev.score(pred.iloc[1:], actual.iloc[1:], allow_incomplete_grid=True)
        self.assertEqual(sub.n_missing_grid_rows, 1)
        self.assertFalse(sub.grid_complete)

    def test_07_perfect_forecast_zero_and_sum_aggregation(self) -> None:
        ev = self._toy_eval()
        actual, _ = _toy_frames()
        res = ev.score(actual.rename(columns={"sales": "pred"}), actual)
        for name, value in res.level_scores.items():
            self.assertEqual(value, 0.0, name)
        self.assertEqual(res.wrmsse_ca1_hier, 0.0)

        # Aggregation is a sum: an error of +e on A and -e on B cancels at total level only.
        pred = actual.rename(columns={"sales": "pred"}).astype({"pred": "float64"})
        pred.loc[pred["id"] == "A", "pred"] += 1.0
        pred.loc[pred["id"] == "B", "pred"] -= 1.0
        res2 = ev.score(pred, actual)
        self.assertAlmostEqual(res2.level_scores["store_total"], 0.0, delta=1e-12)
        self.assertGreater(res2.level_scores["item"], 0.0)

        # Negative predictions are clipped at 0 before aggregation.
        neg = actual.rename(columns={"sales": "pred"}).astype({"pred": "float64"})
        neg.loc[0, "pred"] = -5.0
        zero = neg.copy(); zero.loc[0, "pred"] = 0.0
        self.assertEqual(ev.score(neg, actual).wrmsse_ca1_hier, ev.score(zero, actual).wrmsse_ca1_hier)

    @unittest.skipUnless((PROCESSED / "valid.parquet").exists(), "data/processed parquet files are required")
    def test_08_regression_fixture_roll_mean_7_valid(self) -> None:
        sales_clean = pd.read_parquet(PROCESSED / "sales_clean.parquet")
        valid = pd.read_parquet(PROCESSED / "valid.parquet", columns=["id", "d_num", "sales", "roll_mean_7"])
        ev = build_wrmsse_evaluator(sales_clean, origin_d=1885)
        res = ev.score(
            valid.rename(columns={"roll_mean_7": "pred"})[["id", "d_num", "pred"]],
            valid[["id", "d_num", "sales"]],
            allow_incomplete_grid=True,  # valid.parquet lacks 26 cold-start rows (same fixture as the review)
        )
        self.assertEqual(res.n_rows, 85_346)
        self.assertEqual(res.n_missing_grid_rows, 26)
        self.assertAlmostEqual(res.wrmsse_ca1_hier, 1.0208, delta=5e-5)
        self.assertAlmostEqual(res.wrmsse_ca1_l12, 0.8816, delta=5e-5)
        self.assertEqual(len(ev.item_ids), 3049)
        for level, w in ev.weights.items():
            self.assertAlmostEqual(float(w.sum()), 1.0, delta=1e-12, msg=level)


if __name__ == "__main__":
    unittest.main()
