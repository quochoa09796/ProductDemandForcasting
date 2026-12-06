"""Tests for src/modeling/error_analysis.py."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.modeling.error_analysis import analyze, demand_classes
from src.modeling.metrics import build_wrmsse_evaluator


def _sales(item: str, values: list[float], dept: str = "C_1") -> pd.DataFrame:
    n = len(values)
    return pd.DataFrame({"id": item, "cat_id": "C", "dept_id": dept, "store_id": "S", "d_num": np.arange(1, n + 1),
                         "sales": values, "sell_price": 1.0})


class TestDemandClasses(unittest.TestCase):
    def test_hand_classes_and_history_only(self) -> None:
        smooth = [5, 6, 5, 6, 5, 6, 5, 6, 5, 6]          # ADI 1, CV2 small
        intermittent = [0, 0, 4, 0, 0, 4, 0, 4, 0, 0, 4, 0, 4]  # ADI 13/5 = 2.6, CV2 0
        few = [0, 0, 1, 0, 0, 0, 0, 0, 0, 1]             # 2 non-zero days < 5
        sc = pd.concat([_sales("S", smooth), _sales("I", intermittent), _sales("F", few)])
        cls = demand_classes(sc, origin_d=13)
        self.assertEqual(cls["S"], "smooth")
        self.assertEqual(cls["I"], "intermittent")
        self.assertEqual(cls["F"], "too_few_nonzero")
        # Future rows (d > origin) must not change the classification.
        future = _sales("F", few + [0, 0, 0] + [9] * 20)  # days 14.. are after the origin
        cls2 = demand_classes(pd.concat([_sales("S", smooth), _sales("I", intermittent), future]), origin_d=13)
        self.assertEqual(cls2["F"], "too_few_nonzero")


class TestAnalyze(unittest.TestCase):
    def test_bias_horizon_and_contribution(self) -> None:
        hist = pd.concat([_sales("A", [1, 2, 1, 2, 1, 2]), _sales("B", [3, 1, 3, 1, 3, 1], dept="C_2")])
        ev = build_wrmsse_evaluator(hist, origin_d=6, horizon=2, weight_window_days=2)
        actuals = pd.DataFrame({"id": ["A", "A", "B", "B"], "d_num": [7, 8, 7, 8], "sales": [1.0, 2.0, 3.0, 1.0]})
        pred = actuals.rename(columns={"sales": "pred"}).assign(pred=lambda d: d["pred"] + 1.0)
        res = ev.score(pred, actuals)
        a = analyze(pred, actuals, ev, res, hist)
        self.assertAlmostEqual(a["store_bias"]["bias_units"], 4.0)
        self.assertAlmostEqual(a["store_bias"]["bias_pct"], 100 * 4 / 7)
        self.assertEqual(list(a["by_horizon"]["h"]), [1, 2])
        self.assertAlmostEqual(a["wrmsse_contribution"]["item_wrmsse"], res.level_scores["item"])
        self.assertEqual(a["zero_calibration"]["actual_zero_share"], 0.0)


if __name__ == "__main__":
    unittest.main()
