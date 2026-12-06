"""Tests for baselines (no future information), the Test gate and run persistence."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.modeling.baselines import BASELINE_NAMES, make_baseline_forecasts
from src.modeling.evaluation import origin_context
from src.modeling.persistence import new_run_dir, write_json
from src.modeling.protocol import (
    FINAL_TEST_EVAL,
    TEST_ORIGIN_D,
    VALID_ORIGIN_D,
    TestSetLockedError,
    horizon_actuals,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
HAS_DATA = (PROCESSED / "sales_clean.parquet").exists()


def _toy_sales(values: list[float], start_d: int = 1, item: str = "A") -> pd.DataFrame:
    return pd.DataFrame({"id": item, "d_num": np.arange(start_d, start_d + len(values)), "sales": values})


class TestBaselineFormulas(unittest.TestCase):
    def test_hand_values_on_toy_series(self) -> None:
        values = list(range(1, 41))  # sales on day d = d, days 1..40
        origin = 40
        f = make_baseline_forecasts(_toy_sales(values), origin, horizon=28)
        self.assertEqual(len(f), 28)
        h1 = f[f["d_num"] == 41].iloc[0]
        h28 = f[f["d_num"] == 68].iloc[0]
        self.assertEqual(h1["zero"], 0.0)
        self.assertEqual(h1["lag28_naive"], 13.0)  # day 41-28
        self.assertEqual(h28["lag28_naive"], 40.0)  # day 68-28 = origin
        self.assertEqual(h1["seasonal_naive_7"], 34.0)  # origin-7+1
        self.assertEqual(f[f["d_num"] == 48].iloc[0]["seasonal_naive_7"], 34.0)  # repeats weekly
        self.assertEqual(h1["ma28_flat"], np.mean(range(13, 41)))
        self.assertEqual(h28["ma28_flat"], h1["ma28_flat"])
        self.assertEqual(h1["roll_mean_7_lag28"], np.mean(range(7, 14)))  # days 41-34..41-28
        self.assertEqual(h28["roll_mean_7_lag28"], np.mean(range(34, 41)))

    def test_pre_release_handling(self) -> None:
        # Item released on day 30: lag28 at day 41 reads day 13 (pre-release) -> 0
        f = make_baseline_forecasts(_toy_sales([5.0] * 11, start_d=30), 40, horizon=28)
        self.assertEqual(f[f["d_num"] == 41].iloc[0]["lag28_naive"], 0.0)
        self.assertEqual(f.iloc[0]["ma28_flat"], 5.0)  # mean over released days only

    def test_no_future_information_toy(self) -> None:
        values = [float(v % 5) for v in range(1, 61)]
        base = make_baseline_forecasts(_toy_sales(values), 40, horizon=28)
        perturbed = values[:40] + [999.0] * 20
        again = make_baseline_forecasts(_toy_sales(perturbed), 40, horizon=28)
        pd.testing.assert_frame_equal(base, again)


@unittest.skipUnless(HAS_DATA, "data/processed parquet files are required")
class TestBaselinesOnRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sc = pd.read_parquet(PROCESSED / "sales_clean.parquet")
        cls.valid = pd.read_parquet(PROCESSED / "valid.parquet", columns=["id", "d_num", "lag_28", "roll_mean_7"])

    def test_full_grid_and_no_future_information(self) -> None:
        f = make_baseline_forecasts(self.sc, VALID_ORIGIN_D)
        self.assertEqual(len(f), 3049 * 28)
        self.assertFalse(f.duplicated(["id", "d_num"]).any())
        self.assertTrue(np.isfinite(f[list(BASELINE_NAMES)].to_numpy()).all())
        sc2 = self.sc.copy()
        sc2.loc[sc2["d_num"] > VALID_ORIGIN_D, "sales"] = 999
        pd.testing.assert_frame_equal(f, make_baseline_forecasts(sc2, VALID_ORIGIN_D))

    def test_matches_feature_columns(self) -> None:
        f = make_baseline_forecasts(self.sc, VALID_ORIGIN_D)
        v = self.valid.assign(id=self.valid["id"].astype(str)).merge(f, on=["id", "d_num"], how="left", validate="one_to_one")
        np.testing.assert_allclose(v["lag28_naive"], v["lag_28"], atol=1e-6)
        np.testing.assert_allclose(v["roll_mean_7_lag28"], v["roll_mean_7"], atol=1e-4)


class TestTestGate(unittest.TestCase):
    def test_default_flag_is_false(self) -> None:
        self.assertIs(FINAL_TEST_EVAL, False)

    def test_gate_toy(self) -> None:
        sc = pd.DataFrame({"id": "A", "d_num": np.arange(1, 1942), "sales": 1})
        with self.assertRaises(TestSetLockedError):
            horizon_actuals(sc, TEST_ORIGIN_D)
        with self.assertRaises(TestSetLockedError):
            horizon_actuals(sc, 1900)  # partially overlaps Test
        self.assertEqual(len(horizon_actuals(sc, VALID_ORIGIN_D)), 28)
        self.assertEqual(len(horizon_actuals(sc, TEST_ORIGIN_D, final_test_eval=True)), 28)

    @unittest.skipUnless(HAS_DATA, "data/processed parquet files are required")
    def test_origin_context_locked(self) -> None:
        sc = pd.read_parquet(PROCESSED / "sales_clean.parquet")
        with self.assertRaises(TestSetLockedError):
            origin_context(sc, TEST_ORIGIN_D)
        ev, act = origin_context(sc, VALID_ORIGIN_D)
        self.assertEqual(len(act), 3049 * 28)
        self.assertEqual(int(act["d_num"].max()), 1913)


class TestPersistence(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "data").mkdir()
        (self.tmp / "data" / "calendar.csv").write_text("x")
        (self.tmp / "requirements.txt").write_text("x")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def test_unique_run_dirs_and_legacy_guard(self) -> None:
        ids = {new_run_dir("unit", self.tmp)[0] for _ in range(5)}
        self.assertEqual(len(ids), 5)
        for rid in ids:
            self.assertTrue((self.tmp / "models" / "runs" / rid).is_dir())
        (self.tmp / "reports").mkdir()
        with self.assertRaises(PermissionError):
            write_json(self.tmp / "reports" / "model_metrics.json", {"a": 1}, self.tmp)


if __name__ == "__main__":
    unittest.main()
