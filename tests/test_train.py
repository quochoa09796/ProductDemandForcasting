"""Smoke, determinism and protocol tests for src/modeling/train.py (3 SKUs x 200 days)."""

from __future__ import annotations

import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.modeling.protocol import TestSetLockedError
from src.modeling.train import apply_overrides, load_config, origin_frames, resolved_params, run_experiment

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CONFIG = ROOT / "configs" / "lgbm_base.yaml"
SKUS = ["FOODS_3_090_CA_1_evaluation", "HOBBIES_1_001_CA_1_evaluation", "FOODS_3_595_CA_1_evaluation"]  # last = cold-start


@unittest.skipUnless((PROCESSED / "train.parquet").exists(), "data/processed parquet files are required")
class TestTrainSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        parts = [pd.read_parquet(PROCESSED / f) for f in ("train.parquet", "valid.parquet")]
        rows = pd.concat(parts, ignore_index=True)
        cls.rows = rows[rows["id"].isin(SKUS) & (rows["d_num"] > 1885 - 200)].reset_index(drop=True)
        sc = pd.read_parquet(PROCESSED / "sales_clean.parquet")
        cls.sc = sc[sc["id"].isin(SKUS)].reset_index(drop=True)
        cls.cfg = load_config(CONFIG, {"num_boost_round": 60, "early_stopping_rounds": 10, "lgbm_params.num_threads": 2,
                                       "lgbm_params.min_data_in_leaf": 5, "lgbm_params.num_leaves": 7})

    def _run(self):
        return run_experiment(self.cfg, rows=self.rows, sales_clean=self.sc, save=False)

    def test_smoke_end_to_end_and_determinism(self) -> None:
        t0 = time.perf_counter()
        a = self._run()
        self.assertLess(time.perf_counter() - t0, 30)
        m = a["metrics"]
        self.assertTrue(np.isfinite(m["WRMSSE_CA1_hier"]))
        self.assertEqual(m["n_rows"], 3 * 28)
        self.assertTrue(m["grid_complete"])
        self.assertEqual(m["n_fallback_rows"], 26)  # cold-start rows d_1886..d_1911 have no feature row
        self.assertEqual(m["fallback_ids"], ["FOODS_3_595_CA_1_evaluation"])
        self.assertGreaterEqual(float(a["predictions"]["pred"].min()), 0.0)

        b = self._run()
        pa = a["predictions"].sort_values(["id", "d_num"])["pred"].to_numpy()
        pb = b["predictions"].sort_values(["id", "d_num"])["pred"].to_numpy()
        self.assertTrue(np.array_equal(pa, pb), "two identical runs must give bit-identical predictions")
        self.assertEqual(a["metrics"]["WRMSSE_CA1_hier"], b["metrics"]["WRMSSE_CA1_hier"])

    def test_bagging_enabled_and_params_resolved(self) -> None:
        p = resolved_params(self._run()["booster"])
        self.assertEqual(p["bagging_freq"], "1")
        self.assertEqual(p["bagging_fraction"], "0.8")
        self.assertEqual(p["deterministic"], "1")
        self.assertEqual(p["objective"], "tweedie")
        self.assertEqual(p["metric"], "tweedie")

    def test_origin_frames_respect_origin(self) -> None:
        for window in ("all", 30):
            tr, ev = origin_frames(self.rows, 1857, window)
            self.assertLessEqual(int(tr["d_num"].max()), 1857)
            self.assertEqual(int(ev["d_num"].min()), 1858)
            self.assertEqual(int(ev["d_num"].max()), 1885)
        tr, _ = origin_frames(self.rows, 1885, 30)
        self.assertEqual(int(tr["d_num"].min()), 1856)


class TestTrainProtocol(unittest.TestCase):
    def test_test_origin_locked(self) -> None:
        with self.assertRaises(TestSetLockedError):
            load_config(CONFIG, {"origin_d": 1913})

    def test_invalid_ablation_and_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_config(CONFIG, {"ablation_experiment": "M0_naive_seasonal_lag28"})  # analytical, not lgbm
        with self.assertRaises(ValueError):
            load_config(CONFIG, {"training_window": "1y"})

    def test_overrides_do_not_mutate(self) -> None:
        base = {"a": {"b": 1}}
        out = apply_overrides(base, {"a.b": 2})
        self.assertEqual(base["a"]["b"], 1)
        self.assertEqual(out["a"]["b"], 2)


if __name__ == "__main__":
    unittest.main()
