"""The final Test evaluation must be explicitly unlocked, gated by readiness, and one-time only."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

from src.modeling.final import LOCK_NAME, REPORT_DIR, final_test_evaluation, readiness
from src.modeling.protocol import TestSetLockedError


class TestFinalGate(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "data").mkdir()
        (self.tmp / "data" / "calendar.csv").write_text("x")
        (self.tmp / "requirements.txt").write_text("x")
        (self.tmp / REPORT_DIR).mkdir(parents=True)
        (self.tmp / "configs").mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def test_locked_without_flag(self) -> None:
        with self.assertRaises(TestSetLockedError):
            final_test_evaluation(final_test_eval=False, root=self.tmp)

    def test_readiness_blocks_without_evidence(self) -> None:
        r = readiness(self.tmp)
        self.assertFalse(r["ready"])
        self.assertIn("selection_recorded", r["blockers"])
        self.assertIn("final_config_present", r["blockers"])
        with self.assertRaises(RuntimeError):
            final_test_evaluation(final_test_eval=True, root=self.tmp)

    def test_lock_and_early_stopping_config_block(self) -> None:
        (self.tmp / REPORT_DIR / LOCK_NAME).write_text("done")
        (self.tmp / "configs" / "lgbm_final.yaml").write_text(
            yaml.safe_dump({"origin_d": 1913, "final_test_eval": False, "num_boost_round": 500, "early_stopping_rounds": 100})
        )
        r = readiness(self.tmp)
        self.assertIn("test_already_evaluated", r["blockers"])
        self.assertIn("final_config_fixed_iterations", r["blockers"])


    def test_train_refuses_test_origin_after_lock(self) -> None:
        from src.modeling.train import run_experiment

        (self.tmp / REPORT_DIR / LOCK_NAME).write_text("done")
        cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "lgbm_final.yaml").read_text())
        cfg["final_test_eval"] = True  # what a saved final-run config.yaml contains
        with self.assertRaises(TestSetLockedError):
            run_experiment(cfg, rows=None, sales_clean=None, root=self.tmp)


if __name__ == "__main__":
    unittest.main()
