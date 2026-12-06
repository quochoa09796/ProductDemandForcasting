"""Static checks that Modeling_pipeline.ipynb stays a thin, safe orchestration layer."""

from __future__ import annotations

import unittest
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "Modeling_pipeline.ipynb"


class TestModelingNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nb = nbformat.read(NB, as_version=4)
        nbformat.validate(cls.nb)
        cls.code = "\n".join(c.source for c in cls.nb.cells if c.cell_type == "code")

    def test_no_obsolete_logic_or_paths(self) -> None:
        for forbidden in ("def compute_wrmsse", "pickle.dump", "lgbm_demand_model.pkl", "model_metrics.json",
                          "np.diff(", "LGBMRegressor", 'read_parquet(PROCESSED / "test.parquet")'):
            self.assertNotIn(forbidden, self.code, forbidden)

    def test_uses_modules_and_contract(self) -> None:
        for required in ("load_feature_rows", "build_wrmsse_evaluator", "run_baselines", "run_experiment", "analyze"):
            self.assertIn(required, self.code, required)

    def test_test_flag_defaults_false_and_guards_test(self) -> None:
        self.assertIn("FINAL_TEST_EVAL = False", self.nb.cells[2].source)
        self.assertIn("if FINAL_TEST_EVAL:", self.code)

    def test_no_stale_outputs_with_obsolete_numbers(self) -> None:
        for cell in self.nb.cells:
            for out in cell.get("outputs", []):
                text = str(out)
                self.assertNotIn("0.8599", text)
                self.assertNotIn("0.9476", text)


if __name__ == "__main__":
    unittest.main()
