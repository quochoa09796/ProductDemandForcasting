"""CP5: readiness gate, refit on Train+Validation, one-time Test evaluation.

    python -m src.modeling.final --readiness                       # checks only, never touches Test
    python -m src.modeling.final --final-test-eval                 # refit + one-time Test evaluation

The final configuration (configs/lgbm_final.yaml) is frozen from CP4 results and must contain a
fixed `num_boost_round` with `early_stopping_rounds: null`. The refit uses rows d_71..d_1913
(origin 1913); Test rows d_1914..d_1941 are only predicted and scored. A lock file
`reports/modeling/FINAL_TEST_EVALUATED.lock` makes a second Test evaluation fail.
"""

from __future__ import annotations

import argparse
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.data.prepare_data import find_project_root
from src.modeling.error_analysis import analyze_run
from src.modeling.evaluation import run_baselines
from src.modeling.persistence import markdown_table, read_json, write_json
from src.modeling.protocol import TEST_ORIGIN_D, require_final_test_eval
from src.modeling.train import run_experiment, validate_config

FINAL_CONFIG = Path("configs") / "lgbm_final.yaml"
REPORT_DIR = Path("reports") / "modeling"
LOCK_NAME = "FINAL_TEST_EVALUATED.lock"
REQUIRED_STUDIES = ("objectives", "ablation", "windows")


def readiness(root: Path | None = None) -> dict[str, Any]:
    root = find_project_root(root)
    checks: dict[str, Any] = {}
    suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_metrics")
    res = unittest.TextTestRunner(verbosity=0).run(suite)
    checks["metric_tests_passed"] = res.wasSuccessful() and res.testsRun >= 8 and not res.skipped
    checks["metric_tests_run"] = res.testsRun
    for study in REQUIRED_STUDIES:
        checks[f"study_{study}_present"] = (root / REPORT_DIR / f"{study}.json").exists()
    sel_file = root / REPORT_DIR / "selection.json"
    checks["selection_recorded"] = sel_file.exists()
    cfg = yaml.safe_load((root / FINAL_CONFIG).read_text()) if (root / FINAL_CONFIG).exists() else None
    checks["final_config_present"] = cfg is not None
    if cfg is not None:
        checks["final_config_fixed_iterations"] = cfg.get("early_stopping_rounds") is None and int(cfg.get("num_boost_round", 0)) > 0
        checks["final_config_origin_is_test_origin"] = int(cfg.get("origin_d", -1)) == TEST_ORIGIN_D
        checks["final_config_test_flag_false_on_disk"] = cfg.get("final_test_eval") is False
    if checks["selection_recorded"]:
        sel = read_json(sel_file)
        checks["selection_used_test"] = bool(sel.get("used_test", True))
        checks["selection"] = sel
    checks["test_already_evaluated"] = (root / REPORT_DIR / LOCK_NAME).exists()
    blockers = [k for k, v in checks.items() if (k.endswith(("_passed", "_present", "_recorded", "_iterations", "_test_origin", "_false_on_disk")) and v is not True)
                or (k in ("selection_used_test", "test_already_evaluated") and v is not False)]
    checks["blockers"] = blockers
    checks["ready"] = not blockers
    return checks


def final_test_evaluation(*, final_test_eval: bool, root: Path | None = None) -> dict[str, Any]:
    require_final_test_eval(final_test_eval, "final refit and Test evaluation")
    root = find_project_root(root)
    ready = readiness(root)
    if not ready["ready"]:
        raise RuntimeError(f"readiness failed, blockers: {ready['blockers']}")
    lock = root / REPORT_DIR / LOCK_NAME

    cfg = yaml.safe_load((root / FINAL_CONFIG).read_text())
    cfg["final_test_eval"] = True
    validate_config(cfg)
    # Write the lock before scoring: any failure after this point still counts as a Test look.
    lock.write_text(f"Test evaluation started {datetime.now(timezone.utc).isoformat()}\n", encoding="utf-8")

    out = run_experiment(cfg, root=root, _called_from_final=True)
    analyze_run(out["run_dir"], final_test_eval=True, root=root)
    baselines, base_dir = run_baselines(TEST_ORIGIN_D, final_test_eval=True, root=root)

    m = out["metrics"]
    model_row = {"model": f"lgbm:{cfg['experiment_name']}", **m["level_scores"], "WRMSSE_CA1_hier": m["WRMSSE_CA1_hier"]}
    table = pd.concat([pd.DataFrame([model_row]), baselines], ignore_index=True)
    report = {
        "split": "test",
        "origin_d": TEST_ORIGIN_D,
        "model_run_id": out["run_id"],
        "baseline_run_dir": base_dir.name if base_dir else None,
        "num_boost_round_fixed": cfg["num_boost_round"],
        "train_d_range": read_json(out["run_dir"] / "metadata.json")["train_d_range"],
        "model_metrics": m,
        "comparison": table.to_dict(orient="records"),
        "readiness": {k: v for k, v in ready.items() if k != "selection"},
    }
    write_json(root / REPORT_DIR / "final_test.json", report, root)
    md = ["# Final one-time Test evaluation (origin d_1913, horizon d_1914..d_1941)", "",
          f"Model run: `{out['run_id']}`, fixed {cfg['num_boost_round']} boosting rounds, refit on d_71..d_1913.", "",
          "These are Test results. They were not used for any selection and must not be used for further tuning.", "",
          markdown_table(table), "",
          f"Store bias: {m['store_bias_pct']:.2f}% | fallback rows: {m['n_fallback_rows']} | grid complete: {m['grid_complete']}", ""]
    (root / REPORT_DIR / "final_test.md").write_text("\n".join(md), encoding="utf-8")
    lock.write_text(lock.read_text() + f"completed run {out['run_id']}\n", encoding="utf-8")
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--readiness", action="store_true")
    g.add_argument("--final-test-eval", action="store_true")
    args = parser.parse_args()
    if args.readiness:
        r = readiness()
        for k, v in r.items():
            if k != "selection":
                print(f"{k}: {v}")
        return
    report = final_test_evaluation(final_test_eval=True)
    print(pd.DataFrame(report["comparison"]).round(4).to_string(index=False))


if __name__ == "__main__":
    _main()
