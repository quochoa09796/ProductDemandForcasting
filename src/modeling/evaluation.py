"""Origin-level evaluation helpers shared by baselines, LightGBM runs and the notebook."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.prepare_data import find_project_root
from src.modeling.baselines import evaluate_baselines, make_baseline_forecasts
from src.modeling.metrics import METRIC_DEFINITION, WRMSSEEvaluator, build_wrmsse_evaluator
from src.modeling.persistence import code_fingerprint, data_hashes, environment_info, git_info, new_run_dir, write_json, write_parquet
from src.modeling.protocol import (
    EVENT_BACKTEST_ORIGIN_D,
    FINAL_TEST_EVAL,
    TEST_ORIGIN_D,
    VALID_ORIGIN_D,
    horizon_actuals,
    require_final_test_eval,
)


def split_name(origin_d: int) -> str:
    return {VALID_ORIGIN_D: "valid", TEST_ORIGIN_D: "test"}.get(origin_d, f"backtest_d{origin_d}")


def load_sales_clean(root: Path | None = None) -> pd.DataFrame:
    root = find_project_root(root)
    return pd.read_parquet(root / "data" / "processed" / "sales_clean.parquet")


def origin_context(
    sales_clean: pd.DataFrame, origin_d: int, *, final_test_eval: bool = FINAL_TEST_EVAL
) -> tuple[WRMSSEEvaluator, pd.DataFrame]:
    """Evaluator (history <= origin) and the complete actuals grid for the horizon (gated)."""
    if origin_d >= TEST_ORIGIN_D:
        require_final_test_eval(final_test_eval, f"evaluation at origin d_{origin_d}")
    actuals = horizon_actuals(sales_clean, origin_d, final_test_eval=final_test_eval)
    evaluator = build_wrmsse_evaluator(sales_clean, origin_d)
    expected = len(evaluator.item_ids) * evaluator.horizon
    if len(actuals) != expected:
        raise ValueError(f"actuals grid has {len(actuals)} rows, expected {expected}")
    return evaluator, actuals


def run_baselines(
    origin_d: int = VALID_ORIGIN_D,
    *,
    final_test_eval: bool = FINAL_TEST_EVAL,
    root: Path | None = None,
    save: bool = True,
) -> tuple[pd.DataFrame, Path | None]:
    root = find_project_root(root)
    sales_clean = load_sales_clean(root)
    evaluator, actuals = origin_context(sales_clean, origin_d, final_test_eval=final_test_eval)
    forecasts = make_baseline_forecasts(sales_clean, origin_d)
    table = evaluate_baselines(forecasts, actuals, evaluator)
    if not save:
        return table, None

    split = split_name(origin_d)
    run_id, run_dir = new_run_dir(f"baselines_{split}", root)
    write_parquet(run_dir / f"predictions_{split}.parquet", forecasts, root)
    write_json(run_dir / f"metrics_{split}.json", table.to_dict(orient="records"), root)
    write_json(run_dir / "metadata.json", base_metadata(run_id, "baselines", origin_d, root), root)
    return table, run_dir


def base_metadata(run_id: str, kind: str, origin_d: int, root: Path) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "kind": kind,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "origin_d": origin_d,
        "split": split_name(origin_d),
        "horizon_days": [origin_d + 1, origin_d + 28],
        "metric_definition": METRIC_DEFINITION,
        "git": git_info(root),
        "code": code_fingerprint(root),
        "environment": environment_info(),
        "data_sha256": data_hashes(root),
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the 5 analytical baselines at one origin.")
    parser.add_argument("--origin", type=int, default=VALID_ORIGIN_D, help=f"valid={VALID_ORIGIN_D}, event backtest={EVENT_BACKTEST_ORIGIN_D}")
    parser.add_argument("--final-test-eval", action="store_true", help="unlock the Test origin (one-time final evaluation only)")
    args = parser.parse_args()
    table, run_dir = run_baselines(args.origin, final_test_eval=args.final_test_eval)
    print(table.to_string(index=False))
    print("saved to", run_dir)


if __name__ == "__main__":
    _main()
