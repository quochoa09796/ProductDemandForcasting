"""CP4 experiment runner: objectives, ablation (M0-M5, L1-L4) and training windows.

Selection rule (fixed before any result was seen):
    rank variants by the MEAN of WRMSSE_CA1_hier over the two development origins
    - 1885: Validation, horizon d_1886..d_1913 (contains no calendar events)
    - 1857: event backtest, horizon d_1858..d_1885 (contains Easter 2016 = d_1885)
    Both scores are selection scores (early stopping on the same window). Test is never read.

Every variant is a base-config override; each (variant, origin) is a separate versioned run
under models/runs/. Identical configurations are trained once and reused (training is
deterministic, see tests/test_train.py). Summaries go to reports/modeling/<study>.{json,md}.

CLI: python -m src.modeling.experiments --study objectives|ablation|windows
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.prepare_data import find_project_root
from src.features.build_features import ABLATION_EXPERIMENTS, validate_ablation_selection_protocol
from src.modeling.evaluation import load_sales_clean, run_baselines
from src.modeling.persistence import markdown_table, read_json, write_json
from src.modeling.protocol import EVENT_BACKTEST_ORIGIN_D, VALID_ORIGIN_D
from src.modeling.train import load_config, load_feature_rows, run_experiment

DEV_ORIGINS: tuple[int, ...] = (VALID_ORIGIN_D, EVENT_BACKTEST_ORIGIN_D)
BASE_CONFIG = Path("configs") / "lgbm_base.yaml"
SELECTION_RULE = "mean WRMSSE_CA1_hier over origins d_1885 (valid) and d_1857 (Easter backtest); Test never used"

STUDIES: dict[str, dict[str, dict[str, Any]]] = {
    "objectives": {
        "regression_l2": {"lgbm_params.objective": "regression", "lgbm_params.tweedie_variance_power": None},
        "poisson": {"lgbm_params.objective": "poisson", "lgbm_params.tweedie_variance_power": None},
        "tweedie_1.1": {},
        "tweedie_1.3": {"lgbm_params.tweedie_variance_power": 1.3},
        "tweedie_1.5": {"lgbm_params.tweedie_variance_power": 1.5},
    },
    "ablation": {key: ({} if key == "M5_full_model" else {"ablation_experiment": key})
                 for key, exp in ABLATION_EXPERIMENTS.items() if exp["model_type"] == "lgbm"},
    "windows": {"all": {}, "730": {"training_window": 730}, "500": {"training_window": 500}},
}
# Training-window runs execute in a fresh process each so that peak RSS is per run.
ISOLATED_STUDIES = {"windows"}


def _row(study: str, label: str, origin: int, m: dict[str, Any], run_id: str | None) -> dict[str, Any]:
    return {
        "study": study, "variant": label, "origin_d": origin, "split": m["split"],
        "WRMSSE_CA1_hier": m["WRMSSE_CA1_hier"], "WRMSSE_CA1_L12": m["WRMSSE_CA1_L12"],
        **{f"L_{k}": v for k, v in m["level_scores"].items()},
        "store_bias_pct": m["store_bias_pct"], "best_iteration": m["best_iteration"],
        "early_stopping_triggered": m["early_stopping_triggered"], "train_seconds": m["train_seconds"],
        "peak_rss_mb": m["peak_rss_mb"], "n_fallback_rows": m["n_fallback_rows"], "run_id": run_id,
    }


def _run_isolated(overrides: dict[str, Any], root: Path) -> tuple[dict[str, Any], str]:
    args = [sys.executable, "-m", "src.modeling.train", "--config", str(BASE_CONFIG), "--set"]
    args += [f"{k}={json.dumps(v)}" for k, v in overrides.items()]
    proc = subprocess.run(args, cwd=root, capture_output=True, text=True, check=True)
    run_dir = Path(proc.stdout.strip().splitlines()[-1].removeprefix("saved to "))
    metrics_file = next(run_dir.glob("metrics_*.json"))
    return read_json(metrics_file), run_dir.name


def run_study(study: str, root: Path | None = None) -> pd.DataFrame:
    root = find_project_root(root)
    if study == "ablation":
        validate_ablation_selection_protocol("valid")
    variants = STUDIES[study]
    isolated = study in ISOLATED_STUDIES
    rows_cache: dict[str, Any] = {}
    if not isolated:
        feature_rows, contract = load_feature_rows(root)
        sales_clean = load_sales_clean(root)

    records = []
    for label, overrides in variants.items():
        for origin in DEV_ORIGINS:
            ov = {**overrides, "origin_d": origin, "experiment_name": f"{study}_{label}"}
            cfg = load_config(root / BASE_CONFIG, ov)
            key = json.dumps({k: v for k, v in cfg.items() if k != "experiment_name"}, sort_keys=True)
            if key in rows_cache:
                m, run_id = rows_cache[key]
            elif isolated:
                m, run_id = _run_isolated(ov, root)
            else:
                out = run_experiment(cfg, rows=feature_rows, sales_clean=sales_clean, contract_report=contract, root=root)
                m, run_id = out["metrics"], out["run_id"]
            rows_cache[key] = (m, run_id)
            records.append(_row(study, label, origin, m, run_id))
            print(f"[{study}] {label:<40} origin={origin} hier={m['WRMSSE_CA1_hier']:.4f} L12={m['WRMSSE_CA1_L12']:.4f} "
                  f"best_it={m['best_iteration']} t={m['train_seconds']}s", flush=True)

    table = pd.DataFrame(records)
    if study == "ablation":  # M0 is analytical: the lag28_naive baseline at the same origins
        for origin in DEV_ORIGINS:
            base, _ = run_baselines(origin, root=root, save=False)
            b = base.set_index("model").loc["baseline:lag28_naive"]
            table.loc[len(table)] = {
                "study": study, "variant": "M0_naive_seasonal_lag28", "origin_d": origin,
                "split": "valid" if origin == VALID_ORIGIN_D else f"backtest_d{origin}",
                "WRMSSE_CA1_hier": b["WRMSSE_CA1_hier"], "WRMSSE_CA1_L12": b["item"],
                "L_store_total": b["store_total"], "L_category": b["category"], "L_department": b["department"], "L_item": b["item"],
            }
    write_summary(study, table, root)
    return table


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    piv = table.pivot_table(index="variant", columns="origin_d", values=["WRMSSE_CA1_hier", "WRMSSE_CA1_L12"], aggfunc="first")
    piv.columns = [f"{m}@{o}" for m, o in piv.columns]
    hier_cols = [c for c in piv.columns if c.startswith("WRMSSE_CA1_hier@")]
    piv["selection_mean_hier"] = piv[hier_cols].mean(axis=1)
    return piv.sort_values("selection_mean_hier").reset_index()


def write_summary(study: str, table: pd.DataFrame, root: Path) -> None:
    out_dir = root / "reports" / "modeling"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(table)
    write_json(out_dir / f"{study}.json", {"selection_rule": SELECTION_RULE, "runs": table.to_dict(orient="records"),
                                           "summary": summary.to_dict(orient="records")}, root)
    md = [f"# Study: {study}", "", f"Selection rule: {SELECTION_RULE}.", "",
          "Scores are selection scores (early stopping on the scored window) and optimistic.", "",
          markdown_table(summary), "", "## All runs", "",
          markdown_table(table.drop(columns=["study"])), ""]
    (out_dir / f"{study}.md").write_text("\n".join(md), encoding="utf-8")


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run one CP4 study on the development origins.")
    parser.add_argument("--study", choices=sorted(STUDIES), required=True)
    args = parser.parse_args()
    print(summarize(run_study(args.study)).round(4).to_string(index=False))


if __name__ == "__main__":
    _main()
