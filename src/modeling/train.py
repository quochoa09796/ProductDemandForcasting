"""Configuration-driven LightGBM training for one forecast origin.

Protocol for origin O (horizon O+1..O+28):
- Training rows: feature rows with d_num in (O - window, O]. Their targets are known at O and
  every sales-derived feature is lagged >= 28 days, so nothing after O is used.
- Evaluation rows: feature rows with d_num in O+1..O+28. With early stopping they double as the
  stopping set, so the reported score is a *selection score* (optimistically biased).
- O >= 1913 touches Test and is refused unless final_test_eval is True.
- Predictions are clipped at 0 and scored with the CA_1 hierarchical WRMSSE on the complete
  ids x 28 grid; grid rows without a feature row use an explicit, logged baseline fallback.

CLI:  python -m src.modeling.train --config configs/lgbm_base.yaml [--set key=value ...]
"""

from __future__ import annotations

import argparse
import copy
import resource
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.data.prepare_data import find_project_root
from src.features.build_features import ABLATION_EXPERIMENTS, FEATURE_COLS, HORIZON_DAYS, extract_X_y
from src.modeling.baselines import BASELINE_NAMES, make_baseline_forecasts
from src.modeling.data_contract import CATEGORICAL_FEATURE_COLS, load_and_validate_modeling_data
from src.modeling.evaluation import base_metadata, load_sales_clean, origin_context, split_name
from src.modeling.persistence import new_run_dir, write_json, write_parquet
from src.modeling.protocol import TEST_ORIGIN_D, TestSetLockedError, require_final_test_eval

TEST_LOCK_FILE = Path("reports") / "modeling" / "FINAL_TEST_EVALUATED.lock"

STOPPING_METRIC = {"tweedie": "tweedie", "poisson": "poisson", "regression": "l2"}
REQUIRED_KEYS = (
    "experiment_name", "origin_d", "final_test_eval", "training_window", "ablation_experiment",
    "num_boost_round", "early_stopping_rounds", "early_stopping_metric", "missing_row_fallback", "lgbm_params",
)


# ----------------------------------------------------------------------------- config
def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = apply_overrides(cfg, overrides or {})
    validate_config(cfg)
    return cfg


def apply_overrides(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply {"a.b": value} overrides on a deep copy."""
    out = copy.deepcopy(cfg)
    for dotted, value in overrides.items():
        node = out
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return out


def validate_config(cfg: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"config missing keys {missing}")
    if cfg["training_window"] != "all" and not (isinstance(cfg["training_window"], int) and cfg["training_window"] > 0):
        raise ValueError("training_window must be 'all' or a positive int (days)")
    if cfg["missing_row_fallback"] not in BASELINE_NAMES:
        raise ValueError(f"missing_row_fallback must be one of {BASELINE_NAMES}")
    if cfg["lgbm_params"].get("objective") not in STOPPING_METRIC:
        raise ValueError(f"objective must be one of {tuple(STOPPING_METRIC)}")
    if cfg["ablation_experiment"] is not None:
        exp = ABLATION_EXPERIMENTS.get(cfg["ablation_experiment"])
        if exp is None or exp["model_type"] != "lgbm":
            raise ValueError(f"ablation_experiment must be an lgbm key of ABLATION_EXPERIMENTS, got {cfg['ablation_experiment']!r}")
    if int(cfg["origin_d"]) >= TEST_ORIGIN_D:
        require_final_test_eval(cfg["final_test_eval"], f"training config with origin d_{cfg['origin_d']}")


def feature_list(cfg: dict[str, Any]) -> list[str]:
    if cfg["ablation_experiment"] is None:
        return list(FEATURE_COLS)
    feats = list(ABLATION_EXPERIMENTS[cfg["ablation_experiment"]]["features"])
    unknown = set(feats) - set(FEATURE_COLS)
    if unknown:
        raise ValueError(f"ablation features not in FEATURE_COLS: {sorted(unknown)}")
    return feats


def lgbm_params(cfg: dict[str, Any]) -> dict[str, Any]:
    params = {k: v for k, v in cfg["lgbm_params"].items() if v is not None}  # None = remove the key
    metric = cfg["early_stopping_metric"]
    params["metric"] = STOPPING_METRIC[params["objective"]] if metric == "auto" else metric
    return params


# ----------------------------------------------------------------------------- data
def load_feature_rows(root: Path | None = None, *, final_test_eval: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validated feature rows. Test rows are dropped unless final_test_eval is True.

    `load_and_validate_modeling_data` reads all three parquets to check the contract (schema,
    hashes, categories); the Test frame is discarded here in development.
    """
    train, valid, test, report = load_and_validate_modeling_data(root)
    parts = [train, valid] + ([test] if final_test_eval else [])
    del test
    rows = pd.concat(parts, ignore_index=True)
    for col in CATEGORICAL_FEATURE_COLS:
        if not isinstance(rows[col].dtype, pd.CategoricalDtype):
            raise TypeError(f"{col} lost its categorical dtype after concat")
    return rows, report


def origin_frames(rows: pd.DataFrame, origin_d: int, training_window: int | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = rows["d_num"]
    lower = -np.inf if training_window == "all" else origin_d - int(training_window)
    train_rows = rows[(d > lower) & (d <= origin_d)]
    eval_rows = rows[(d > origin_d) & (d <= origin_d + HORIZON_DAYS)]
    if train_rows.empty or eval_rows.empty:
        raise ValueError(f"empty train or eval rows for origin d_{origin_d}")
    assert int(train_rows["d_num"].max()) <= origin_d < int(eval_rows["d_num"].min())
    return train_rows, eval_rows


# ----------------------------------------------------------------------------- model
def fit_lgbm(
    train_rows: pd.DataFrame,
    eval_rows: pd.DataFrame | None,
    features: list[str],
    params: dict[str, Any],
    num_boost_round: int,
    early_stopping_rounds: int | None,
) -> tuple[lgb.Booster, dict[str, Any]]:
    X_tr, y_tr = extract_X_y(train_rows, features)
    dtrain = lgb.Dataset(X_tr, label=y_tr.astype("float64"), categorical_feature="auto", free_raw_data=True)
    callbacks: list[Any] = []
    valid_sets, valid_names = [], []
    evals: dict[str, Any] = {}
    if early_stopping_rounds is not None:
        if eval_rows is None:
            raise ValueError("early stopping needs eval rows")
        X_ev, y_ev = extract_X_y(eval_rows, features)
        valid_sets = [lgb.Dataset(X_ev, label=y_ev.astype("float64"), reference=dtrain)]
        valid_names = ["eval"]
        callbacks = [lgb.early_stopping(early_stopping_rounds, first_metric_only=True, verbose=False), lgb.record_evaluation(evals)]
    t0 = time.perf_counter()
    booster = lgb.train(params, dtrain, num_boost_round=num_boost_round, valid_sets=valid_sets, valid_names=valid_names, callbacks=callbacks)
    seconds = time.perf_counter() - t0
    best = int(booster.best_iteration) if early_stopping_rounds is not None else int(num_boost_round)
    info = {
        "train_seconds": round(seconds, 2),
        "best_iteration": best,
        "num_trees_trained": int(booster.current_iteration()),
        "early_stopping_triggered": early_stopping_rounds is not None and best < num_boost_round,
        "n_train_rows": int(len(X_tr)),
        "stopping_curve_tail": {k: v[-5:] for k, v in evals.get("eval", {}).items()},
    }
    return booster, info


def predict(booster: lgb.Booster, rows: pd.DataFrame, features: list[str], num_iteration: int) -> np.ndarray:
    X, _ = extract_X_y(rows, features)
    return np.clip(booster.predict(X, num_iteration=num_iteration), 0.0, None)


def resolved_params(booster: lgb.Booster) -> dict[str, str]:
    """Parameters as LightGBM actually resolved them (read back from the model text)."""
    text = booster.model_to_string()
    block = text[text.find("parameters:") : text.find("end of parameters")]
    out = {}
    for line in block.splitlines():
        if line.startswith("[") and ": " in line:
            k, v = line[1:-1].split(": ", 1)
            out[k] = v
    return out


def importance_table(booster: lgb.Booster) -> pd.DataFrame:
    return (
        pd.DataFrame(
            {
                "feature": booster.feature_name(),
                "gain": booster.feature_importance("gain"),
                "split": booster.feature_importance("split"),
            }
        )
        .assign(gain_share=lambda d: d["gain"] / d["gain"].sum())
        .sort_values("gain", ascending=False, ignore_index=True)
    )


# ----------------------------------------------------------------------------- run
def store_bias(pred: pd.Series, actual: pd.Series) -> float:
    return float((pred.sum() - actual.sum()) / actual.sum())


def run_experiment(
    cfg: dict[str, Any],
    *,
    rows: pd.DataFrame | None = None,
    sales_clean: pd.DataFrame | None = None,
    contract_report: dict[str, Any] | None = None,
    root: Path | None = None,
    save: bool = True,
    _called_from_final: bool = False,
) -> dict[str, Any]:
    """Train, predict and score one configuration at its origin. Returns a result dict.

    Once reports/modeling/FINAL_TEST_EVALUATED.lock exists, any origin >= 1913 is refused here,
    even with final_test_eval=True (e.g. re-running a saved final config.yaml). Only
    src.modeling.final, which creates the lock, may score Test.
    """
    validate_config(cfg)
    root = find_project_root(root)
    origin = int(cfg["origin_d"])
    if origin >= TEST_ORIGIN_D and (root / TEST_LOCK_FILE).exists() and not _called_from_final:
        raise TestSetLockedError(
            f"Test was already evaluated ({TEST_LOCK_FILE} exists); re-scoring Test is not allowed. "
            "To verify reproducibility, retrain with fit_lgbm/predict and compare predictions without scoring."
        )
    final = bool(cfg["final_test_eval"])
    if rows is None:
        rows, contract_report = load_feature_rows(root, final_test_eval=final)
    if sales_clean is None:
        sales_clean = load_sales_clean(root)

    evaluator, actuals = origin_context(sales_clean, origin, final_test_eval=final)
    features = feature_list(cfg)
    params = lgbm_params(cfg)
    train_rows, eval_rows = origin_frames(rows, origin, cfg["training_window"])

    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    booster, info = fit_lgbm(train_rows, eval_rows, features, params, int(cfg["num_boost_round"]), cfg["early_stopping_rounds"])
    peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    if sys.platform != "darwin":
        peak_rss_bytes *= 1024

    pred = eval_rows[["id", "d_num"]].assign(id=lambda d: d["id"].astype(str), d_num=lambda d: d["d_num"].astype("int64"))
    pred["pred"] = predict(booster, eval_rows, features, info["best_iteration"])
    pred["source"] = "lgbm"

    grid = evaluator.expected_grid()
    missing = grid.merge(pred[["id", "d_num"]], on=["id", "d_num"], how="left", indicator=True)
    missing = missing.loc[missing["_merge"] == "left_only", ["id", "d_num"]]
    fallback_name = cfg["missing_row_fallback"]
    if len(missing):
        base = make_baseline_forecasts(sales_clean, origin)[["id", "d_num", fallback_name]]
        fill = missing.merge(base, on=["id", "d_num"], how="left").rename(columns={fallback_name: "pred"})
        fill["source"] = f"fallback:{fallback_name}"
        pred = pd.concat([pred, fill], ignore_index=True)

    result = evaluator.score(pred[["id", "d_num", "pred"]], actuals)
    merged = pred.merge(actuals, on=["id", "d_num"], validate="one_to_one")
    split = split_name(origin)
    metrics = {
        "split": split,
        "score_type": "selection score (early stopping on this window, optimistic)" if cfg["early_stopping_rounds"] is not None else "fixed-iteration score",
        **result.to_dict(),
        "store_bias_pct": round(100 * store_bias(merged["pred"], merged["sales"]), 3),
        "n_fallback_rows": int(len(missing)),
        "fallback_ids": sorted(missing["id"].unique().tolist()),
        "fallback_baseline": fallback_name if len(missing) else None,
        "best_iteration": info["best_iteration"],
        "early_stopping_triggered": info["early_stopping_triggered"],
        "train_seconds": info["train_seconds"],
        "peak_rss_mb": round(peak_rss_bytes / 2**20, 1),
        "peak_rss_before_fit_mb": round((rss0 if sys.platform == "darwin" else rss0 * 1024) / 2**20, 1),
    }
    out: dict[str, Any] = {"config": cfg, "metrics": metrics, "info": info, "booster": booster, "predictions": pred, "wrmsse": result}
    if not save:
        return out

    run_id, run_dir = new_run_dir(f"{cfg['experiment_name']}_{split}", root)
    booster.save_model(str(run_dir / "model.txt"), num_iteration=info["best_iteration"])
    write_parquet(run_dir / f"predictions_{split}.parquet", pred, root)
    write_parquet(run_dir / f"per_series_rmsse_{split}.parquet", result.per_series, root)
    write_json(run_dir / f"metrics_{split}.json", metrics, root)
    write_json(run_dir / "feature_importance.json", importance_table(booster).to_dict(orient="records"), root)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    meta = base_metadata(run_id, "lgbm", origin, root)
    meta.update(
        {
            "experiment_name": cfg["experiment_name"],
            "config": cfg,
            "lgbm_params_passed": params,
            "lgbm_params_resolved": resolved_params(booster),
            "features": features,
            "categorical_features": [c for c in features if c in CATEGORICAL_FEATURE_COLS],
            "training_window": cfg["training_window"],
            "train_d_range": [int(train_rows["d_num"].min()), int(train_rows["d_num"].max())],
            "eval_d_range": [int(eval_rows["d_num"].min()), int(eval_rows["d_num"].max())],
            "n_train_rows": info["n_train_rows"],
            "best_iteration": info["best_iteration"],
            "num_trees_trained": info["num_trees_trained"],
            "data_contract_checked": contract_report is not None,
            "reproduce": f"python -m src.modeling.train --config {run_dir.relative_to(root) / 'config.yaml'}",
        }
    )
    write_json(run_dir / "metadata.json", meta, root)
    out["run_dir"] = run_dir
    out["run_id"] = run_id
    return out


def _parse_overrides(pairs: list[str]) -> dict[str, Any]:
    out = {}
    for pair in pairs:
        key, _, raw = pair.partition("=")
        out[key] = yaml.safe_load(raw)
    return out


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/lgbm_base.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="overrides like training_window=730 lgbm_params.objective=poisson")
    args = parser.parse_args()
    cfg = load_config(args.config, _parse_overrides(args.set))
    out = run_experiment(cfg)
    m = out["metrics"]
    print({k: m[k] for k in ("split", "WRMSSE_CA1_hier", "WRMSSE_CA1_L12", "level_scores", "store_bias_pct", "best_iteration", "train_seconds", "peak_rss_mb", "n_fallback_rows")})
    print("saved to", out["run_dir"])


if __name__ == "__main__":
    _main()
