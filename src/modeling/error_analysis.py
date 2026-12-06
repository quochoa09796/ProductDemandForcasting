"""Error analysis of one forecast against one origin (Validation or a backtest).

Demand classes follow the EDA (Syntetos-Boylan 2005, EDA_pipeline.ipynb cell 14) but are
computed from history with d_num <= origin only, never from the evaluation window:
    ADI = released days / non-zero days,  CV2 = (std / mean of non-zero sales)^2 (ddof=1)
    smooth: ADI<1.32 & CV2<0.49 | erratic: ADI<1.32 & CV2>=0.49
    intermittent: ADI>=1.32 & CV2<0.49 | lumpy: ADI>=1.32 & CV2>=0.49
    too_few_nonzero: fewer than 5 non-zero days | never_sold: no non-zero day
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.modeling.metrics import WRMSSEEvaluator, WRMSSEResult

ADI_CUT, CV2_CUT, MIN_NONZERO_FOR_CV2 = 1.32, 0.49, 5


def demand_classes(sales_clean: pd.DataFrame, origin_d: int) -> pd.Series:
    hist = sales_clean.loc[sales_clean["d_num"] <= origin_d, ["id", "sales"]].assign(id=lambda d: d["id"].astype(str))
    n_days = hist.groupby("id")["sales"].size()
    pos = hist.loc[hist["sales"] > 0].groupby("id")["sales"].agg(n_nonzero="count", mean_nz="mean", std_nz="std")
    st = n_days.rename("n_days").to_frame().join(pos, how="left")
    st["n_nonzero"] = st["n_nonzero"].fillna(0).astype(int)
    st["ADI"] = np.where(st["n_nonzero"] > 0, st["n_days"] / st["n_nonzero"].clip(lower=1), np.nan)
    st["CV2"] = np.where((st["n_nonzero"] >= 2) & (st["mean_nz"] > 0), (st["std_nz"] / st["mean_nz"]) ** 2, np.nan)
    conds = [
        st["n_nonzero"] == 0,
        (st["n_nonzero"] < MIN_NONZERO_FOR_CV2) | st["CV2"].isna(),
        (st["ADI"] < ADI_CUT) & (st["CV2"] < CV2_CUT),
        (st["ADI"] < ADI_CUT) & (st["CV2"] >= CV2_CUT),
        (st["ADI"] >= ADI_CUT) & (st["CV2"] < CV2_CUT),
    ]
    choices = ["never_sold", "too_few_nonzero", "smooth", "erratic", "intermittent"]
    return pd.Series(np.select(conds, choices, default="lumpy"), index=st.index, name="demand_class")


def _err(df: pd.DataFrame) -> pd.Series:
    e = df["pred"] - df["sales"]
    return pd.Series(
        {
            "n": len(df),
            "rmse": float(np.sqrt((e**2).mean())),
            "mae": float(e.abs().mean()),
            "bias_units": float(e.sum()),
            "bias_pct": float(100 * e.sum() / df["sales"].sum()) if df["sales"].sum() > 0 else np.nan,
        }
    )


def analyze(
    predictions: pd.DataFrame,
    actuals: pd.DataFrame,
    evaluator: WRMSSEEvaluator,
    result: WRMSSEResult,
    sales_clean: pd.DataFrame,
    importance: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Return a dict of DataFrames and scalars describing errors of one forecast."""
    origin = evaluator.origin_d
    df = predictions[["id", "d_num", "pred"]].merge(actuals, on=["id", "d_num"], validate="one_to_one")
    df["pred"] = df["pred"].clip(lower=0)
    df["h"] = df["d_num"] - origin
    df = df.join(evaluator.hierarchy, on="id")
    classes = demand_classes(sales_clean, origin)
    df["demand_class"] = df["id"].map(classes)

    item = result.per_series.query("level == 'item'").set_index("series")
    dept = result.per_series.query("level == 'department'").set_index("series")
    total_daily = df.groupby("d_num")[["sales", "pred"]].sum()

    by_h = df.groupby("h").apply(_err, include_groups=False)
    by_h["store_abs_err"] = (total_daily["pred"] - total_daily["sales"]).abs().to_numpy()

    by_dept = df.groupby("dept_id").apply(_err, include_groups=False)
    by_dept["dept_rmsse"] = dept["rmsse"].reindex(by_dept.index)
    by_dept["item_wrmsse_contribution"] = item["contribution"].groupby(evaluator.hierarchy["dept_id"]).sum().reindex(by_dept.index)

    cls_contrib = item["contribution"].groupby(classes.reindex(item.index)).sum()
    by_cls = df.groupby("demand_class").apply(_err, include_groups=False)
    by_cls["n_series"] = classes.value_counts().reindex(by_cls.index)
    by_cls["item_wrmsse_contribution"] = cls_contrib.reindex(by_cls.index)
    by_cls["mean_item_rmsse"] = item["rmsse"].groupby(classes.reindex(item.index)).mean().reindex(by_cls.index)

    zero = df["sales"] == 0
    zero_cal = {
        "actual_zero_share": float(zero.mean()),
        "pred_below_0_5_share": float((df["pred"] < 0.5).mean()),
        "mean_pred_when_actual_zero": float(df.loc[zero, "pred"].mean()),
        "mean_pred_when_actual_positive": float(df.loc[~zero, "pred"].mean()),
        "mean_actual_when_actual_positive": float(df.loc[~zero, "sales"].mean()),
    }

    contrib = item["contribution"].sort_values(ascending=False)
    top_n = max(1, int(round(0.01 * len(contrib))))
    contribution = {
        "item_wrmsse": float(contrib.sum()),
        "top1pct_series_share": float(contrib.head(top_n).sum() / contrib.sum()),
        "top20_series": contrib.head(20).rename("contribution").reset_index().to_dict(orient="records"),
    }
    rmsse_q = item["rmsse"].describe(percentiles=[0.1, 0.5, 0.9, 0.99]).to_dict()

    return {
        "origin_d": origin,
        "level_scores": result.level_scores,
        "store_bias": _err(df).to_dict(),
        "by_horizon": by_h.reset_index(),
        "by_department": by_dept.reset_index(),
        "by_demand_class": by_cls.reset_index(),
        "zero_calibration": zero_cal,
        "wrmsse_contribution": contribution,
        "item_rmsse_quantiles": rmsse_q,
        "feature_importance": importance,
    }


def to_jsonable(analysis: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in analysis.items():
        out[k] = v.to_dict(orient="records") if isinstance(v, pd.DataFrame) else v
    return out


def analyze_run(run_dir, *, final_test_eval: bool = False, root=None) -> dict[str, Any]:
    """Recompute the evaluator for a saved run and write error_analysis_<split>.json next to it."""
    import json
    from pathlib import Path

    from src.data.prepare_data import find_project_root
    from src.modeling.evaluation import load_sales_clean, origin_context
    from src.modeling.persistence import markdown_table, write_json

    root = find_project_root(root)
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    origin, split = int(meta["origin_d"]), meta["split"]
    sales_clean = load_sales_clean(root)
    evaluator, actuals = origin_context(sales_clean, origin, final_test_eval=final_test_eval)
    pred = pd.read_parquet(run_dir / f"predictions_{split}.parquet")
    result = evaluator.score(pred[["id", "d_num", "pred"]], actuals)
    imp_file = run_dir / "feature_importance.json"
    importance = pd.DataFrame(json.loads(imp_file.read_text())) if imp_file.exists() else None
    analysis = analyze(pred, actuals, evaluator, result, sales_clean, importance)
    write_json(run_dir / f"error_analysis_{split}.json", to_jsonable(analysis), root)

    md = [f"# Error analysis — run `{run_dir.name}` ({split}, origin d_{origin})", "",
          f"Level scores: {', '.join(f'{k}={v:.4f}' for k, v in result.level_scores.items())}; "
          f"WRMSSE_CA1_hier={result.wrmsse_ca1_hier:.4f}", "",
          f"Store bias: {analysis['store_bias']['bias_pct']:.2f}% ({analysis['store_bias']['bias_units']:.0f} units)", "",
          "## By horizon (h = days after origin)", "", markdown_table(analysis["by_horizon"]), "",
          "## By department", "", markdown_table(analysis["by_department"]), "",
          "## By demand class (history <= origin only)", "", markdown_table(analysis["by_demand_class"]), "",
          "## Zero-sales calibration", "", markdown_table(pd.DataFrame([analysis["zero_calibration"]])), "",
          "## WRMSSE contribution (item level)", "",
          f"Top 1% of series carry {100 * analysis['wrmsse_contribution']['top1pct_series_share']:.1f}% of item-level WRMSSE.", "",
          markdown_table(pd.DataFrame(analysis["wrmsse_contribution"]["top20_series"])), "",
          "## Item RMSSE distribution", "", markdown_table(pd.DataFrame([analysis["item_rmsse_quantiles"]])), ""]
    if importance is not None:
        md += ["## Feature importance (gain and split)", "", markdown_table(importance), ""]
    out_dir = root / "reports" / "modeling"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"error_analysis_{split}.md").write_text("\n".join(md), encoding="utf-8")
    return analysis


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Error analysis for a saved run directory.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--final-test-eval", action="store_true")
    args = parser.parse_args()
    analyze_run(args.run, final_test_eval=args.final_test_eval)
    print("written error_analysis json/md for", args.run)
