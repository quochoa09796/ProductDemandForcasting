"""Kiểm định Hợp đồng Dữ liệu và Môi trường Modeling (TASK 1 — Data Contract & Environment).

Tái sử dụng các định nghĩa từ `src.data.prepare_data` và `src.features.build_features`
để đảm bảo tính nhất quán tuyệt đối xuyên suốt pipeline.
"""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np
import pandas as pd

from src.data.prepare_data import find_project_root
from src.features.build_features import (
    EXPECTED_SPLIT_COLUMNS,
    EXPECTED_SPLIT_DTYPES,
    FEATURE_COLS,
    HORIZON_DAYS,
    META_COLS,
    TARGET_COL,
    TEST_MAX_D_NUM,
    TEST_MIN_D_NUM,
    TRAIN_MAX_D_NUM,
    VALID_MAX_D_NUM,
    VALID_MIN_D_NUM,
    extract_X_y,
)

DATASET_NAME: str = "M5 Walmart"
STORE_SCOPE: str = "CA_1"
EXPECTED_TOTAL_SERIES: int = 3_049
EXPECTED_TRAIN_SERIES: int = 3_048
COLD_START_SERIES_ID: str = "FOODS_3_595_CA_1_evaluation"
TRAIN_MIN_D_NUM: int = 71

CATEGORICAL_FEATURE_COLS: list[str] = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
]

CONSTANT_FEATURE_COLS_CA1: list[str] = ["store_id", "state_id"]

EXPECTED_PARQUET_SHA256: dict[str, str] = {
    "sales_clean.parquet": "83e34089b300d16b6538b685383f64d95bedc13f6f4bbd60e0410238b659c1f9",
    "train.parquet": "4147ef3ed40792ef054838373f5564fa08dfe0664104202baa4c3e71e0664dcf",
    "valid.parquet": "dfa76a84ca8932d568d6b1644cb0842ca2ebe655310e1853261869ef5549fff0",
    "test.parquet": "bef376ced557b373faa80372c40bc240ea3d29e2ff589bd02c8d5691d5beb802",
}

EXPECTED_SPLIT_CONTRACT: dict[str, dict[str, Any]] = {
    "train": {
        "filename": "train.parquet",
        "rows": 4_404_119,
        "cols": 55,
        "unique_id": EXPECTED_TRAIN_SERIES,
        "d_min": TRAIN_MIN_D_NUM,
        "d_max": TRAIN_MAX_D_NUM,
        "n_days": 1_815,
        "date_min": "2011-04-09",
        "date_max": "2016-03-27",
    },
    "valid": {
        "filename": "valid.parquet",
        "rows": 85_346,
        "cols": 55,
        "unique_id": EXPECTED_TOTAL_SERIES,
        "d_min": VALID_MIN_D_NUM,
        "d_max": VALID_MAX_D_NUM,
        "n_days": HORIZON_DAYS,
        "date_min": "2016-03-28",
        "date_max": "2016-04-24",
    },
    "test": {
        "filename": "test.parquet",
        "rows": 85_372,
        "cols": 55,
        "unique_id": EXPECTED_TOTAL_SERIES,
        "d_min": TEST_MIN_D_NUM,
        "d_max": TEST_MAX_D_NUM,
        "n_days": HORIZON_DAYS,
        "date_min": "2016-04-25",
        "date_max": "2016-05-22",
    },
}

OBSOLETE_ACTIVE_ARTIFACT_PATHS: tuple[str, ...] = (
    "models/lgbm_demand_model.pkl",
    "reports/model_metrics.json",
)


def compute_file_sha256(path: Path) -> str:
    """Tính mã băm SHA-256 của tệp trên đĩa."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_modeling_environment() -> dict[str, Any]:
    """Xác minh môi trường Python, các thư viện bắt buộc và khả năng chạy LightGBM trên Apple Silicon."""
    import joblib
    import lightgbm as lgb
    import matplotlib
    import pyarrow
    import scipy
    import seaborn
    import sklearn
    import tqdm
    import yaml

    # Kiểm tra nhanh LightGBM C++ backend trên Apple Silicon với cả 3 hàm mục tiêu
    rng = np.random.default_rng(42)
    X_smoke = pd.DataFrame(
        {
            "item_id": pd.Categorical(["ITEM_1", "ITEM_2", "ITEM_3"] * 20),
            "lag_28": rng.uniform(0.0, 10.0, size=60).astype("float32"),
            "sell_price": rng.uniform(1.0, 5.0, size=60).astype("float32"),
        }
    )
    y_smoke = rng.poisson(1.5, size=60).astype("float32")

    objectives_verified: list[str] = []
    for obj in ("regression", "poisson", "tweedie"):
        model = lgb.LGBMRegressor(
            objective=obj,
            n_estimators=5,
            num_leaves=7,
            min_child_samples=5,
            random_state=42,
            verbose=-1,
            n_jobs=1,
        )
        model.fit(X_smoke, y_smoke)
        preds = model.predict(X_smoke)
        if len(preds) != 60 or np.isnan(preds).any() or np.isinf(preds).any():
            raise RuntimeError(f"LightGBM smoke test thất bại với objective={obj!r}")
        objectives_verified.append(obj)

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": seaborn.__version__,
            "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "lightgbm": lgb.__version__,
            "pyyaml": yaml.__version__,
            "tqdm": tqdm.__version__,
            "joblib": joblib.__version__,
        },
        "lightgbm_apple_silicon_smoke_test": "PASS",
        "lightgbm_objectives_verified": objectives_verified,
    }


def verify_obsolete_artifacts_isolated(root_dir: Path | None = None) -> dict[str, Any]:
    """Đảm bảo các artifact lỗi thời từ ngày 2026-10-26 đã được cách ly khỏi thư mục active."""
    root = find_project_root(root_dir)
    active_found = [rel for rel in OBSOLETE_ACTIVE_ARTIFACT_PATHS if (root / rel).exists()]
    if active_found:
        raise RuntimeError(
            f"Phát hiện artifact mô hình lỗi thời vẫn nằm ở thư mục chính: {active_found}. "
            "Cần cách ly vào thư mục archive_obsolete_20261026/."
        )

    archived_model = root / "models" / "archive_obsolete_20261026" / "lgbm_demand_model.pkl"
    archived_metrics = root / "reports" / "archive_obsolete_20261026" / "model_metrics.json"
    return {
        "active_obsolete_artifacts_present": False,
        "quarantined_files": {
            "models/archive_obsolete_20261026/lgbm_demand_model.pkl": archived_model.exists(),
            "reports/archive_obsolete_20261026/model_metrics.json": archived_metrics.exists(),
        },
    }


def validate_modeling_data_contract(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Xác minh toàn diện hợp đồng dữ liệu trên 3 DataFrame `train`, `valid`, `test`."""
    splits = {"train": train_df, "valid": valid_df, "test": test_df}
    split_reports: dict[str, Any] = {}

    if len(FEATURE_COLS) != 48:
        raise ValueError(f"FEATURE_COLS phải có đúng 48 cột, hiện có {len(FEATURE_COLS)}.")
    if TARGET_COL in FEATURE_COLS:
        raise ValueError(f"TARGET_COL ({TARGET_COL!r}) không được nằm trong FEATURE_COLS.")
    if not set(META_COLS).isdisjoint(set(FEATURE_COLS)):
        raise ValueError("META_COLS và FEATURE_COLS không được giao nhau.")

    for split_name, df in splits.items():
        spec = EXPECTED_SPLIT_CONTRACT[split_name]
        if list(df.columns) != EXPECTED_SPLIT_COLUMNS:
            raise ValueError(
                f"Tập {split_name!r} sai danh sách/thứ tự cột: {list(df.columns)} != {EXPECTED_SPLIT_COLUMNS}"
            )

        for col, exp_dtype in EXPECTED_SPLIT_DTYPES.items():
            actual_dtype = str(df[col].dtype)
            if not actual_dtype.startswith(exp_dtype):
                raise TypeError(
                    f"Tập {split_name!r} cột {col!r} có dtype={actual_dtype!r}, kỳ vọng={exp_dtype!r}"
                )

        for cat_col in CATEGORICAL_FEATURE_COLS:
            if not isinstance(df[cat_col].dtype, pd.CategoricalDtype):
                raise TypeError(f"Cột phân loại {cat_col!r} trong {split_name!r} không phải kiểu category.")

        if len(df) != spec["rows"]:
            raise ValueError(f"Tập {split_name!r} có {len(df)} dòng, kỳ vọng {spec['rows']}.")
        if df.shape[1] != spec["cols"]:
            raise ValueError(f"Tập {split_name!r} có {df.shape[1]} cột, kỳ vọng {spec['cols']}.")
        if int(df["id"].nunique()) != spec["unique_id"]:
            raise ValueError(
                f"Tập {split_name!r} có {df['id'].nunique()} chuỗi id, kỳ vọng {spec['unique_id']}."
            )
        if int(df["d_num"].min()) != spec["d_min"] or int(df["d_num"].max()) != spec["d_max"]:
            raise ValueError(
                f"Tập {split_name!r} có phạm vi d_num=({df['d_num'].min()}, {df['d_num'].max()}), "
                f"kỳ vọng ({spec['d_min']}, {spec['d_max']})."
            )
        if int(df["d_num"].nunique()) != spec["n_days"]:
            raise ValueError(
                f"Tập {split_name!r} có {df['d_num'].nunique()} ngày, kỳ vọng {spec['n_days']}."
            )
        if str(df["date"].min().date()) != spec["date_min"] or str(df["date"].max().date()) != spec["date_max"]:
            raise ValueError(
                f"Tập {split_name!r} có phạm vi ngày ({df['date'].min().date()}, {df['date'].max().date()}), "
                f"kỳ vọng ({spec['date_min']}, {spec['date_max']})."
            )

        nan_cells = int(df.isna().sum().sum())
        num_cols = df.select_dtypes(include=[np.number]).columns
        inf_cells = int(np.isinf(df[num_cols].to_numpy()).sum())
        dup_keys = int(df.duplicated(["id", "d_num"]).sum())
        if nan_cells != 0 or inf_cells != 0 or dup_keys != 0:
            raise ValueError(
                f"Tập {split_name!r} vi phạm chất lượng: NaN={nan_cells}, Inf={inf_cells}, Dup={dup_keys}"
            )

        # Kiểm tra tách X, y
        X_sub, y_sub = extract_X_y(df.iloc[:10])
        if list(X_sub.columns) != FEATURE_COLS or TARGET_COL in X_sub.columns:
            raise ValueError(f"Lỗi tách X, y trên tập {split_name!r}.")
        if y_sub.name != TARGET_COL:
            raise ValueError(f"Lỗi tên biến mục tiêu trên tập {split_name!r}.")

        split_reports[split_name] = {
            **spec,
            "nan_cells": nan_cells,
            "inf_cells": inf_cells,
            "duplicate_id_d_num": dup_keys,
            "memory_mb": round(float(df.memory_usage(deep=True).sum() / 1024**2), 2),
        }

    # Kiểm tra đồng nhất danh mục (categories) của 9 cột phân loại giữa train, valid, test
    category_alignment: dict[str, int] = {}
    for cat_col in CATEGORICAL_FEATURE_COLS:
        tr_cats = train_df[cat_col].cat.categories
        va_cats = valid_df[cat_col].cat.categories
        te_cats = test_df[cat_col].cat.categories
        if not (tr_cats.equals(va_cats) and va_cats.equals(te_cats)):
            raise ValueError(
                f"Danh mục (categories) của cột {cat_col!r} không đồng nhất giữa train, valid, test!"
            )
        category_alignment[cat_col] = len(tr_cats)

    # Kiểm tra ranh giới thời gian nghiêm ngặt: train < valid < test, 0 overlap, 0 gap
    if not (
        int(train_df["d_num"].max()) + 1 == int(valid_df["d_num"].min())
        and int(valid_df["d_num"].max()) + 1 == int(test_df["d_num"].min())
    ):
        raise ValueError("Ranh giới d_num giữa train, valid, test bị chồng lấp hoặc có khoảng trống!")

    # Kiểm tra mã cold-start duy nhất
    missing_in_train = sorted(map(str, set(valid_df["id"].unique()) - set(train_df["id"].unique())))
    if missing_in_train != [COLD_START_SERIES_ID]:
        raise ValueError(
            f"Danh sách chuỗi cold-start vắng mặt trong train khác kỳ vọng: {missing_in_train}"
        )

    return {
        "dataset": DATASET_NAME,
        "store_scope": STORE_SCOPE,
        "target_col": TARGET_COL,
        "meta_cols": META_COLS,
        "feature_cols_count": len(FEATURE_COLS),
        "feature_cols": FEATURE_COLS,
        "categorical_feature_cols": CATEGORICAL_FEATURE_COLS,
        "category_counts_aligned": category_alignment,
        "constant_feature_cols_in_ca1": CONSTANT_FEATURE_COLS_CA1,
        "cold_start_series_id": COLD_START_SERIES_ID,
        "splits": split_reports,
        "chronological_integrity": {
            "strict_ordering": True,
            "train_to_valid_gap_days": 0,
            "valid_to_test_gap_days": 0,
            "overlap_days": 0,
            "forecast_horizon_days": HORIZON_DAYS,
        },
    }


def load_and_validate_modeling_data(
    root_dir: Path | None = None,
    *,
    verify_sha256: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Nạp `train.parquet`, `valid.parquet`, `test.parquet` và kiểm định toàn bộ hợp đồng dữ liệu."""
    root = find_project_root(root_dir)
    proc_dir = root / "data" / "processed"

    sha_report: dict[str, dict[str, Any]] = {}
    if verify_sha256:
        for fname, exp_hash in EXPECTED_PARQUET_SHA256.items():
            fpath = proc_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Thiếu tệp Parquet bắt buộc: {fpath}")
            actual_hash = compute_file_sha256(fpath)
            if actual_hash != exp_hash:
                raise ValueError(
                    f"Tệp {fname} đã bị thay đổi ngoài ý muốn! SHA-256={actual_hash}, kỳ vọng={exp_hash}."
                )
            sha_report[fname] = {
                "sha256": actual_hash,
                "matches_baseline": True,
                "size_bytes": int(fpath.stat().st_size),
            }

    train_df = pd.read_parquet(proc_dir / "train.parquet")
    valid_df = pd.read_parquet(proc_dir / "valid.parquet")
    test_df = pd.read_parquet(proc_dir / "test.parquet")

    contract_report = validate_modeling_data_contract(train_df, valid_df, test_df)
    contract_report["parquet_integrity_hashes"] = sha_report
    return train_df, valid_df, test_df, contract_report
