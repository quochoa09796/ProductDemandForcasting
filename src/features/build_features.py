"""Module Feature Engineering và Cấu hình Ablation Test cho dự báo nhu cầu M5.

Đảm bảo:
1. Hợp đồng dự báo (Forecast Contract) chặt chẽ với chân trời H = 28 ngày:
   - Mọi đặc trưng từ `sales` chỉ dùng dữ liệu <= t - 28 (<= Forecast Origin T_0).
   - Mọi thống kê tổng hợp của `sell_price` (`price_max`, `price_mean`, `price_norm`,
     `price_rel_mean`, `price_nunique`) được tính lũy tiến nhân quả (causal expanding <= t),
     tuyệt đối không dùng `.transform()` toàn cục gây rò rỉ tương lai.
2. Kiểm tra tính liên tục ngày (`d_num` tăng đúng 1 mỗi dòng trong từng `id`) trước khi
   dùng `.shift(k)` theo dòng để đảm bảo dịch theo dòng trùng khớp 100% với dịch theo ngày lịch.
3. Tách biệt rạch ròi `TARGET_COL`, `META_COLS`, `FEATURE_COLS` và bảo vệ quy trình
   chỉ dùng `train` để fit / lọc tương quan, chỉ dùng `valid` để chọn đặc trưng (ablation),
   và khóa chặt `test` cho đánh giá cuối cùng.

Đây là nguồn logic DUY NHẤT của bước tạo đặc trưng; `FeatureEngineering_pipeline.ipynb` chỉ gọi
các hàm ở đây. Chạy toàn bộ bước (đọc `sales_clean.parquet` → kiểm tra → 48 đặc trưng → chia tập
→ kiểm tra → ghi `train/valid/test.parquet`):

    python -m src.features.build_features [--out-dir data/processed]
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

HORIZON_DAYS: int = 28
TRAIN_MAX_D_NUM: int = 1885
VALID_MIN_D_NUM: int = 1886
VALID_MAX_D_NUM: int = 1913
TEST_MIN_D_NUM: int = 1914
TEST_MAX_D_NUM: int = 1941
DEFAULT_EWM_ALPHA: float = 0.10

TARGET_COL: str = "sales"

META_COLS: list[str] = [
    "id",
    "date",
    "d_num",
    "wm_yr_wk",
    "weekday",
    "wday",
]

STATIC_ID_FEATURES: list[str] = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
]

CALENDAR_EVENT_SNAP_FEATURES: list[str] = [
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap",
    "week_number",
    "day_of_month",
    "day_of_week",
    "is_weekend",
    "month_start",
    "month_end",
    "quarter_start",
    "quarter_end",
    "year_start",
    "year_end",
    "season",
    "has_event",
]

PRICE_FEATURES: list[str] = [
    "sell_price",
    "price_max",
    "price_mean",
    "price_norm",
    "price_rel_mean",
    "price_change_w",
    "price_nunique",
]

LAG_FEATURES: list[str] = [
    "lag_28",
    "lag_35",
    "lag_42",
    "lag_49",
    "lag_56",
    "lag_63",
    "lag_70",
]

ROLLING_EWM_FEATURES: list[str] = [
    "roll_mean_7",
    "roll_std_7",
    "roll_mean_14",
    "roll_std_14",
    "roll_mean_28",
    "roll_std_28",
    "roll_mean_56",
    "roll_std_56",
    "nonzero_ratio_28",
    "ewm_sales_28",
]

FEATURE_COLS: list[str] = (
    STATIC_ID_FEATURES
    + CALENDAR_EVENT_SNAP_FEATURES[:7]
    + ["sell_price"]
    + CALENDAR_EVENT_SNAP_FEATURES[7:]
    + PRICE_FEATURES[1:]
    + LAG_FEATURES
    + ROLLING_EWM_FEATURES
)

EXPECTED_SPLIT_COLUMNS: list[str] = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "sales",
    "d_num",
    "date",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap",
    "sell_price",
    "week_number",
    "day_of_month",
    "day_of_week",
    "is_weekend",
    "month_start",
    "month_end",
    "quarter_start",
    "quarter_end",
    "year_start",
    "year_end",
    "season",
    "has_event",
    "price_max",
    "price_mean",
    "price_norm",
    "price_rel_mean",
    "price_change_w",
    "price_nunique",
    "lag_28",
    "lag_35",
    "lag_42",
    "lag_49",
    "lag_56",
    "lag_63",
    "lag_70",
    "roll_mean_7",
    "roll_std_7",
    "roll_mean_14",
    "roll_std_14",
    "roll_mean_28",
    "roll_std_28",
    "roll_mean_56",
    "roll_std_56",
    "nonzero_ratio_28",
    "ewm_sales_28",
]

EXPECTED_SPLIT_DTYPES: dict[str, str] = {
    "id": "category",
    "item_id": "category",
    "dept_id": "category",
    "cat_id": "category",
    "store_id": "category",
    "state_id": "category",
    "sales": "int16",
    "d_num": "int16",
    "date": "datetime64",
    "wm_yr_wk": "int16",
    "weekday": "category",
    "wday": "int8",
    "month": "int8",
    "year": "int16",
    "event_name_1": "category",
    "event_type_1": "category",
    "event_name_2": "category",
    "event_type_2": "category",
    "snap": "int8",
    "sell_price": "float32",
    "week_number": "int8",
    "day_of_month": "int8",
    "day_of_week": "int8",
    "is_weekend": "int8",
    "month_start": "int8",
    "month_end": "int8",
    "quarter_start": "int8",
    "quarter_end": "int8",
    "year_start": "int8",
    "year_end": "int8",
    "season": "int8",
    "has_event": "int8",
    "price_max": "float32",
    "price_mean": "float32",
    "price_norm": "float32",
    "price_rel_mean": "float32",
    "price_change_w": "float32",
    "price_nunique": "int16",
    "lag_28": "float32",
    "lag_35": "float32",
    "lag_42": "float32",
    "lag_49": "float32",
    "lag_56": "float32",
    "lag_63": "float32",
    "lag_70": "float32",
    "roll_mean_7": "float32",
    "roll_std_7": "float32",
    "roll_mean_14": "float32",
    "roll_std_14": "float32",
    "roll_mean_28": "float32",
    "roll_std_28": "float32",
    "roll_mean_56": "float32",
    "roll_std_56": "float32",
    "nonzero_ratio_28": "float32",
    "ewm_sales_28": "float32",
}

# Định nghĩa các nhóm đặc trưng phục vụ Ablation Study
ABLATION_FEATURE_GROUPS: dict[str, list[str]] = {
    "static_id": STATIC_ID_FEATURES,
    "lag": LAG_FEATURES,
    "rolling": ROLLING_EWM_FEATURES,
    "calendar_snap_event": CALENDAR_EVENT_SNAP_FEATURES,
    "price": PRICE_FEATURES,
}

# Thiết kế các cấu hình thí nghiệm Ablation theo nhóm
ABLATION_EXPERIMENTS: dict[str, dict[str, Any]] = {
    "M0_naive_seasonal_lag28": {
        "description": "Baseline giải tích không học máy: y_hat(t) = lag_28(t) = sales(t-28)",
        "model_type": "analytical_baseline",
        "feature_groups": [],
        "features": ["lag_28"],
    },
    "M1_baseline_static_Plus_lag28": {
        "description": "Baseline GBDT tối giản: định danh mặt hàng + duy nhất lag_28",
        "model_type": "lgbm",
        "feature_groups": ["static_id"],
        "features": STATIC_ID_FEATURES + ["lag_28"],
    },
    "M2_lag_group": {
        "description": "Nhóm Lag: định danh mặt hàng + toàn bộ 7 độ trễ cùng thứ (lag_28..lag_70)",
        "model_type": "lgbm",
        "feature_groups": ["static_id", "lag"],
        "features": STATIC_ID_FEATURES + LAG_FEATURES,
    },
    "M3_lag_plus_rolling": {
        "description": "Bổ sung nhóm Rolling & EWM (roll_mean/std 7..56, nonzero_ratio_28, ewm_sales_28)",
        "model_type": "lgbm",
        "feature_groups": ["static_id", "lag", "rolling"],
        "features": STATIC_ID_FEATURES + LAG_FEATURES + ROLLING_EWM_FEATURES,
    },
    "M4_lag_rolling_plus_calendar_snap_event": {
        "description": "Bổ sung nhóm Lịch, SNAP và Sự kiện (19 đặc trưng lịch/lễ/SNAP)",
        "model_type": "lgbm",
        "feature_groups": ["static_id", "lag", "rolling", "calendar_snap_event"],
        "features": (
            STATIC_ID_FEATURES
            + LAG_FEATURES
            + ROLLING_EWM_FEATURES
            + CALENDAR_EVENT_SNAP_FEATURES
        ),
    },
    "M5_full_model": {
        "description": "Full Model: kết hợp toàn bộ 48 đặc trưng (Static + Lag + Rolling/EWM + Calendar/SNAP/Event + Price)",
        "model_type": "lgbm",
        "feature_groups": ["static_id", "lag", "rolling", "calendar_snap_event", "price"],
        "features": FEATURE_COLS,
    },
    "L1_full_minus_lag": {
        "description": "Leave-One-Group-Out: Full Model loại bỏ nhóm Lag (kiểm tra mức suy giảm khi mất lag_28..lag_70)",
        "model_type": "lgbm",
        "feature_groups": ["static_id", "rolling", "calendar_snap_event", "price"],
        "features": [c for c in FEATURE_COLS if c not in LAG_FEATURES],
    },
    "L2_full_minus_rolling": {
        "description": "Leave-One-Group-Out: Full Model loại bỏ nhóm Rolling & EWM",
        "model_type": "lgbm",
        "feature_groups": ["static_id", "lag", "calendar_snap_event", "price"],
        "features": [c for c in FEATURE_COLS if c not in ROLLING_EWM_FEATURES],
    },
    "L3_full_minus_calendar_snap_event": {
        "description": "Leave-One-Group-Out: Full Model loại bỏ nhóm Calendar, SNAP & Event",
        "model_type": "lgbm",
        "feature_groups": ["static_id", "lag", "rolling", "price"],
        "features": [c for c in FEATURE_COLS if c not in CALENDAR_EVENT_SNAP_FEATURES],
    },
    "L4_full_minus_price": {
        "description": "Leave-One-Group-Out: Full Model loại bỏ nhóm Price",
        "model_type": "lgbm",
        "feature_groups": ["static_id", "lag", "rolling", "calendar_snap_event"],
        "features": [c for c in FEATURE_COLS if c not in PRICE_FEATURES],
    },
}


def verify_per_id_continuity(df: pd.DataFrame) -> None:
    """Kiểm tra nghiêm ngặt tính liên tục của `d_num` bên trong từng chuỗi `id`.

    Nếu chuỗi bị thiếu ngày ở giữa (ví dụ từ d_10 nhảy sang d_12), phép `.shift(k)` theo số dòng
    sẽ bị lệch khỏi phép dịch theo ngày lịch (`t - k`). Hàm này phát hiện và chặn ngay lập tức.
    """
    if "id" not in df.columns or "d_num" not in df.columns:
        raise ValueError("DataFrame phải có cột 'id' và 'd_num' để kiểm tra tính liên tục.")

    if df.duplicated(["id", "d_num"]).any():
        dup_n = int(df.duplicated(["id", "d_num"]).sum())
        raise ValueError(f"Phát hiện {dup_n} dòng trùng khóa (id, d_num).")

    # Kiểm tra đã sắp xếp tăng dần theo (id, d_num)
    d_diff = df.groupby("id", observed=True)["d_num"].diff()
    invalid_steps = d_diff.dropna() != 1
    if invalid_steps.any():
        bad_ids = df.loc[invalid_steps[invalid_steps].index, "id"].unique().tolist()
        raise ValueError(
            f"Phát hiện chuỗi bị khuyết ngày hoặc chưa sắp xếp đúng theo (id, d_num) "
            f"(d_num.diff() != 1) tại {len(bad_ids)} chuỗi (ví dụ: {bad_ids[:5]}). "
            "Không thể dùng .shift() theo dòng khi chuỗi bị thủng ngày!"
        )


SEASON_MAP: dict[int, int] = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}

CATEGORICAL_COLS: list[str] = [
    "item_id", "dept_id", "cat_id", "store_id", "state_id",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo 12 đặc trưng lịch và sự kiện (logic `FeatureEngineering_pipeline.ipynb`, ô 10)."""
    out = df.copy()
    # 1. Tuần và Ngày trong tuần
    out["week_number"] = out["date"].dt.isocalendar().week.astype("int8")
    out["day_of_month"] = out["date"].dt.day.astype("int8")
    out["day_of_week"] = out["date"].dt.dayofweek.astype("int8")  # 0 = Monday, 6 = Sunday
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int8")

    # 2. Các cờ đầu/cuối chu kỳ
    out["month_start"] = out["date"].dt.is_month_start.astype("int8")
    out["month_end"] = out["date"].dt.is_month_end.astype("int8")
    out["quarter_start"] = out["date"].dt.is_quarter_start.astype("int8")
    out["quarter_end"] = out["date"].dt.is_quarter_end.astype("int8")
    out["year_start"] = out["date"].dt.is_year_start.astype("int8")
    out["year_end"] = out["date"].dt.is_year_end.astype("int8")

    # 3. Mùa (Season: 0: Winter, 1: Spring, 2: Summer, 3: Autumn)
    out["season"] = out["date"].dt.month.map(SEASON_MAP).astype("int8")

    # 4. Cờ có sự kiện (theo event_name_1)
    out["has_event"] = (out["event_name_1"] != "NoEvent").astype("int8")
    return out


def add_causal_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo 6 đặc trưng giá nhân quả, cửa sổ tích lũy <= t (logic notebook, ô 12)."""
    verify_per_id_continuity(df)
    out = df.copy()
    g_price = out.groupby("id", observed=True)["sell_price"]

    # Thống kê giá tích lũy theo thời gian thực (chỉ dùng dữ liệu từ ngày mở bán đến <= t)
    out["price_max"] = g_price.cummax().astype("float32")
    exp_count = (out.groupby("id", observed=True).cumcount() + 1).astype("float32")
    out["price_mean"] = (g_price.cumsum().astype("float32") / exp_count).astype("float32")
    out["price_norm"] = (out["sell_price"] / out["price_max"]).astype("float32")
    out["price_rel_mean"] = (out["sell_price"] / out["price_mean"]).astype("float32")
    out["price_change_w"] = (out["sell_price"] / g_price.shift(7) - 1).fillna(0).astype("float32")

    # Số mức giá khác nhau đã xuất hiện từ ngày mở bán đến ngày t (expanding nunique)
    is_new_price_level = (~out.duplicated(["id", "sell_price"])).astype("int16")
    out["price_nunique"] = is_new_price_level.groupby(out["id"], observed=True).cumsum().astype("int16")
    return out


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    *,
    lags: Sequence[int] = (28, 35, 42, 49, 56, 63, 70),
    windows: Sequence[int] = (7, 14, 28, 56),
    ewm_alpha: float = DEFAULT_EWM_ALPHA,
) -> pd.DataFrame:
    """Tạo lag, rolling mean/std, nonzero_ratio_28 và EWM (logic notebook, ô 15–16).

    Mọi đặc trưng đều có độ trễ tối thiểu 28 ngày (`min(lags) >= 28`; rolling/EWM tính trên
    `sales.shift(28)`) để tuân thủ Forecast Contract H = 28.
    """
    if min(lags) < HORIZON_DAYS:
        raise ValueError(
            f"Tất cả độ trễ phải >= {HORIZON_DAYS} ngày để tránh rò rỉ trong chân trời dự báo; "
            f"nhận được lags={lags}."
        )
    if not (0.0 < ewm_alpha <= 1.0):
        raise ValueError(f"ewm_alpha phải nằm trong (0, 1], nhận được {ewm_alpha}.")

    verify_per_id_continuity(df)
    out = df.copy()
    g_sales = out.groupby("id", observed=True)["sales"]

    # Lag theo bội số của 7 (>= 28) để bảo toàn chu kỳ tuần và chống rò rỉ
    for lag in lags:
        out[f"lag_{lag}"] = g_sales.shift(lag).astype("float32")

    # Chuỗi doanh số đã dịch 28 ngày: tại ngày t chỉ nhìn thấy tối đa đến ngày t - 28
    sales_shifted_28 = g_sales.shift(HORIZON_DAYS)
    gs28 = sales_shifted_28.groupby(out["id"], observed=True)

    # 1. Rolling Mean & Std trên chuỗi đã dịch 28 ngày
    for w in windows:
        out[f"roll_mean_{w}"] = gs28.transform(lambda s: s.rolling(w, min_periods=1).mean()).astype("float32")
        out[f"roll_std_{w}"] = gs28.transform(lambda s: s.rolling(w, min_periods=2).std()).fillna(0).astype("float32")

    # 2. Tỉ lệ ngày có bán trong 28 ngày quan sát gần nhất tính đến t - 28
    #    (giữ NaN khi sales_shifted_28 là NaN để không trộn số 0 giả vào cửa sổ trượt)
    is_pos_shifted_28 = (sales_shifted_28 > 0).astype("float32").where(sales_shifted_28.notna())
    out["nonzero_ratio_28"] = (
        is_pos_shifted_28.groupby(out["id"], observed=True)
        .transform(lambda s: s.rolling(28, min_periods=1).mean())
        .astype("float32")
    )

    # 3. EWM trên chuỗi dịch 28 ngày
    out["ewm_sales_28"] = gs28.transform(lambda s: s.ewm(alpha=ewm_alpha, adjust=False).mean()).astype("float32")
    return out


def drop_warmup_and_cast_categories(df: pd.DataFrame, *, max_lag_for_warmup: int = 70) -> pd.DataFrame:
    """Bỏ các dòng khởi động chưa đủ `lag_70` và ép kiểu `category` (logic notebook, ô 18)."""
    out = df.dropna(subset=[f"lag_{max_lag_for_warmup}"]).reset_index(drop=True)
    for col in CATEGORICAL_COLS:
        if col in out.columns:
            out[col] = out[col].astype("category")
    return out


def build_feature_matrix(
    df_clean: pd.DataFrame,
    *,
    drop_warmup: bool = True,
    max_lag_for_warmup: int = 70,
    ewm_alpha: float = DEFAULT_EWM_ALPHA,
) -> pd.DataFrame:
    """Chạy toàn bộ phần tạo đặc trưng từ bảng `sales_clean` (logic notebook, ô 4–18)."""
    df = df_clean.sort_values(["id", "d_num"]).reset_index(drop=True)
    verify_per_id_continuity(df)

    df = add_calendar_features(df)
    df = add_causal_price_features(df)
    df = add_lag_and_rolling_features(df, ewm_alpha=ewm_alpha)

    if drop_warmup:
        df = drop_warmup_and_cast_categories(df, max_lag_for_warmup=max_lag_for_warmup)
    return df


def split_temporal_datasets(
    df_features: pd.DataFrame,
    *,
    train_max_d: int = TRAIN_MAX_D_NUM,
    valid_max_d: int = VALID_MAX_D_NUM,
    test_max_d: int = TEST_MAX_D_NUM,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chia tách dữ liệu theo thời gian thành 3 tập `train`, `valid`, `test` không chồng lấp."""
    if not (train_max_d < valid_max_d < test_max_d):
        raise ValueError(
            f"Ngưỡng ngày chia tập không hợp lệ: train_max_d={train_max_d}, "
            f"valid_max_d={valid_max_d}, test_max_d={test_max_d}."
        )

    train_df = df_features[df_features["d_num"] <= train_max_d].copy()
    valid_df = df_features[
        (df_features["d_num"] > train_max_d) & (df_features["d_num"] <= valid_max_d)
    ].copy()
    test_df = df_features[
        (df_features["d_num"] > valid_max_d) & (df_features["d_num"] <= test_max_d)
    ].copy()

    return train_df, valid_df, test_df


def extract_X_y(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    target_col: str = TARGET_COL,
) -> tuple[pd.DataFrame, pd.Series]:
    """Tách ma trận đặc trưng X và vector mục tiêu y, đảm bảo tuyệt đối không lọt target/metadata vào X."""
    cols = list(feature_cols) if feature_cols is not None else list(FEATURE_COLS)
    if target_col in cols:
        raise ValueError(f"Rò rỉ nhãn: cột mục tiêu {target_col!r} không được phép nằm trong X!")
    leaked_meta = set(cols) & set(META_COLS)
    if leaked_meta:
        raise ValueError(f"Các cột định danh/metadata {sorted(leaked_meta)} không được đưa vào X!")

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"DataFrame thiếu các cột đặc trưng: {missing}")
    if target_col not in df.columns:
        raise KeyError(f"DataFrame thiếu cột mục tiêu: {target_col!r}")

    X = df[cols].copy()
    y = df[target_col].copy()
    assert target_col not in X.columns
    return X, y


def fit_train_only_statistics(
    train_df: pd.DataFrame,
    *,
    train_max_d: int = TRAIN_MAX_D_NUM,
) -> dict[str, Any]:
    """Tính toán các thống kê/bộ lọc đặc trưng CHỈ trên tập `train`.

    Chặn lỗi nếu dữ liệu truyền vào có chứa bất kỳ dòng nào của `valid` hoặc `test` (`d_num > train_max_d`).
    """
    if (train_df["d_num"] > train_max_d).any():
        max_seen = int(train_df["d_num"].max())
        raise ValueError(
            f"Vi phạm nguyên tắc chống rò rỉ: dữ liệu dùng để fit thống kê/chọn đặc trưng có "
            f"d_num={max_seen} > train_max_d={train_max_d} (chứa dữ liệu valid/test)!"
        )

    num_cols = [
        c
        for c in FEATURE_COLS
        if c in train_df.columns and pd.api.types.is_numeric_dtype(train_df[c])
    ]
    corr_with_target = (
        train_df[num_cols + [TARGET_COL]]
        .corr()[TARGET_COL]
        .drop(labels=[TARGET_COL])
        .to_dict()
    )
    item_means = (
        train_df.groupby("item_id", observed=True)[TARGET_COL].mean().astype("float32").to_dict()
    )
    return {
        "max_d_num_used": int(train_df["d_num"].max()),
        "target_correlations": corr_with_target,
        "item_train_mean_sales": item_means,
    }


def validate_ablation_selection_protocol(
    selection_split: str,
    final_report_split: str = "test",
) -> None:
    """Bảo vệ quy tắc đánh giá Ablation: chỉ dùng `valid` để lựa chọn đặc trưng, giữ `test` làm đánh giá cuối."""
    if selection_split != "valid":
        raise ValueError(
            f"Vi phạm quy trình Ablation: không được dùng tập {selection_split!r} để lựa chọn đặc trưng "
            "(chỉ được phép dùng 'valid')."
        )
    if final_report_split != "test":
        raise ValueError("Tập đánh giá cuối cùng (final holdout) phải là 'test'.")


# ---------------------------------------------------------------------------------------------
# Pipeline chạy trọn vẹn (logic notebook: ô 4, 6, 8, 18, 20)
# ---------------------------------------------------------------------------------------------
EXPECTED_CLEAN_DTYPES: dict[str, str] = {
    "id": "category", "item_id": "category", "dept_id": "category", "cat_id": "category",
    "store_id": "category", "state_id": "category", "sales": "int16", "d_num": "int16",
    "date": "datetime64", "wm_yr_wk": "int16", "weekday": "category", "wday": "int8",
    "month": "int8", "year": "int16", "event_name_1": "category", "event_type_1": "category",
    "event_name_2": "category", "event_type_2": "category", "snap": "int8", "sell_price": "float32",
}
SPLIT_FILENAMES: dict[str, str] = {"train": "train.parquet", "valid": "valid.parquet", "test": "test.parquet"}


def validate_sales_clean(
    frame: pd.DataFrame,
    calendar_csv: str | Path,
    *,
    expected_stores: set[str] | None = None,
) -> dict[str, Any]:
    """Kiểm tra chỉ đọc: schema, khóa, khớp lịch, liên tục trong từng id (logic notebook, ô 6).

    Trả về bảng mô tả phạm vi + kết quả kiểm tra; ném ValueError nếu có lỗi.
    """
    cols = [c for c in frame.columns if c != "revenue"]  # revenue do EDA tự tạo sau khi đọc
    actual = {c: str(frame[c].dtype) for c in cols}
    errors = []
    if set(actual) != set(EXPECTED_CLEAN_DTYPES):
        errors.append(
            f"Schema lệch – thiếu {sorted(set(EXPECTED_CLEAN_DTYPES) - set(actual))}, "
            f"thừa {sorted(set(actual) - set(EXPECTED_CLEAN_DTYPES))}"
        )
    for c, exp in EXPECTED_CLEAN_DTYPES.items():
        if c in actual and not actual[c].startswith(exp):
            errors.append(f"Kiểu dữ liệu `{c}` = {actual[c]}, kỳ vọng {exp}")

    stores = sorted(map(str, frame["store_id"].unique()))
    per_id = frame.groupby("id", observed=True)["d_num"].agg(["min", "max", "size", "nunique"])
    cal = pd.read_csv(calendar_csv, usecols=["d", "date"], parse_dates=["date"])
    cal["d_num"] = cal["d"].str[2:].astype(int)
    pairs = frame[["d_num", "date"]].drop_duplicates().astype({"d_num": int})
    merged = pairs.merge(cal[["d_num", "date"]], on="d_num", how="left", suffixes=("", "_cal"))

    scope = {
        "Số dòng": len(frame),
        "Số cột (không tính revenue)": len(cols),
        "Số chuỗi id": frame["id"].nunique(),
        "Số item_id": frame["item_id"].nunique(),
        "Cửa hàng": stores,
        "Bang": sorted(map(str, frame["state_id"].unique())),
        "Ngày min → max": f"{frame['date'].min().date()} → {frame['date'].max().date()}",
        "d_num min → max": f"{int(frame['d_num'].min())} → {int(frame['d_num'].max())}",
        "Số ngày khác nhau": int(frame["d_num"].nunique()),
        "Hậu tố id": sorted({str(s).rsplit('_', 1)[-1] for s in frame["id"].unique()}),
    }
    checks = {
        "Trùng khoá (id, d_num)": int(frame.duplicated(["id", "d_num"]).sum()),
        "d_num ↔ date lệch calendar.csv": int((merged["date"] != merged["date_cal"]).sum()),
        "Chuỗi có ngày khuyết bên trong (theo id)": int((per_id["max"] - per_id["min"] + 1 != per_id["size"]).sum()),
        "Ô NaN": int(frame[[c for c in EXPECTED_CLEAN_DTYPES if c in frame]].isna().sum().sum()),
    }
    errors += [f"{k}: {v}" for k, v in checks.items() if v != 0]
    if expected_stores is not None and set(stores) != set(expected_stores):
        errors.append(f"Cửa hàng {stores} khác expected_stores {sorted(expected_stores)}")
    if errors:
        raise ValueError("sales_clean.parquet không đạt kiểm tra:\n  - " + "\n  - ".join(errors))
    return {**scope, **checks}


def last_window_boundaries(df: pd.DataFrame, *, horizon: int = HORIZON_DAYS) -> tuple[int, int, int]:
    """Mốc chia tập tương đối như notebook (ô 20): Test = `horizon` ngày cuối, Valid = `horizon` ngày trước đó.

    Trả về (train_max_d, valid_max_d, test_max_d) để truyền vào `split_temporal_datasets`.
    """
    last_d = int(df["d_num"].max())
    test_start = last_d - horizon + 1
    valid_start = test_start - horizon
    return valid_start - 1, test_start - 1, last_d


def validate_split_outputs(
    train_df: pd.DataFrame, valid_df: pd.DataFrame, test_df: pd.DataFrame
) -> list[dict[str, Any]]:
    """Kiểm tra cả 3 tập trước khi lưu (logic notebook, ô 20). Trả về bảng audit từng tập."""
    derived_features = [c for c in train_df.columns if c not in ([TARGET_COL] + META_COLS)]
    if TARGET_COL in derived_features:
        raise ValueError("LỖI NGHIÊM TRỌNG: Biến mục tiêu sales bị lọt vào FEATURE_COLS!")
    if len(derived_features) != 48:
        raise ValueError(f"Kỳ vọng 48 cột đặc trưng, nhận được {len(derived_features)}")
    if derived_features != FEATURE_COLS:
        raise ValueError("Thứ tự/tên cột đặc trưng khác FEATURE_COLS của module.")
    if not (train_df["d_num"].max() < valid_df["d_num"].min() and valid_df["d_num"].max() < test_df["d_num"].min()):
        raise ValueError("Ba tập bị chồng lấn ngày.")
    if not (list(train_df.columns) == list(valid_df.columns) == list(test_df.columns)):
        raise ValueError("Ba tập không cùng schema.")

    rows = []
    for split_name, part in (("train.parquet", train_df), ("valid.parquet", valid_df), ("test.parquet", test_df)):
        num_cols = part.select_dtypes(include=[np.number]).columns
        nan_cnt = int(part.isna().sum().sum())
        inf_cnt = int(np.isinf(part[num_cols].to_numpy()).sum())
        if nan_cnt or inf_cnt:
            raise ValueError(f"{split_name} có {nan_cnt} ô NaN và {inf_cnt} ô Inf!")
        rows.append({
            "Tập dữ liệu": split_name,
            "Số dòng": len(part),
            "Số cột": part.shape[1],
            "Số chuỗi id": int(part["id"].nunique()),
            "d_num (min → max)": f"d_{int(part['d_num'].min())} → d_{int(part['d_num'].max())}",
            "Ngày (min → max)": f"{part['date'].min().date()} → {part['date'].max().date()}",
            "Số ngày": int(part["d_num"].nunique()),
            "Số ô NaN": nan_cnt,
            "Số ô Inf": inf_cnt,
        })
    return rows


def write_splits(splits: dict[str, pd.DataFrame], out_dir: str | Path) -> dict[str, Path]:
    """Ghi 3 tập ra parquet. Ghi vào file tạm rồi đổi tên để không bao giờ để lại file ghi dở."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, frame in splits.items():
        final = out_dir / SPLIT_FILENAMES[name]
        tmp = final.with_suffix(".parquet.tmp")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, final)
        paths[name] = final
    return paths


def run_feature_pipeline(
    root: str | Path | None = None,
    *,
    out_dir: str | Path | None = None,
    expected_stores: set[str] | None = None,
) -> dict[str, Any]:
    """Toàn bộ bước Feature Engineering của notebook, chạy được không cần notebook.

    sales_clean.parquet → kiểm tra đầu vào → 48 đặc trưng → bỏ warm-up + ép category
    → chia Train/Valid/Test (28 ngày cuối / 28 ngày trước đó) → kiểm tra → ghi parquet.
    """
    from src.data.prepare_data import find_project_root

    root = find_project_root(Path(root) if root is not None else None)
    processed = root / "data" / "processed"
    out_dir = Path(out_dir) if out_dir is not None else processed
    t0 = time.time()

    df = pd.read_parquet(processed / "sales_clean.parquet")
    df = df.sort_values(["id", "d_num"]).reset_index(drop=True)
    input_report = validate_sales_clean(df, root / "data" / "calendar.csv", expected_stores=expected_stores)

    n_before = len(df)
    features = build_feature_matrix(df)
    del df
    train_max_d, valid_max_d, test_max_d = last_window_boundaries(features)
    train_df, valid_df, test_df = split_temporal_datasets(
        features, train_max_d=train_max_d, valid_max_d=valid_max_d, test_max_d=test_max_d
    )
    splits = {
        "train": train_df.reset_index(drop=True),
        "valid": valid_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }
    audit = validate_split_outputs(splits["train"], splits["valid"], splits["test"])
    paths = write_splits(splits, out_dir)
    return {
        "input_report": input_report,
        "rows_before_warmup": n_before,
        "rows_dropped_warmup": n_before - len(features),
        "boundaries": {"train_max_d": train_max_d, "valid_max_d": valid_max_d, "test_max_d": test_max_d},
        "split_audit": audit,
        "outputs": {k: str(v) for k, v in paths.items()},
        "seconds": round(time.time() - t0, 1),
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Tạo 48 đặc trưng và ghi train/valid/test.parquet từ sales_clean.parquet.")
    parser.add_argument("--out-dir", default=None, help="Thư mục ghi kết quả (mặc định data/processed)")
    parser.add_argument("--stores", default=None, help="Khóa phạm vi cửa hàng, vd CA_1 (mặc định: không khóa)")
    args = parser.parse_args()
    stores = set(args.stores.split(",")) if args.stores else None
    report = run_feature_pipeline(out_dir=args.out_dir, expected_stores=stores)
    for row in report["split_audit"]:
        print(row)
    print(f"Bỏ {report['rows_dropped_warmup']:,} dòng warm-up; mốc chia {report['boundaries']}; {report['seconds']}s")
    print("Đã ghi:", report["outputs"])


if __name__ == "__main__":
    _main()
