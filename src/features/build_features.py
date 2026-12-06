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
"""

from __future__ import annotations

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


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo 12 đặc trưng lịch và sự kiện từ cột `date` và `event_name_1/2`."""
    out = df.copy()
    dt = pd.to_datetime(out["date"])
    out["week_number"] = dt.dt.isocalendar().week.astype("int8")
    out["day_of_month"] = dt.dt.day.astype("int8")
    out["day_of_week"] = dt.dt.dayofweek.astype("int8")
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int8")
    out["month_start"] = dt.dt.is_month_start.astype("int8")
    out["month_end"] = dt.dt.is_month_end.astype("int8")
    out["quarter_start"] = dt.dt.is_quarter_start.astype("int8")
    out["quarter_end"] = dt.dt.is_quarter_end.astype("int8")
    out["year_start"] = dt.dt.is_year_start.astype("int8")
    out["year_end"] = dt.dt.is_year_end.astype("int8")
    out["season"] = (out["month"] % 12 // 3).astype("int8")
    out["has_event"] = (
        (out["event_name_1"] != "NoEvent") | (out["event_name_2"] != "NoEvent")
    ).astype("int8")
    return out


def add_causal_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo 6 đặc trưng giá bán nhân quả (expanding window <= t, không rò rỉ tương lai)."""
    verify_per_id_continuity(df)
    out = df.copy()
    g_price = out.groupby("id", observed=True)["sell_price"]

    out["price_max"] = g_price.cummax().astype("float32")
    obs_count = (out.groupby("id", observed=True).cumcount() + 1).astype("float32")
    out["price_mean"] = (g_price.cumsum().astype("float32") / obs_count).astype("float32")
    out["price_norm"] = (out["sell_price"] / out["price_max"]).astype("float32")
    out["price_rel_mean"] = (out["sell_price"] / out["price_mean"]).astype("float32")
    out["price_change_w"] = g_price.pct_change(7).fillna(0.0).astype("float32")

    is_first_price_occurrence = (~out.duplicated(["id", "sell_price"])).astype("int16")
    out["price_nunique"] = (
        is_first_price_occurrence.groupby(out["id"], observed=True).cumsum().astype("int16")
    )
    return out


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    *,
    lags: Sequence[int] = (28, 35, 42, 49, 56, 63, 70),
    windows: Sequence[int] = (7, 14, 28, 56),
    ewm_alpha: float = DEFAULT_EWM_ALPHA,
) -> pd.DataFrame:
    """Tạo các đặc trưng độ trễ (lag), thống kê trượt (rolling), tỷ lệ khác 0 và EWM.

    Mọi đặc trưng đều bắt buộc có độ trễ tối thiểu 28 ngày (`min(lags) >= 28` và
    rolling/EWM tính trên `sales_shifted_28`) để tuân thủ Forecast Contract H = 28.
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

    for lag in lags:
        out[f"lag_{lag}"] = g_sales.shift(lag).astype("float32")

    sales_shifted_28 = out["lag_28"] if "lag_28" in out.columns else g_sales.shift(HORIZON_DAYS).astype("float32")
    g_shifted = sales_shifted_28.groupby(out["id"], observed=True)

    for w in windows:
        out[f"roll_mean_{w}"] = (
            g_shifted.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True).astype("float32")
        )
        out[f"roll_std_{w}"] = (
            g_shifted.rolling(w, min_periods=2)
            .std()
            .reset_index(level=0, drop=True)
            .fillna(0.0)
            .astype("float32")
        )

    is_positive_shifted = (sales_shifted_28 > 0).astype("float32").where(sales_shifted_28.notna())
    out["nonzero_ratio_28"] = (
        is_positive_shifted.groupby(out["id"], observed=True)
        .rolling(28, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )

    out["ewm_sales_28"] = (
        g_shifted.ewm(alpha=ewm_alpha, adjust=False)
        .mean()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )
    return out


def build_feature_matrix(
    df_clean: pd.DataFrame,
    *,
    drop_warmup: bool = True,
    max_lag_for_warmup: int = 70,
    ewm_alpha: float = DEFAULT_EWM_ALPHA,
) -> pd.DataFrame:
    """Chạy toàn bộ pipeline Feature Engineering từ bảng `sales_clean`."""
    df = df_clean.sort_values(["id", "d_num"]).reset_index(drop=True)
    verify_per_id_continuity(df)

    df = add_calendar_features(df)
    df = add_causal_price_features(df)
    df = add_lag_and_rolling_features(df, ewm_alpha=ewm_alpha)

    if drop_warmup:
        warmup_col = f"lag_{max_lag_for_warmup}"
        df = df.dropna(subset=[warmup_col]).reset_index(drop=True)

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
