"""Pipeline tiền xử lý dữ liệu chuẩn M5 Walmart Demand Forecasting (Giai đoạn 1A).

Chức năng chính:
- Đọc dữ liệu CSV gốc từ thư mục `data/` (`calendar.csv`, `sell_prices.csv`,
  và `sales_train_evaluation.csv` hoặc `sales_train_validation.csv` tùy theo `--mode`).
- Không bao giờ gộp chung `validation` và `evaluation`.
- Lọc phạm vi cửa hàng theo cấu hình (`--stores CA_1` mặc định hoặc `ALL` / danh sách cụ thể).
- Chuyển từ dạng Wide sang Long với grain `(id, d_num)`.
- Join `calendar.csv` (Many-to-One theo `d_num`) và ánh xạ đúng cột `snap` theo `state_id`.
- Điền `"NoEvent"` cho 4 cột sự kiện vào các ngày không có sự kiện.
- Left join `sell_prices.csv` (Many-to-One theo `(store_id, item_id, wm_yr_wk)`),
  kiểm tra nghiêm ngặt các dòng không có giá:
    + Phải nằm hoàn toàn trước tuần mở bán đầu tiên (`min_wm_yr_wk`) của từng `(store_id, item_id)`.
    + Phải có `sales == 0` tuyệt đối 100% (không làm mất bất kỳ giao dịch bán hàng nào).
- Loại bỏ các dòng trước tuần mở bán (pre-release), chuẩn hóa đúng 20 cột và kiểu dữ liệu,
  kiểm tra tính liên tục ngày `d_num` trong từng `id`, kiểm tra khóa duy nhất `(id, d_num)`,
  và ghi nguyên tử (atomic write) ra `data/processed/sales_clean.parquet`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT_ENV = "M5_PROJECT_ROOT"
PROJECT_MARKERS = ("requirements.txt", "data/calendar.csv")

EXPECTED_COLUMNS: list[str] = [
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
]

EXPECTED_DTYPES: dict[str, str] = {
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
}

ID_COLS: list[str] = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
EVENT_COLS: list[str] = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]
CATEGORY_COLS: list[str] = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "weekday",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
]


def find_project_root(start_dir: Path | None = None) -> Path:
    """Tìm thư mục gốc dự án dựa trên biến môi trường hoặc markers. Không bao giờ trả về `/`."""

    def is_root(p: Path) -> bool:
        return p != Path(p.anchor) and all((p / m).exists() for m in PROJECT_MARKERS)

    env_val = os.environ.get(PROJECT_ROOT_ENV)
    if env_val:
        p = Path(env_val).expanduser().resolve()
        if not is_root(p):
            raise FileNotFoundError(
                f"{PROJECT_ROOT_ENV}={env_val} không hợp lệ (thiếu {PROJECT_MARKERS})."
            )
        return p

    cwd = (start_dir or Path.cwd()).resolve()
    for candidate in (cwd, *cwd.parents):
        if is_root(candidate):
            return candidate

    raise FileNotFoundError(
        f"Không tìm thấy thư mục gốc dự án từ {cwd} (cần {PROJECT_MARKERS}). "
        f"Hãy chạy từ thư mục dự án hoặc đặt biến môi trường {PROJECT_ROOT_ENV}."
    )


def parse_stores_arg(stores_arg: str | Sequence[str] | None) -> list[str] | None:
    """Chuyển tham số stores (VD 'CA_1', 'CA_1,CA_2', 'ALL', None) thành danh sách hoặc None (tất cả)."""
    if stores_arg is None:
        return ["CA_1"]
    if isinstance(stores_arg, str):
        cleaned = [s.strip() for s in stores_arg.split(",") if s.strip()]
        if not cleaned or (len(cleaned) == 1 and cleaned[0].upper() == "ALL"):
            return None
        return cleaned
    cleaned_list = [str(s).strip() for s in stores_arg if str(s).strip()]
    if not cleaned_list or (len(cleaned_list) == 1 and cleaned_list[0].upper() == "ALL"):
        return None
    return cleaned_list


def prepare_calendar(calendar_df: pd.DataFrame) -> pd.DataFrame:
    """Kiểm tra và chuẩn hóa bảng calendar trước khi join."""
    required_cols = {
        "date",
        "wm_yr_wk",
        "weekday",
        "wday",
        "month",
        "year",
        "d",
        "event_name_1",
        "event_type_1",
        "event_name_2",
        "event_type_2",
        "snap_CA",
        "snap_TX",
        "snap_WI",
    }
    missing_cols = required_cols - set(calendar_df.columns)
    if missing_cols:
        raise ValueError(f"calendar.csv thiếu các cột bắt buộc: {sorted(missing_cols)}")

    if calendar_df["d"].duplicated().any():
        raise ValueError("calendar.csv có khóa `d` bị trùng lặp.")
    if calendar_df["date"].duplicated().any():
        raise ValueError("calendar.csv có cột `date` bị trùng lặp.")

    cal = calendar_df.copy()
    if not cal["d"].str.startswith("d_").all():
        raise ValueError("Cột `d` trong calendar.csv không đúng định dạng 'd_<int>'.")

    cal["d_num"] = cal["d"].str[2:].astype("int16")
    cal["date"] = pd.to_datetime(cal["date"], format="%Y-%m-%d", errors="raise").astype(
        "datetime64[us]"
    )
    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype("int16")
    cal["wday"] = cal["wday"].astype("int8")
    cal["month"] = cal["month"].astype("int8")
    cal["year"] = cal["year"].astype("int16")
    cal["snap_CA"] = cal["snap_CA"].astype("int8")
    cal["snap_TX"] = cal["snap_TX"].astype("int8")
    cal["snap_WI"] = cal["snap_WI"].astype("int8")

    for col in EVENT_COLS:
        cal[col] = cal[col].fillna("NoEvent").astype(str)

    # Kiểm tra d_num liên tục từ 1..N
    sorted_d = np.sort(cal["d_num"].to_numpy())
    if sorted_d[0] != 1 or not np.all(np.diff(sorted_d) == 1):
        raise ValueError("d_num trong calendar.csv không liên tục bắt đầu từ 1.")

    return cal


def prepare_sell_prices(prices_df: pd.DataFrame, stores: list[str] | None = None) -> pd.DataFrame:
    """Kiểm tra và chuẩn hóa bảng sell_prices trước khi join."""
    required_cols = {"store_id", "item_id", "wm_yr_wk", "sell_price"}
    missing_cols = required_cols - set(prices_df.columns)
    if missing_cols:
        raise ValueError(f"sell_prices.csv thiếu các cột bắt buộc: {sorted(missing_cols)}")

    sp = prices_df
    if stores is not None:
        sp = sp[sp["store_id"].isin(stores)].copy()
    else:
        sp = sp.copy()

    if sp.empty:
        raise ValueError(f"Không có dữ liệu giá bán cho phạm vi cửa hàng: {stores}")

    if sp.isna().any().any():
        raise ValueError("sell_prices.csv có giá trị thiếu (NaN).")

    if (sp["sell_price"] <= 0).any():
        raise ValueError("sell_prices.csv có mức giá <= 0 bất hợp lệ.")

    dup_count = int(sp.duplicated(["store_id", "item_id", "wm_yr_wk"]).sum())
    if dup_count > 0:
        raise ValueError(
            f"sell_prices.csv có {dup_count} dòng trùng khóa (store_id, item_id, wm_yr_wk)."
        )

    sp["wm_yr_wk"] = sp["wm_yr_wk"].astype("int16")
    sp["sell_price"] = sp["sell_price"].astype("float32")
    return sp[["store_id", "item_id", "wm_yr_wk", "sell_price"]]


def build_sales_clean(
    sales_wide_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    *,
    mode: str = "evaluation",
    stores: Sequence[str] | None = ("CA_1",),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Thực thi toàn bộ pipeline biến đổi từ bảng dữ liệu gốc sang bảng `sales_clean` chuẩn.

    Trả về:
        (df_clean, audit_report)
    """
    t0 = time.time()
    if mode not in ("evaluation", "validation"):
        raise ValueError(f"mode phải là 'evaluation' hoặc 'validation', nhận được: {mode!r}")

    store_list = parse_stores_arg(stores)

    # 1. Kiểm tra bảng sales wide đầu vào
    missing_id_cols = set(ID_COLS) - set(sales_wide_df.columns)
    if missing_id_cols:
        raise ValueError(f"Bảng sales thiếu các cột định danh: {sorted(missing_id_cols)}")

    d_cols = [c for c in sales_wide_df.columns if c.startswith("d_")]
    if not d_cols:
        raise ValueError("Bảng sales không có các cột ngày d_*.")

    expected_suffix = f"_{mode}"
    if not sales_wide_df["id"].str.endswith(expected_suffix).all():
        raise ValueError(
            f"Phát hiện cột `id` không khớp với mode={mode!r} (cần hậu tố {expected_suffix!r}). "
            "Không được trộn lẫn dữ liệu validation và evaluation."
        )

    if sales_wide_df["id"].duplicated().any():
        raise ValueError("Bảng sales đầu vào có `id` bị trùng lặp.")
    if sales_wide_df.duplicated(["item_id", "store_id"]).any():
        raise ValueError("Bảng sales đầu vào có cặp `(item_id, store_id)` bị trùng lặp.")

    raw_wide_rows = len(sales_wide_df)
    available_stores = set(sales_wide_df["store_id"].unique())
    if store_list is not None:
        unknown_stores = sorted(set(store_list) - available_stores)
        if unknown_stores:
            raise ValueError(
                f"Cửa hàng cấu hình {unknown_stores} không tồn tại trong dữ liệu gốc "
                f"(các cửa hàng hợp lệ: {sorted(available_stores)})."
            )
        sales_filtered = sales_wide_df[sales_wide_df["store_id"].isin(store_list)].copy()
    else:
        sales_filtered = sales_wide_df.copy()

    filtered_wide_rows = len(sales_filtered)
    if filtered_wide_rows == 0:
        raise ValueError("Không còn dòng nào trong bảng sales sau khi lọc cửa hàng.")

    if sales_filtered[ID_COLS + d_cols].isna().any().any():
        raise ValueError("Bảng sales có chứa giá trị NaN.")

    # Kiểm tra miền giá trị sales không âm và vừa int16
    min_sales_wide = int(sales_filtered[d_cols].min().min())
    max_sales_wide = int(sales_filtered[d_cols].max().max())
    if min_sales_wide < 0:
        raise ValueError(f"Phát hiện doanh số âm trong dữ liệu gốc: min={min_sales_wide}")
    if max_sales_wide > np.iinfo(np.int16).max:
        raise ValueError(f"Doanh số vượt quá giới hạn int16: max={max_sales_wide}")

    # 2. Chuẩn hóa Calendar & Sell Prices
    cal = prepare_calendar(calendar_df)
    sp = prepare_sell_prices(prices_df, store_list)

    # 3. Chuyển từ Wide sang Long (Melt)
    sales_long = sales_filtered[ID_COLS + d_cols].melt(
        id_vars=ID_COLS,
        value_vars=d_cols,
        var_name="d",
        value_name="sales",
    )
    rows_after_melt = len(sales_long)
    expected_melt_rows = filtered_wide_rows * len(d_cols)
    if rows_after_melt != expected_melt_rows:
        raise RuntimeError(
            f"Số dòng sau melt ({rows_after_melt}) != {filtered_wide_rows} * {len(d_cols)} ({expected_melt_rows})."
        )

    sales_long["sales"] = sales_long["sales"].astype("int16")
    sales_long["d_num"] = sales_long["d"].str[2:].astype("int16")
    sales_long.drop(columns=["d"], inplace=True)

    # 4. Join 1: Sales Long + Calendar (Many-to-One trên d_num)
    cal_cols_for_join = [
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
        "snap_CA",
        "snap_TX",
        "snap_WI",
    ]
    unmatched_d_nums = set(sales_long["d_num"].unique()) - set(cal["d_num"].unique())
    if unmatched_d_nums:
        raise ValueError(f"Có ngày d_num trong sales không khớp với calendar: {sorted(unmatched_d_nums)}")

    merged_cal = sales_long.merge(
        cal[cal_cols_for_join],
        on="d_num",
        how="left",
        validate="many_to_one",
    )
    rows_after_cal_join = len(merged_cal)
    if rows_after_cal_join != rows_after_melt:
        raise RuntimeError(
            f"Cardinality lỗi sau khi join calendar: trước={rows_after_melt}, sau={rows_after_cal_join}"
        )

    # Ánh xạ cờ snap đúng theo state_id của từng chuỗi
    state_arr = merged_cal["state_id"].to_numpy()
    unknown_states = set( np.unique(state_arr) ) - {"CA", "TX", "WI"}
    if unknown_states:
        raise ValueError(f"Phát hiện state_id không hợp lệ: {sorted(unknown_states)}")

    merged_cal["snap"] = np.select(
        [state_arr == "CA", state_arr == "TX", state_arr == "WI"],
        [merged_cal["snap_CA"], merged_cal["snap_TX"], merged_cal["snap_WI"]],
        default=-1,
    ).astype("int8")
    if (merged_cal["snap"] < 0).any():
        raise ValueError("Lỗi ánh xạ cột `snap` theo `state_id`.")

    merged_cal.drop(columns=["snap_CA", "snap_TX", "snap_WI"], inplace=True)

    # 5. Join 2: Left Join với sell_prices theo (store_id, item_id, wm_yr_wk)
    # Kiểm tra trước tất cả các cặp (store_id, item_id) trong sales đều có trong sell_prices
    sales_pairs = set(
         sales_filtered[["store_id", "item_id"]].itertuples(index=False, name=None)
    )
    price_pairs = set(sp[["store_id", "item_id"]].itertuples(index=False, name=None))
    missing_item_pairs = sales_pairs - price_pairs
    if missing_item_pairs:
        raise ValueError(
            f"Có {len(missing_item_pairs)} cặp (store_id, item_id) hoàn toàn không có trong sell_prices.csv."
        )

    # Tính tuần mở bán đầu tiên (min_wm_yr_wk) cho từng (store_id, item_id)
    first_release_wk = (
        sp.groupby(["store_id", "item_id"], observed=True)["wm_yr_wk"]
        .min()
        .rename("release_wm_yr_wk")
        .reset_index()
    )

    merged_all = merged_cal.merge(
        sp,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
        validate="many_to_one",
    )
    rows_after_price_left_join = len(merged_all)
    if rows_after_price_left_join != rows_after_cal_join:
        raise RuntimeError(
            f"Cardinality lỗi sau khi left join sell_prices: trước={rows_after_cal_join}, "
            f"sau={rows_after_price_left_join}"
        )

    merged_all = merged_all.merge(
        first_release_wk,
        on=["store_id", "item_id"],
        how="left",
        validate="many_to_one",
    )

    missing_price_mask = merged_all["sell_price"].isna()
    pre_release_mask = merged_all["wm_yr_wk"] < merged_all["release_wm_yr_wk"]

    # Kiểm tra 1: Mọi dòng thiếu giá có đúng là dòng trước tuần mở bán không?
    missing_after_release_count = int((missing_price_mask & ~pre_release_mask).sum())
    if missing_after_release_count > 0:
        raise ValueError(
            f"Phát hiện {missing_after_release_count} dòng bị khuyết sell_price SAU tuần mở bán đầu tiên!"
        )

    # Kiểm tra 2: Trong các dòng thiếu giá (trước tuần mở bán), có dòng nào có sales > 0 không?
    nonzero_sales_without_price = int((missing_price_mask & (merged_all["sales"] != 0)).sum())
    if nonzero_sales_without_price > 0:
        raise ValueError(
            f"Phát hiện {nonzero_sales_without_price} dòng không có giá bán nhưng có sales != 0! "
            "Không thể tự động loại bỏ vì sẽ làm mất doanh số thực tế."
        )

    rows_dropped_pre_release = int(missing_price_mask.sum())

    # Lọc bỏ các ngày trước khi sản phẩm mở bán (pre-release)
    df_clean = merged_all.loc[~missing_price_mask, EXPECTED_COLUMNS].copy()
    rows_after_clean = len(df_clean)

    # 6. Sắp xếp chuẩn theo (id, d_num) và ép kiểu dữ liệu (dtypes)
    # Chuyển sang category sau khi lọc để danh mục sạch và tối ưu RAM
    for col in CATEGORY_COLS:
        df_clean[col] = df_clean[col].astype("category")

    df_clean["sales"] = df_clean["sales"].astype("int16")
    df_clean["d_num"] = df_clean["d_num"].astype("int16")
    df_clean["date"] = df_clean["date"].astype("datetime64[us]")
    df_clean["wm_yr_wk"] = df_clean["wm_yr_wk"].astype("int16")
    df_clean["wday"] = df_clean["wday"].astype("int8")
    df_clean["month"] = df_clean["month"].astype("int8")
    df_clean["year"] = df_clean["year"].astype("int16")
    df_clean["snap"] = df_clean["snap"].astype("int8")
    df_clean["sell_price"] = df_clean["sell_price"].astype("float32")

    df_clean = df_clean.sort_values(["id", "d_num"]).reset_index(drop=True)

    # 7. Chạy toàn bộ kiểm định chất lượng bắt buộc trên bảng đầu ra
    validation_report = validate_sales_clean_dataframe(df_clean, cal)

    elapsed = round(time.time() - t0, 2)
    audit_report: dict[str, Any] = {
        "mode": mode,
        "stores_filter": store_list if store_list is not None else "ALL",
        "row_counts": {
            "raw_wide_rows_total": raw_wide_rows,
            "filtered_wide_rows": filtered_wide_rows,
            "days_in_wide": len(d_cols),
            "rows_after_melt": rows_after_melt,
            "rows_after_calendar_join": rows_after_cal_join,
            "rows_after_price_left_join": rows_after_price_left_join,
            "rows_dropped_pre_release_no_price": rows_dropped_pre_release,
            "nonzero_sales_in_dropped_rows": nonzero_sales_without_price,
            "missing_price_after_release_rows": missing_after_release_count,
            "final_clean_rows": rows_after_clean,
        },
        "data_scope": validation_report["scope"],
        "quality_checks": validation_report["checks"],
        "schema_dtypes": {c: str(df_clean[c].dtype) for c in df_clean.columns},
        "memory_mb": round(float(df_clean.memory_usage(deep=True).sum() / 1024**2), 2),
        "elapsed_seconds": elapsed,
    }
    return df_clean, audit_report


def validate_sales_clean_dataframe(
    df: pd.DataFrame,
    calendar_df: pd.DataFrame,
) -> dict[str, Any]:
    """Xác minh toàn diện bảng `sales_clean` (schema, dtypes, khóa, lịch, tính liên tục theo từng id)."""
    errors: list[str] = []

    # 1. Kiểm tra danh sách cột và thứ tự cột
    actual_cols = list(df.columns)
    if actual_cols != EXPECTED_COLUMNS:
        errors.append(
            f"Danh sách/thứ tự cột không khớp chuẩn. Hiện tại={actual_cols}, Kỳ vọng={EXPECTED_COLUMNS}"
        )

    # 2. Kiểm tra kiểu dữ liệu từng cột
    for col, expected_prefix in EXPECTED_DTYPES.items():
        if col in df.columns:
            actual_dtype = str(df[col].dtype)
            if not actual_dtype.startswith(expected_prefix):
                errors.append(f"Cột `{col}` có dtype={actual_dtype}, kỳ vọng={expected_prefix}")

    # 3. Kiểm tra các điều kiện chất lượng dữ liệu
    nan_count = int(df.isna().sum().sum())
    dup_key_count = int(df.duplicated(["id", "d_num"]).sum())
    dup_item_store_d_count = int(df.duplicated(["item_id", "store_id", "d_num"]).sum())
    neg_sales_count = int((df["sales"] < 0).sum())
    nonpos_price_count = int((df["sell_price"] <= 0).sum())
    invalid_snap_count = int((~df["snap"].isin([0, 1])).sum())

    # 4. Kiểm tra ánh xạ d_num <-> date với calendar
    cal = calendar_df.copy()
    if "d_num" not in cal.columns:
        cal["d_num"] = cal["d"].str[2:].astype("int16")
    cal["date"] = pd.to_datetime(cal["date"]).astype("datetime64[us]")
    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype("int16")

    pairs = df[["d_num", "date", "wm_yr_wk"]].drop_duplicates()
    merged_cal_check = pairs.merge(
        cal[["d_num", "date", "wm_yr_wk"]],
        on="d_num",
        how="left",
        suffixes=("", "_cal"),
    )
    calendar_date_mismatch = int(
        (
            (merged_cal_check["date"] != merged_cal_check["date_cal"])
            | (merged_cal_check["wm_yr_wk"] != merged_cal_check["wm_yr_wk_cal"])
        ).sum()
    )

    # 5. Kiểm tra tính liên tục của d_num bên trong từng chuỗi id (không có ngày bị thủng ở giữa)
    per_id = df.groupby("id", observed=True)["d_num"].agg(["min", "max", "size", "nunique"])
    internal_gap_series_count = int(
        ((per_id["max"] - per_id["min"] + 1 != per_id["size"]) | (per_id["size"] != per_id["nunique"])).sum()
    )

    # Kiểm tra mọi chuỗi đều kéo dài đến ngày cuối cùng của tập dữ liệu
    global_max_d = int(df["d_num"].max())
    series_not_reaching_end_count = int((per_id["max"] != global_max_d).sum())

    checks = {
        "nan_cells": nan_count,
        "duplicate_id_d_num": dup_key_count,
        "duplicate_item_store_d_num": dup_item_store_d_count,
        "negative_sales": neg_sales_count,
        "non_positive_sell_price": nonpos_price_count,
        "invalid_snap_values": invalid_snap_count,
        "calendar_mapping_mismatches": calendar_date_mismatch,
        "series_with_internal_d_num_gaps": internal_gap_series_count,
        "series_not_reaching_max_d_num": series_not_reaching_end_count,
    }
    for check_name, val in checks.items():
        if val != 0:
            errors.append(f"{check_name} = {val} (kỳ vọng 0)")

    scope = {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "unique_id": int(df["id"].nunique()),
        "unique_item_id": int(df["item_id"].nunique()),
        "unique_dept_id": int(df["dept_id"].nunique()),
        "unique_cat_id": int(df["cat_id"].nunique()),
        "unique_store_id": int(df["store_id"].nunique()),
        "stores": sorted(map(str, df["store_id"].unique())),
        "unique_state_id": int(df["state_id"].nunique()),
        "states": sorted(map(str, df["state_id"].unique())),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "d_num_min": int(df["d_num"].min()),
        "d_num_max": int(df["d_num"].max()),
        "unique_days": int(df["d_num"].nunique()),
        "wm_yr_wk_min": int(df["wm_yr_wk"].min()),
        "wm_yr_wk_max": int(df["wm_yr_wk"].max()),
        "id_suffixes": sorted({str(s).rsplit("_", 1)[-1] for s in df["id"].unique()}),
    }

    if errors:
        raise ValueError(
            "Kiểm định chất lượng `sales_clean` THẤT BẠI:\n  - " + "\n  - ".join(errors)
        )

    return {"scope": scope, "checks": checks}


def run_preprocessing_pipeline(
    *,
    root_dir: Path | None = None,
    mode: str = "evaluation",
    stores: Sequence[str] | str | None = "CA_1",
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Đọc các file CSV gốc từ `data/`, chạy biến đổi + kiểm định, và ghi ra Parquet."""
    root = find_project_root(root_dir)
    data_dir = root / "data"
    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    sales_filename = (
        "sales_train_evaluation.csv" if mode == "evaluation" else "sales_train_validation.csv"
    )
    sales_csv_path = data_dir / sales_filename
    calendar_csv_path = data_dir / "calendar.csv"
    prices_csv_path = data_dir / "sell_prices.csv"

    for p in (sales_csv_path, calendar_csv_path, prices_csv_path):
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy file CSV gốc bắt buộc: {p}")

    out_parquet = output_path if output_path is not None else (processed_dir / "sales_clean.parquet")
    out_parquet = Path(out_parquet).resolve()
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Đang đọc dữ liệu CSV gốc từ {data_dir} (mode={mode}, stores={stores})...")
    sales_wide_df = pd.read_csv(sales_csv_path)
    calendar_df = pd.read_csv(calendar_csv_path)
    prices_df = pd.read_csv(prices_csv_path)

    print("[2/4] Đang thực hiện Melt, Join Calendar & Sell Prices và kiểm định dữ liệu...")
    df_clean, report = build_sales_clean(
        sales_wide_df,
        calendar_df,
        prices_df,
        mode=mode,
        stores=parse_stores_arg(stores),
    )

    # Atomic write: ghi vào file tạm rồi mới replace để tránh tạo file hỏng nếu có sự cố
    tmp_parquet = out_parquet.with_suffix(".parquet.tmp")
    print(f"[3/4] Kiểm định ĐẠT 100%. Đang ghi file Parquet: {out_parquet}...")
    df_clean.to_parquet(tmp_parquet, index=False, compression="snappy")
    tmp_parquet.replace(out_parquet)

    # Đọc ngược lại từ đĩa để xác minh file Parquet không lỗi và bảo toàn 100% schema
    print("[4/4] Đang đọc lại file Parquet từ đĩa để xác minh toàn vẹn...")
    reloaded_df = pd.read_parquet(out_parquet)
    reloaded_validation = validate_sales_clean_dataframe(reloaded_df, calendar_df)
    if reloaded_validation["scope"] != report["data_scope"]:
        raise RuntimeError("Phạm vi dữ liệu sau khi đọc lại từ Parquet không khớp với trước khi ghi!")

    report["output_parquet_path"] = str(out_parquet)
    report["output_parquet_size_mb"] = round(out_parquet.stat().st_size / 1024**2, 2)

    meta_path = out_parquet.with_name(f"{out_parquet.stem}_metadata.json")
    meta_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n================ BÁO CÁO TIỀN XỬ LÝ M5 ================")
    print(f"Nguồn sales CSV              : {sales_csv_path.name}")
    print(f"Chế độ (mode)                : {report['mode']}")
    print(f"Phạm vi cửa hàng             : {report['stores_filter']}")
    rc = report["row_counts"]
    print(f"Số chuỗi gốc (10 cửa hàng)   : {rc['raw_wide_rows_total']:,}")
    print(f"Số chuỗi sau lọc cửa hàng    : {rc['filtered_wide_rows']:,}")
    print(f"Số ngày trong bảng wide      : {rc['days_in_wide']:,}")
    print(f"Số dòng sau khi Melt         : {rc['rows_after_melt']:,}")
    print(f"Số dòng sau Join Calendar    : {rc['rows_after_calendar_join']:,}")
    print(f"Số dòng bị loại (pre-release): {rc['rows_dropped_pre_release_no_price']:,} (sales != 0 trong số này: {rc['nonzero_sales_in_dropped_rows']})")
    print(f"Số dòng sạch cuối cùng       : {rc['final_clean_rows']:,} dòng x {report['data_scope']['cols']} cột")
    sc = report["data_scope"]
    print(f"Số chuỗi id duy nhất         : {sc['unique_id']:,} (item_id: {sc['unique_item_id']:,}, store_id: {sc['stores']})")
    print(f"Khoảng ngày thực tế          : {sc['date_min']} -> {sc['date_max']} (d_{sc['d_num_min']} -> d_{sc['d_num_max']}, {sc['unique_days']} ngày)")
    print(f"Dung lượng file Parquet      : {report['output_parquet_size_mb']} MB (RAM: {report['memory_mb']} MB)")
    print(f"Thời gian hoàn tất           : {report['elapsed_seconds']}s")
    print("========================================================")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Khôi phục và chạy pipeline tiền xử lý dữ liệu M5 tạo sales_clean.parquet."
    )
    parser.add_argument(
        "--mode",
        choices=["evaluation", "validation"],
        default="evaluation",
        help="Chọn nguồn dữ liệu: 'evaluation' (d_1..d_1941) hoặc 'validation' (d_1..d_1913). Mặc định: evaluation.",
    )
    parser.add_argument(
        "--stores",
        type=str,
        default="CA_1",
        help="Danh sách mã cửa hàng cách nhau bởi dấu phẩy (VD: 'CA_1' hoặc 'CA_1,TX_1') hoặc 'ALL' cho cả 10 cửa hàng. Mặc định: CA_1.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Đường dẫn file Parquet đầu ra (mặc định: data/processed/sales_clean.parquet).",
    )
    args = parser.parse_args(argv)
    run_preprocessing_pipeline(mode=args.mode, stores=args.stores, output_path=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

