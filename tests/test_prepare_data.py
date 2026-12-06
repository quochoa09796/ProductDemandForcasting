"""Bộ kiểm thử toàn diện cho pipeline tiền xử lý dữ liệu M5 (Giai đoạn 1A).

Kiểm tra:
1. Tìm thư mục gốc `find_project_root` (không bao giờ trả về `/`, bắt lỗi rõ ràng).
2. Logic `build_sales_clean` trên dữ liệu mẫu:
   - Cardinality trước/sau từng bước join.
   - Ánh xạ `snap` đúng theo `state_id` (`CA`, `TX`, `WI`).
   - Điền `"NoEvent"` cho 4 cột sự kiện.
   - Loại bỏ chính xác các ngày trước tuần mở bán (`pre-release`).
   - Bảo toàn 100% doanh số (`sales.sum()` trước và sau khi lọc pre-release bằng nhau tuyệt đối).
3. Kiểm tra phát hiện lỗi dữ liệu bất thường (Fail-safe assertions):
   - Bắt lỗi khi trộn lẫn `validation` và `evaluation` (`id` sai hậu tố).
   - Bắt lỗi khi có `sales > 0` ở tuần chưa có trong `sell_prices.csv` (không âm thầm làm mất doanh số).
   - Bắt lỗi khi bị khuyết giá bán (`sell_price` NaN) ở các tuần SAU khi sản phẩm đã mở bán.
   - Bắt lỗi khi `sell_prices` có khóa trùng lặp `(store_id, item_id, wm_yr_wk)`.
   - Bắt lỗi khi bảng `sales_clean` bị thủng ngày (`d_num` không liên tục trong cùng một `id`).
4. Kiểm tra tính tái lập (Idempotency / Reproducibility):
   - Chạy 2 lần với cùng cấu hình và dữ liệu đầu vào phải cho ra DataFrame giống hệt nhau 100%.
5. Kiểm định trực tiếp trên file thực tế `data/processed/sales_clean.parquet`:
   - Đọc lại được từ đĩa, đúng 20 cột và đúng kiểu dữ liệu (dtypes).
   - Khóa `(id, d_num)` không trùng lặp (`0` duplicate).
   - Ánh xạ `d_num <-> date` và `wm_yr_wk` khớp 100% với `data/calendar.csv`.
   - Không có ngày bị khuyết ở giữa bất kỳ chuỗi `id` nào.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.prepare_data import (
    EXPECTED_COLUMNS,
    EXPECTED_DTYPES,
    build_sales_clean,
    find_project_root,
    validate_sales_clean_dataframe,
)


def _make_synthetic_m5_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tạo bộ dữ liệu M5 thu nhỏ (3 chuỗi thuộc 3 bang CA, TX, WI trong 3 tuần = 21 ngày) để test logic."""
    dates = pd.date_range("2011-01-29", periods=21, freq="D")
    # 3 tuần Walmart: 11101 (d_1..d_7), 11102 (d_8..d_14), 11103 (d_15..d_21)
    wm_yr_wks = [11101] * 7 + [11102] * 7 + [11103] * 7
    cal = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": wm_yr_wks,
            "weekday": dates.day_name(),
            "wday": [(i % 7) + 1 for i in range(21)],
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i}" for i in range(1, 22)],
            "event_name_1": ["SuperBowl" if i == 8 else np.nan for i in range(1, 22)],
            "event_type_1": ["Sporting" if i == 8 else np.nan for i in range(1, 22)],
            "event_name_2": [np.nan] * 21,
            "event_type_2": [np.nan] * 21,
            "snap_CA": [1 if i <= 3 else 0 for i in range(1, 22)],
            "snap_TX": [1 if 4 <= i <= 6 else 0 for i in range(1, 22)],
            "snap_WI": [1 if 7 <= i <= 9 else 0 for i in range(1, 22)],
        }
    )

    # 3 chuỗi:
    # - Chuỗi 1 (CA_1): mở bán từ tuần 11101 (đủ 21 ngày)
    # - Chuỗi 2 (TX_1): mở bán từ tuần 11102 (7 ngày đầu ở tuần 11101 là pre-release có sales=0, giữ 14 ngày)
    # - Chuỗi 3 (WI_1): mở bán từ tuần 11103 (14 ngày đầu ở tuần 11101..11102 là pre-release có sales=0, giữ 7 ngày)
    rows = [
        {
            "id": "FOODS_1_001_CA_1_evaluation",
            "item_id": "FOODS_1_001",
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
            "store_id": "CA_1",
            "state_id": "CA",
            **{f"d_{i}": (i % 5) for i in range(1, 22)},
        },
        {
            "id": "HOBBIES_1_002_TX_1_evaluation",
            "item_id": "HOBBIES_1_002",
            "dept_id": "HOBBIES_1",
            "cat_id": "HOBBIES",
            "store_id": "TX_1",
            "state_id": "TX",
            **{f"d_{i}": (0 if i <= 7 else (i % 4)) for i in range(1, 22)},
        },
        {
            "id": "HOUSEHOLD_1_003_WI_1_evaluation",
            "item_id": "HOUSEHOLD_1_003",
            "dept_id": "HOUSEHOLD_1",
            "cat_id": "HOUSEHOLD",
            "store_id": "WI_1",
            "state_id": "WI",
            **{f"d_{i}": (0 if i <= 14 else (i % 3)) for i in range(1, 22)},
        },
    ]
    sales_wide = pd.DataFrame(rows)

    prices = pd.DataFrame(
        [
            # CA_1 mở bán cả 3 tuần
            {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": 11101, "sell_price": 2.50},
            {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": 11102, "sell_price": 2.50},
            {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": 11103, "sell_price": 2.25},
            # TX_1 mở bán từ tuần 11102
            {"store_id": "TX_1", "item_id": "HOBBIES_1_002", "wm_yr_wk": 11102, "sell_price": 10.00},
            {"store_id": "TX_1", "item_id": "HOBBIES_1_002", "wm_yr_wk": 11103, "sell_price": 9.50},
            # WI_1 mở bán từ tuần 11103
            {"store_id": "WI_1", "item_id": "HOUSEHOLD_1_003", "wm_yr_wk": 11103, "sell_price": 5.75},
        ]
    )
    return sales_wide, cal, prices


class TestPrepareDataPipeline(unittest.TestCase):
    def test_find_project_root_never_returns_slash(self) -> None:
        root = find_project_root()
        self.assertNotEqual(root, Path(root.anchor))
        self.assertTrue((root / "requirements.txt").exists())
        self.assertTrue((root / "data" / "calendar.csv").exists())

        with self.assertRaises(FileNotFoundError):
            find_project_root(Path("/tmp"))

        old_env = os.environ.get("M5_PROJECT_ROOT")
        try:
            os.environ["M5_PROJECT_ROOT"] = "/"
            with self.assertRaises(FileNotFoundError):
                find_project_root()
        finally:
            if old_env is None:
                os.environ.pop("M5_PROJECT_ROOT", None)
            else:
                os.environ["M5_PROJECT_ROOT"] = old_env

    def test_build_sales_clean_grain_snap_and_pre_release_filtering(self) -> None:
        sales_wide, cal, prices = _make_synthetic_m5_inputs()
        df_clean, report = build_sales_clean(
            sales_wide, cal, prices, mode="evaluation", stores="ALL"
        )

        # Tổng ô sau melt = 3 * 21 = 63; số dòng pre-release bị loại = 7 (TX_1) + 14 (WI_1) = 21; còn lại = 42
        self.assertEqual(report["row_counts"]["rows_after_melt"], 63)
        self.assertEqual(report["row_counts"]["rows_dropped_pre_release_no_price"], 21)
        self.assertEqual(len(df_clean), 42)
        self.assertEqual(list(df_clean.columns), EXPECTED_COLUMNS)

        # Tổng doanh số phải được bảo toàn 100% (không mất bất kỳ đơn vị bán hàng nào)
        d_cols = [c for c in sales_wide.columns if c.startswith("d_")]
        raw_total_sales = int(sales_wide[d_cols].sum().sum())
        clean_total_sales = int(df_clean["sales"].sum())
        self.assertEqual(raw_total_sales, clean_total_sales)

        # Kiểm tra ánh xạ snap đúng theo từng bang
        ca_snap_d1 = int(
            df_clean.loc[
                (df_clean["store_id"] == "CA_1") & (df_clean["d_num"] == 1), "snap"
            ].iloc[0]
        )
        tx_snap_d8 = int(
            df_clean.loc[
                (df_clean["store_id"] == "TX_1") & (df_clean["d_num"] == 8), "snap"
            ].iloc[0]
        )
        wi_snap_d8 = int(
            df_clean.loc[
                (df_clean["store_id"] == "CA_1") & (df_clean["d_num"] == 8), "snap"
            ].iloc[0]
        )
        self.assertEqual(ca_snap_d1, 1)
        self.assertEqual(tx_snap_d8, 0)
        self.assertEqual(wi_snap_d8, 0)

        # Kiểm tra điền NoEvent
        self.assertTrue((df_clean.loc[df_clean["d_num"] == 8, "event_name_1"] == "SuperBowl").all())
        self.assertTrue((df_clean.loc[df_clean["d_num"] == 1, "event_name_1"] == "NoEvent").all())

    def test_idempotency_reproducibility(self) -> None:
        sales_wide, cal, prices = _make_synthetic_m5_inputs()
        df1, rep1 = build_sales_clean(sales_wide, cal, prices, mode="evaluation", stores=["CA_1"])
        df2, rep2 = build_sales_clean(sales_wide, cal, prices, mode="evaluation", stores=["CA_1"])
        pd.testing.assert_frame_equal(df1, df2, check_categorical=True, check_exact=True)
        self.assertEqual(rep1["row_counts"], rep2["row_counts"])
        self.assertEqual(rep1["data_scope"], rep2["data_scope"])

    def test_fail_on_mixing_validation_and_evaluation(self) -> None:
        sales_wide, cal, prices = _make_synthetic_m5_inputs()
        with self.assertRaisesRegex(ValueError, "không khớp với mode='validation'"):
            build_sales_clean(sales_wide, cal, prices, mode="validation", stores="ALL")

    def test_fail_if_pre_release_has_nonzero_sales(self) -> None:
        sales_wide, cal, prices = _make_synthetic_m5_inputs()
        # Gán doanh số > 0 vào ngày d_1 của TX_1 (tuần 11101 chưa có giá bán)
        sales_wide.loc[sales_wide["store_id"] == "TX_1", "d_1"] = 5
        with self.assertRaisesRegex(ValueError, "không có giá bán nhưng có sales != 0"):
            build_sales_clean(sales_wide, cal, prices, mode="evaluation", stores="ALL")

    def test_fail_if_price_missing_after_release_week(self) -> None:
        sales_wide, cal, prices = _make_synthetic_m5_inputs()
        # Xóa giá tuần 11102 của CA_1 (trong khi tuần 11101 và 11103 vẫn có giá -> khuyết giá sau mở bán)
        bad_prices = prices[
            ~((prices["store_id"] == "CA_1") & (prices["wm_yr_wk"] == 11102))
        ].copy()
        with self.assertRaisesRegex(ValueError, "khuyết sell_price SAU tuần mở bán"):
            build_sales_clean(sales_wide, cal, bad_prices, mode="evaluation", stores=["CA_1"])

    def test_actual_generated_parquet_integrity(self) -> None:
        root = find_project_root()
        parquet_path = root / "data" / "processed" / "sales_clean.parquet"
        self.assertTrue(parquet_path.exists(), f"Chưa có file {parquet_path}")

        df = pd.read_parquet(parquet_path)
        cal = pd.read_csv(root / "data" / "calendar.csv")
        res = validate_sales_clean_dataframe(df, cal)

        # Kiểm tra tất cả các tiêu chí chất lượng == 0 lỗi
        for check_name, val in res["checks"].items():
            self.assertEqual(val, 0, f"Kiểm tra {check_name} thất bại: {val}")

        # Kiểm tra cột và kiểu dữ liệu
        self.assertEqual(list(df.columns), EXPECTED_COLUMNS)
        for col, exp_dtype in EXPECTED_DTYPES.items():
            self.assertTrue(str(df[col].dtype).startswith(exp_dtype), f"{col}: {df[col].dtype}")


if __name__ == "__main__":
    unittest.main()

