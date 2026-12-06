"""Bộ kiểm thử toàn diện cho logic Feature Engineering và thiết kế Ablation Study.

Bao gồm 7 nhóm kiểm thử theo yêu cầu:
1. Dữ liệu giả lập nhỏ, kiểm tra bằng tay (hand-computable) cho lag, rolling mean/std,
   nonzero_ratio_28, EWM (alpha=0.10) và các đặc trưng giá lũy tiến (expanding price).
2. Kiểm thử chuỗi bị thiếu ngày (missing day gaps) để chứng minh sự sai lệch giữa
   shift theo dòng và shift theo ngày lịch, đồng thời xác nhận hàm bảo vệ chặn lỗi ngay lập tức.
3. Kiểm thử chống rò rỉ tương lai (Counterfactual Leakage Test): thay đổi `sales`, `sell_price`,
   `snap`, `event_name_1` sau Forecast Origin T_0 và xác minh các đặc trưng hợp lệ không đổi.
4. Kiểm thử Schema, kiểu dữ liệu (dtypes), NaN/Inf, số dòng và phạm vi ngày trên
   3 file thực tế `train.parquet`, `valid.parquet`, `test.parquet`.
5. Kiểm thử đảm bảo biến mục tiêu `sales` và `META_COLS` không bao giờ lọt vào ma trận `X`.
6. Kiểm thử chia tách thời gian (Temporal Split) và chặn việc fit thống kê/chọn đặc trưng
   trên dữ liệu có lẫn `valid` hoặc `test`.
7. Kiểm thử cấu hình Ablation Study theo nhóm (`baseline`, `lag`, `rolling`,
   `calendar/SNAP/event`, `price`, `full model`) và quy tắc chỉ dùng `valid` để chọn đặc trưng.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.data.prepare_data import find_project_root
from src.features.build_features import (
    ABLATION_EXPERIMENTS,
    ABLATION_FEATURE_GROUPS,
    CALENDAR_EVENT_SNAP_FEATURES,
    EXPECTED_SPLIT_COLUMNS,
    EXPECTED_SPLIT_DTYPES,
    FEATURE_COLS,
    LAG_FEATURES,
    META_COLS,
    PRICE_FEATURES,
    ROLLING_EWM_FEATURES,
    STATIC_ID_FEATURES,
    TARGET_COL,
    TEST_MAX_D_NUM,
    TEST_MIN_D_NUM,
    TRAIN_MAX_D_NUM,
    VALID_MAX_D_NUM,
    VALID_MIN_D_NUM,
    add_causal_price_features,
    add_lag_and_rolling_features,
    build_feature_matrix,
    extract_X_y,
    fit_train_only_statistics,
    split_temporal_datasets,
    validate_ablation_selection_protocol,
    verify_per_id_continuity,
)


def _make_toy_clean_series(n_days: int = 120) -> pd.DataFrame:
    """Tạo chuỗi dữ liệu chuẩn `sales_clean` giả lập với giá trị dễ tính nhẩm bằng tay."""
    dates = pd.date_range("2011-01-29", periods=n_days, freq="D")
    d_nums = np.arange(1, n_days + 1, dtype="int16")

    # Thiết kế doanh số từ d_1..d_n:
    # - d_1..d_7: [2, 0, 4, 0, 6, 2, 0] (tổng = 14, trung bình 7 ngày = 2.0, 4/7 ngày > 0)
    # - Các tuần tiếp theo lặp lại quy luật đơn giản để dễ tính tay
    base_week = [2, 0, 4, 0, 6, 2, 0]
    sales_vals = [base_week[(d - 1) % 7] for d in range(1, n_days + 1)]
    # Đặt giá trị đặc biệt tại d_57 = 10 để kiểm tra tại d_85 (vì 85 - 28 = 57)
    if n_days >= 57:
        sales_vals[56] = 10  # d_57

    # Thiết kế giá bán:
    # - d_1..d_10: 2.00
    # - d_11..d_20: 3.00
    # - d_21..n_days: 2.50
    prices = [
        2.00 if d <= 10 else (3.00 if d <= 20 else 2.50)
        for d in range(1, n_days + 1)
    ]

    df = pd.DataFrame(
        {
            "id": pd.Categorical(["FOODS_1_001_CA_1_evaluation"] * n_days),
            "item_id": pd.Categorical(["FOODS_1_001"] * n_days),
            "dept_id": pd.Categorical(["FOODS_1"] * n_days),
            "cat_id": pd.Categorical(["FOODS"] * n_days),
            "store_id": pd.Categorical(["CA_1"] * n_days),
            "state_id": pd.Categorical(["CA"] * n_days),
            "sales": np.array(sales_vals, dtype="int16"),
            "d_num": d_nums,
            "date": dates.astype("datetime64[us]"),
            "wm_yr_wk": np.array([11101 + (d - 1) // 7 for d in range(1, n_days + 1)], dtype="int16"),
            "weekday": pd.Categorical(dates.day_name()),
            "wday": np.array([((d - 1) % 7) + 1 for d in range(1, n_days + 1)], dtype="int8"),
            "month": dates.month.astype("int8"),
            "year": dates.year.astype("int16"),
            "event_name_1": pd.Categorical(
                ["SuperBowl" if d == 10 else "NoEvent" for d in range(1, n_days + 1)]
            ),
            "event_type_1": pd.Categorical(
                ["Sporting" if d == 10 else "NoEvent" for d in range(1, n_days + 1)]
            ),
            "event_name_2": pd.Categorical(["NoEvent"] * n_days),
            "event_type_2": pd.Categorical(["NoEvent"] * n_days),
            "snap": np.array([1 if (d % 10 == 0) else 0 for d in range(1, n_days + 1)], dtype="int8"),
            "sell_price": np.array(prices, dtype="float32"),
        }
    )
    return df


class TestFeatureEngineeringAndAblation(unittest.TestCase):
    """Kiểm thử toàn diện 7 yêu cầu cho Feature Engineering và Ablation Study."""

    def test_01_hand_computable_lag_rolling_nonzero_ewm_and_price(self) -> None:
        """Yêu cầu 1: Kiểm tra bằng tay lag, rolling mean/std, nonzero_ratio_28, EWM và expanding price."""
        df_raw = _make_toy_clean_series(n_days=90)
        df_feat = build_feature_matrix(df_raw, drop_warmup=False, ewm_alpha=0.10)

        # 1A. Kiểm tra tại ngày d_35 (index 34):
        # sales_shifted_28 tại d_29..d_35 chính là sales tại d_1..d_7 = [2, 0, 4, 0, 6, 2, 0]
        row_35 = df_feat.loc[df_feat["d_num"] == 35].iloc[0]
        expected_w7 = np.array([2.0, 0.0, 4.0, 0.0, 6.0, 2.0, 0.0], dtype="float64")

        self.assertAlmostEqual(float(row_35["lag_28"]), 0.0, places=6)  # sales(d_7) = 0
        self.assertAlmostEqual(float(row_35["roll_mean_7"]), float(np.mean(expected_w7)), places=6)  # 2.0
        self.assertAlmostEqual(float(row_35["roll_std_7"]), float(np.std(expected_w7, ddof=1)), places=6)  # sqrt(16/3)

        # Tại d_28 (chưa có bất kỳ quan sát nào của sales_shifted_28),
        # roll_mean_7 và nonzero_ratio_28 PHẢI là NaN (không được biến NaN thành 0.0)
        row_28 = df_feat.loc[df_feat["d_num"] == 28].iloc[0]
        self.assertTrue(np.isnan(row_28["roll_mean_7"]))
        self.assertTrue(np.isnan(row_28["nonzero_ratio_28"]))

        # Tại d_35, có đúng 7 quan sát thực của sales_shifted_28 (d_29..d_35 = sales d_1..d_7),
        # trong đó có 4 ngày > 0 -> nonzero_ratio_28 = 4 / 7 (chứ không phải 4 / 28 do trộn 21 số 0 giả!)
        self.assertAlmostEqual(float(row_35["nonzero_ratio_28"]), 4.0 / 7.0, places=6)

        # Kiểm tra EWM (alpha = 0.10) tại d_35 tính tay đệ quy từ d_29 (sales_1 = 2.0):
        expected_ewm = float(expected_w7[0])
        for x in expected_w7[1:]:
            expected_ewm = 0.10 * float(x) + 0.90 * expected_ewm
        self.assertAlmostEqual(float(row_35["ewm_sales_28"]), expected_ewm, places=6)

        # 1B. Kiểm tra tại ngày d_56 (index 55):
        # sales_shifted_28 tại d_29..d_56 chính là sales tại d_1..d_28 (4 tuần lặp lại [2, 0, 4, 0, 6, 2, 0])
        row_56 = df_feat.loc[df_feat["d_num"] == 56].iloc[0]
        expected_w28 = np.tile(expected_w7, 4)
        self.assertAlmostEqual(float(row_56["roll_mean_28"]), 2.0, places=6)
        self.assertAlmostEqual(
            float(row_56["roll_std_28"]), float(np.std(expected_w28, ddof=1)), places=6
        )
        # Trong 28 ngày d_1..d_28, mỗi tuần có 4/7 ngày > 0 -> tỷ lệ = 16 / 28 = 4 / 7
        self.assertAlmostEqual(float(row_56["nonzero_ratio_28"]), 16.0 / 28.0, places=6)

        # 1C. Kiểm tra tại ngày d_85 (sau khi qua ngưỡng warm-up 70 ngày):
        # d_85 - 28 = d_57 (đã gán sales = 10)
        row_85 = df_feat.loc[df_feat["d_num"] == 85].iloc[0]
        self.assertAlmostEqual(float(row_85["lag_28"]), 10.0, places=6)
        self.assertAlmostEqual(float(row_85["lag_35"]), 2.0, places=6)  # d_50: (50-1)%7 == 0 -> 2.0
        self.assertAlmostEqual(float(row_85["lag_70"]), 2.0, places=6)  # d_15: (15-1)%7 == 0 -> 2.0

        # 1D. Kiểm tra đặc trưng giá bán nhân quả (expanding window):
        # - Tại d_10: giá từ d_1..d_10 toàn bộ là 2.00 -> price_max=2.0, price_mean=2.0, price_nunique=1
        row_10 = df_feat.loc[df_feat["d_num"] == 10].iloc[0]
        self.assertAlmostEqual(float(row_10["price_max"]), 2.00, places=6)
        self.assertAlmostEqual(float(row_10["price_mean"]), 2.00, places=6)
        self.assertEqual(int(row_10["price_nunique"]), 1)

        # - Tại d_20: 10 ngày giá 2.00 + 10 ngày giá 3.00 -> price_max=3.0, price_mean=2.50, price_nunique=2
        row_20 = df_feat.loc[df_feat["d_num"] == 20].iloc[0]
        self.assertAlmostEqual(float(row_20["price_max"]), 3.00, places=6)
        self.assertAlmostEqual(float(row_20["price_mean"]), 2.50, places=6)
        self.assertAlmostEqual(float(row_20["price_norm"]), 3.00 / 3.00, places=6)
        self.assertAlmostEqual(float(row_20["price_rel_mean"]), 3.00 / 2.50, places=6)
        self.assertEqual(int(row_20["price_nunique"]), 2)

        # - Tại d_25: thêm 5 ngày giá 2.50 -> price_nunique tăng lên 3, price_max vẫn là 3.00
        row_25 = df_feat.loc[df_feat["d_num"] == 25].iloc[0]
        self.assertAlmostEqual(float(row_25["price_max"]), 3.00, places=6)
        self.assertAlmostEqual(float(row_25["price_mean"]), (20.0 + 30.0 + 5 * 2.5) / 25.0, places=6)
        self.assertEqual(int(row_25["price_nunique"]), 3)

    def test_02_missing_day_gap_detection_row_shift_vs_day_shift(self) -> None:
        """Yêu cầu 2: Kiểm thử chuỗi bị thiếu ngày để phát hiện shift theo dòng lệch với shift theo ngày."""
        df_complete = _make_toy_clean_series(n_days=60)
        # Đặt giá trị phân biệt tại d_14 (sales = 111) và d_15 (sales = 222)
        df_complete.loc[df_complete["d_num"] == 14, "sales"] = 111
        df_complete.loc[df_complete["d_num"] == 15, "sales"] = 222

        # Tạo bản sao bị khuyết mất ngày d_20 (tạo lỗ thủng ngày giữa d_19 và d_21)
        df_gapped = df_complete[df_complete["d_num"] != 20].reset_index(drop=True)

        # Chứng minh: Nếu dùng .shift(28) ngây thơ theo dòng trên chuỗi thủng ngày d_20,
        # tại ngày mục tiêu d_43 (cách d_15 đúng 28 ngày lịch: 43 - 28 = 15),
        # phép shift(28) theo dòng sẽ lấy nhầm giá trị của d_14 (111) thay vì d_15 (222)!
        naive_row_shift_at_d43 = float(
            df_gapped.assign(naive_lag28=df_gapped.groupby("id", observed=True)["sales"].shift(28))
            .loc[df_gapped["d_num"] == 43, "naive_lag28"]
            .iloc[0]
        )
        true_calendar_lag28_at_d43 = float(
            df_complete.loc[df_complete["d_num"] == 43 - 28, "sales"].iloc[0]
        )
        self.assertEqual(naive_row_shift_at_d43, 111.0)
        self.assertEqual(true_calendar_lag28_at_d43, 222.0)
        self.assertNotEqual(naive_row_shift_at_d43, true_calendar_lag28_at_d43)

        # Xác nhận các hàm trong pipeline phát hiện chuỗi thủng ngày và lập tức ném ValueError
        with self.assertRaisesRegex(ValueError, "khuyết ngày|thủng ngày"):
            verify_per_id_continuity(df_gapped)

        with self.assertRaisesRegex(ValueError, "khuyết ngày|thủng ngày"):
            add_lag_and_rolling_features(df_gapped)

        with self.assertRaisesRegex(ValueError, "khuyết ngày|thủng ngày"):
            add_causal_price_features(df_gapped)

        with self.assertRaisesRegex(ValueError, "khuyết ngày|thủng ngày"):
            build_feature_matrix(df_gapped, drop_warmup=False)

    def test_03_forecast_origin_counterfactual_leakage_test(self) -> None:
        """Yêu cầu 3: Thay đổi sales và các biến tương lai sau Forecast Origin T_0, xác minh feature hợp lệ không đổi."""
        # Giả lập chuỗi 120 ngày, chọn Forecast Origin T_0 = d_90, chân trời dự báo H = 28 (d_91..d_118)
        t0_origin = 90
        horizon = 28
        df_base = _make_toy_clean_series(n_days=120)
        feat_base = build_feature_matrix(df_base, drop_warmup=True)

        # Kịch bản 3A: Thay đổi đột biến `sales` ở toàn bộ các ngày tương lai d > T_0 (d_91..d_120)
        df_future_sales_changed = df_base.copy()
        df_future_sales_changed.loc[df_future_sales_changed["d_num"] > t0_origin, "sales"] = 9999
        feat_sales_changed = build_feature_matrix(df_future_sales_changed, drop_warmup=True)

        # (1) Tại mọi ngày <= T_0 (d_71..d_90), toàn bộ 48 đặc trưng phải giống hệt nhau 100%
        base_up_to_t0 = feat_base.loc[feat_base["d_num"] <= t0_origin, FEATURE_COLS].reset_index(drop=True)
        changed_up_to_t0 = feat_sales_changed.loc[
            feat_sales_changed["d_num"] <= t0_origin, FEATURE_COLS
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(base_up_to_t0, changed_up_to_t0, check_exact=True)

        # (2) Trên toàn bộ cửa sổ dự báo 28 ngày [T_0 + 1, T_0 + 28] (d_91..d_118),
        # toàn bộ các đặc trưng nội sinh từ `sales` (7 lag + 10 rolling/ewm) phải giống hệt nhau 100%!
        endogenous_sales_cols = LAG_FEATURES + ROLLING_EWM_FEATURES
        base_horizon_sales_feats = feat_base.loc[
            (feat_base["d_num"] > t0_origin) & (feat_base["d_num"] <= t0_origin + horizon),
            endogenous_sales_cols,
        ].reset_index(drop=True)
        changed_horizon_sales_feats = feat_sales_changed.loc[
            (feat_sales_changed["d_num"] > t0_origin)
            & (feat_sales_changed["d_num"] <= t0_origin + horizon),
            endogenous_sales_cols,
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            base_horizon_sales_feats, changed_horizon_sales_feats, check_exact=True
        )

        # Kịch bản 3B: Thay đổi giá bán (`sell_price` gấp 50 lần), `snap` và `event_name_1` sau T_0 (d > 90)
        df_future_exog_changed = df_base.copy()
        future_mask = df_future_exog_changed["d_num"] > t0_origin
        df_future_exog_changed.loc[future_mask, "sell_price"] = np.float32(150.0)
        df_future_exog_changed.loc[future_mask, "snap"] = np.int8(1)
        df_future_exog_changed.loc[future_mask, "event_name_1"] = "SuperBowl"

        feat_exog_changed = build_feature_matrix(df_future_exog_changed, drop_warmup=True)

        # Tại mọi ngày <= T_0 (d_71..d_90), toàn bộ 48 đặc trưng (đặc biệt là price_max, price_mean,
        # price_norm, price_rel_mean, price_change_w, price_nunique) KHÔNG ĐƯỢC THAY ĐỔI DÙ CHỈ 1 BIT!
        exog_changed_up_to_t0 = feat_exog_changed.loc[
            feat_exog_changed["d_num"] <= t0_origin, FEATURE_COLS
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(base_up_to_t0, exog_changed_up_to_t0, check_exact=True)

    def test_04_parquet_splits_schema_dtypes_and_integrity(self) -> None:
        """Yêu cầu 4: Kiểm tra schema, dtypes, NaN/Inf, số dòng và phạm vi của train/valid/test.parquet."""
        root = find_project_root()
        proc_dir = root / "data" / "processed"

        expected_specs = {
            "train.parquet": {
                "rows": 4_404_119,
                "unique_id": 3_048,
                "d_min": 71,
                "d_max": TRAIN_MAX_D_NUM,
                "date_min": "2011-04-09",
                "date_max": "2016-03-27",
                "n_days": 1_815,
            },
            "valid.parquet": {
                "rows": 85_346,
                "unique_id": 3_049,
                "d_min": VALID_MIN_D_NUM,
                "d_max": VALID_MAX_D_NUM,
                "date_min": "2016-03-28",
                "date_max": "2016-04-24",
                "n_days": 28,
            },
            "test.parquet": {
                "rows": 85_372,
                "unique_id": 3_049,
                "d_min": TEST_MIN_D_NUM,
                "d_max": TEST_MAX_D_NUM,
                "date_min": "2016-04-25",
                "date_max": "2016-05-22",
                "n_days": 28,
            },
        }

        for filename, spec in expected_specs.items():
            fpath = proc_dir / filename
            self.assertTrue(fpath.exists(), f"Thiếu file {fpath}")
            df = pd.read_parquet(fpath)

            # Kiểm tra danh sách và thứ tự 55 cột
            self.assertEqual(list(df.columns), EXPECTED_SPLIT_COLUMNS, f"Sai cột trong {filename}")

            # Kiểm tra kiểu dữ liệu từng cột
            for col, exp_dtype in EXPECTED_SPLIT_DTYPES.items():
                actual_dtype = str(df[col].dtype)
                self.assertTrue(
                    actual_dtype.startswith(exp_dtype),
                    f"{filename} cột {col}: dtype={actual_dtype}, kỳ vọng={exp_dtype}",
                )

            # Kiểm tra số dòng, số chuỗi id, khoảng d_num và khoảng ngày
            self.assertEqual(len(df), spec["rows"], f"Sai số dòng trong {filename}")
            self.assertEqual(int(df["id"].nunique()), spec["unique_id"], f"Sai số id trong {filename}")
            self.assertEqual(int(df["d_num"].min()), spec["d_min"])
            self.assertEqual(int(df["d_num"].max()), spec["d_max"])
            self.assertEqual(int(df["d_num"].nunique()), spec["n_days"])
            self.assertEqual(str(df["date"].min().date()), spec["date_min"])
            self.assertEqual(str(df["date"].max().date()), spec["date_max"])

            # Kiểm tra 0 NaN và 0 Inf
            self.assertEqual(int(df.isna().sum().sum()), 0, f"Có NaN trong {filename}")
            num_cols = df.select_dtypes(include=[np.number]).columns
            self.assertEqual(
                int(np.isinf(df[num_cols].to_numpy()).sum()), 0, f"Có Inf trong {filename}"
            )

    def test_05_target_sales_and_metadata_excluded_from_X(self) -> None:
        """Yêu cầu 5: Đảm bảo biến mục tiêu `sales` và `META_COLS` không bị đưa vào ma trận `X`."""
        self.assertEqual(TARGET_COL, "sales")
        self.assertNotIn(TARGET_COL, FEATURE_COLS)
        self.assertEqual(len(FEATURE_COLS), 48)
        self.assertTrue(set(META_COLS).isdisjoint(set(FEATURE_COLS)))
        self.assertEqual(
            set( [TARGET_COL] + META_COLS + FEATURE_COLS ),
            set(EXPECTED_SPLIT_COLUMNS),
        )

        df_toy = build_feature_matrix(_make_toy_clean_series(n_days=90), drop_warmup=True)
        X, y = extract_X_y(df_toy)
        self.assertNotIn("sales", X.columns)
        for mcol in META_COLS:
            self.assertNotIn(mcol, X.columns)
        self.assertEqual(list(X.columns), FEATURE_COLS)
        self.assertEqual(y.name, "sales")

        # Nếu cố tình truyền 'sales' hoặc cột metadata vào feature_cols -> phải ném ValueError
        with self.assertRaisesRegex(ValueError, "Rò rỉ nhãn"):
            extract_X_y(df_toy, feature_cols=FEATURE_COLS + ["sales"])

        with self.assertRaisesRegex(ValueError, "metadata"):
            extract_X_y(df_toy, feature_cols=FEATURE_COLS + ["d_num"])

    def test_06_temporal_split_and_train_only_fitting_guard(self) -> None:
        """Yêu cầu 6: Kiểm tra split thời gian không chồng lấp và chặn việc fit thống kê trên valid/test."""
        root = find_project_root()
        proc_dir = root / "data" / "processed"
        train_meta = pd.read_parquet(proc_dir / "train.parquet", columns=["id", "d_num", "date"])
        valid_meta = pd.read_parquet(proc_dir / "valid.parquet", columns=["id", "d_num", "date"])
        test_meta = pd.read_parquet(proc_dir / "test.parquet", columns=["id", "d_num", "date"])

        # Kiểm tra thứ tự thời gian nghiêm ngặt: max(train) < min(valid) <= max(valid) < min(test)
        self.assertLess(int(train_meta["d_num"].max()), int(valid_meta["d_num"].min()))
        self.assertLess(int(valid_meta["d_num"].max()), int(test_meta["d_num"].min()))
        self.assertLess(train_meta["date"].max(), valid_meta["date"].min())
        self.assertLess(valid_meta["date"].max(), test_meta["date"].min())

        # Tập ngày d_num giữa 3 tập hoàn toàn rời nhau
        train_days = set(train_meta["d_num"].unique())
        valid_days = set(valid_meta["d_num"].unique())
        test_days = set(test_meta["d_num"].unique())
        self.assertTrue(train_days.isdisjoint(valid_days))
        self.assertTrue(valid_days.isdisjoint(test_days))
        self.assertTrue(train_days.isdisjoint(test_days))

        # Kiểm tra hàm fit_train_only_statistics:
        # Tạo dữ liệu giả lập trải qua cả ranh giới train (<= 1885) và valid (1886..1890)
        df_toy = build_feature_matrix(_make_toy_clean_series(n_days=90), drop_warmup=True)
        # Gán d_num từ 1875..1894 (20 ngày)
        df_toy["d_num"] = np.arange(1875, 1875 + len(df_toy), dtype="int16")
        tr_part, va_part, _ = split_temporal_datasets(df_toy)

        # Khi chỉ truyền train_df -> chạy thành công
        stats = fit_train_only_statistics(tr_part)
        self.assertLessEqual(stats["max_d_num_used"], TRAIN_MAX_D_NUM)

        # Khi truyền nhầm dữ liệu có chứa valid_df -> phải báo lỗi ngay lập tức
        leaked_input = pd.concat([tr_part, va_part.iloc[:1]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Vi phạm nguyên tắc chống rò rỉ"):
            fit_train_only_statistics(leaked_input)

    def test_07_ablation_design_and_validation_selection_guard(self) -> None:
        """Yêu cầu 7: Kiểm tra thiết kế Ablation theo nhóm và quy tắc chỉ chọn feature trên tập valid."""
        # 5 nhóm đặc trưng phải phân hoạch đúng 48 cột trong FEATURE_COLS, đôi một rời nhau
        all_grouped_cols: list[str] = []
        for grp_name, cols in ABLATION_FEATURE_GROUPS.items():
            self.assertTrue(len(cols) > 0, f"Nhóm {grp_name} rỗng")
            for c in cols:
                self.assertIn(c, FEATURE_COLS, f"Đặc trưng {c} của nhóm {grp_name} không thuộc FEATURE_COLS")
            all_grouped_cols.extend(cols)

        self.assertEqual(len(all_grouped_cols), len(set(all_grouped_cols)), "Các nhóm đặc trưng bị trùng lặp cột")
        self.assertEqual(set(all_grouped_cols), set(FEATURE_COLS), "Hợp của 5 nhóm chưa phủ hết 48 FEATURE_COLS")

        # Kiểm tra đầy đủ các cấu hình Ablation bắt buộc (baseline, lag, rolling, calendar/SNAP/event, price, full)
        required_exps = {
            "M0_naive_seasonal_lag28",
            "M1_baseline_static_Plus_lag28",
            "M2_lag_group",
            "M3_lag_plus_rolling",
            "M4_lag_rolling_plus_calendar_snap_event",
            "M5_full_model",
            "L1_full_minus_lag",
            "L2_full_minus_rolling",
            "L3_full_minus_calendar_snap_event",
            "L4_full_minus_price",
        }
        self.assertTrue(required_exps.issubset(set(ABLATION_EXPERIMENTS.keys())))

        for exp_id, cfg in ABLATION_EXPERIMENTS.items():
            feats = cfg["features"]
            self.assertNotIn(TARGET_COL, feats, f"{exp_id} chứa biến mục tiêu")
            self.assertTrue(set(feats).isdisjoint(set(META_COLS)), f"{exp_id} chứa META_COLS")
            self.assertTrue(set(feats).issubset(set(FEATURE_COLS)), f"{exp_id} chứa cột lạ")

        # Kiểm tra quy tắc chống chọn đặc trưng trên tập test
        validate_ablation_selection_protocol(selection_split="valid", final_report_split="test")
        with self.assertRaisesRegex(ValueError, "không được dùng tập 'test' để lựa chọn đặc trưng"):
            validate_ablation_selection_protocol(selection_split="test", final_report_split="test")
        with self.assertRaisesRegex(ValueError, "chỉ được phép dùng 'valid'"):
            validate_ablation_selection_protocol(selection_split="train", final_report_split="test")

    def test_08_module_matches_notebook_parquet_outputs(self) -> None:
        """Xác minh hàm `build_feature_matrix` trong `src/features/build_features.py` khớp 100% với Parquet từ Notebook."""
        root = find_project_root()
        proc_dir = root / "data" / "processed"
        sample_ids = [
            "FOODS_1_001_CA_1_evaluation",
            "HOBBIES_1_001_CA_1_evaluation",
            "FOODS_3_595_CA_1_evaluation",  # chuỗi mở bán muộn nhất (d_1842)
        ]

        df_clean_sub = pd.read_parquet(
            proc_dir / "sales_clean.parquet",
            filters=[("id", "in", sample_ids)],
        )
        df_clean_sub["id"] = df_clean_sub["id"].cat.remove_unused_categories()
        recomputed = build_feature_matrix(df_clean_sub, drop_warmup=True)
        tr_re, va_re, te_re = split_temporal_datasets(recomputed)

        for split_name, re_df in [
            ("train.parquet", tr_re),
            ("valid.parquet", va_re),
            ("test.parquet", te_re),
        ]:
            saved_sub = pd.read_parquet(
                proc_dir / split_name,
                filters=[("id", "in", sample_ids)],
            ).sort_values(["id", "d_num"]).reset_index(drop=True)
            re_sorted = re_df.sort_values(["id", "d_num"]).reset_index(drop=True)

            self.assertEqual(len(re_sorted), len(saved_sub), f"Lệch số dòng ở {split_name}")
            pd.testing.assert_frame_equal(
                re_sorted[FEATURE_COLS + [TARGET_COL]],
                saved_sub[FEATURE_COLS + [TARGET_COL]],
                check_categorical=False,
                check_dtype=True,
                rtol=1e-5,
                atol=1e-6,
            )


if __name__ == "__main__":
    unittest.main()
