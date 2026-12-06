"""Bộ kiểm thử cho TASK 1 — Modeling Environment and Data Contract Audit.

Kiểm tra:
1. Tất cả thư viện Modeling (`lightgbm`, `scikit-learn`, `scipy`, `pyyaml`, `tqdm`, `joblib`)
   nạp thành công và LightGBM C++ hoạt động tốt trên Apple Silicon (`arm64`) với kiểu `category`.
2. Các artifact lỗi thời từ ngày 2026-10-26 đã được cách ly vào `archive_obsolete_20261026/`.
3. Cell 02 của `Modeling_pipeline.ipynb` sử dụng cơ chế tìm `ROOT` an toàn (không bao giờ trả về `/`)
   và thực thi thành công.
4. Nạp và kiểm định toàn diện hợp đồng dữ liệu trên `train.parquet`, `valid.parquet`, `test.parquet`:
   - Mã băm SHA-256 của `sales_clean.parquet` và `train/valid/test.parquet` giữ nguyên 100%.
   - Đồng nhất schema 55 cột, dtypes và bộ từ điển `cat.categories` của 9 cột phân loại.
   - Xác định đúng 48 cột `FEATURE_COLS`, loại trừ `sales` và 6 cột `META_COLS` khỏi `X`.
   - `0` NaN, `0` Inf, ranh giới thời gian `d_71..d_1885`, `d_1886..d_1913`, `d_1914..d_1941` liền kề.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import nbformat

from src.data.prepare_data import find_project_root
from src.features.build_features import FEATURE_COLS, META_COLS, TARGET_COL, extract_X_y
from src.modeling.data_contract import (
    CATEGORICAL_FEATURE_COLS,
    COLD_START_SERIES_ID,
    EXPECTED_PARQUET_SHA256,
    load_and_validate_modeling_data,
    verify_modeling_environment,
    verify_obsolete_artifacts_isolated,
)


class TestTask1ModelingEnvironmentAndContract(unittest.TestCase):
    """Kiểm thử toàn bộ tiêu chí nghiệm thu của TASK 1."""

    def test_01_modeling_environment_and_apple_silicon_lightgbm(self) -> None:
        env_report = verify_modeling_environment()
        self.assertEqual(env_report["lightgbm_apple_silicon_smoke_test"], "PASS")
        self.assertEqual(
            env_report["lightgbm_objectives_verified"],
            ["regression", "poisson", "tweedie"],
        )
        for req_pkg in (
            "numpy",
            "pandas",
            "pyarrow",
            "matplotlib",
            "seaborn",
            "scikit-learn",
            "scipy",
            "lightgbm",
            "pyyaml",
            "tqdm",
            "joblib",
        ):
            self.assertIn(req_pkg, env_report["packages"])

    def test_02_obsolete_artifacts_quarantined(self) -> None:
        iso_report = verify_obsolete_artifacts_isolated()
        self.assertFalse(iso_report["active_obsolete_artifacts_present"])
        # Thư mục archive chỉ tồn tại trên máy local (không đưa lên Git); nếu có thì phải đầy đủ.
        root = find_project_root()
        for archived_path, exists in iso_report["quarantined_files"].items():
            if (root / archived_path).parent.exists():
                self.assertTrue(exists, f"Thiếu file đã cách ly: {archived_path}")

    def test_03_modeling_pipeline_notebook_root_discovery_fix(self) -> None:
        root = find_project_root()
        nb_path = root / "Modeling_pipeline.ipynb"
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)

        cell2_src = nb.cells[2].source
        self.assertNotIn('while not (ROOT / "data" / "processed").exists()', cell2_src)
        self.assertIn("find_project_root", cell2_src)

        # Thực thi trực tiếp Cell 02 để xác nhận toàn bộ import và tìm ROOT chạy không lỗi
        ns: dict = {"__name__": "__main__"}
        exec(compile(cell2_src, filename="<Modeling_pipeline_cell_02>", mode="exec"), ns)
        self.assertEqual(ns["ROOT"], root)

        # Kiểm tra hàm _bootstrap_project_root chặn lỗi khi M5_PROJECT_ROOT="/"
        old_env = os.environ.get("M5_PROJECT_ROOT")
        try:
            os.environ["M5_PROJECT_ROOT"] = "/"
            with self.assertRaises(FileNotFoundError):
                ns["_bootstrap_project_root"]()
        finally:
            if old_env is None:
                os.environ.pop("M5_PROJECT_ROOT", None)
            else:
                os.environ["M5_PROJECT_ROOT"] = old_env

    def test_04_load_and_validate_all_three_datasets_contract(self) -> None:
        train_df, valid_df, test_df, report = load_and_validate_modeling_data(verify_sha256=True)

        # 1. Đúng 48 đặc trưng, loại trừ target và metadata
        self.assertEqual(report["feature_cols_count"], 48)
        self.assertEqual(report["feature_cols"], FEATURE_COLS)
        self.assertNotIn(TARGET_COL, report["feature_cols"])
        self.assertTrue(set(META_COLS).isdisjoint(set(report["feature_cols"])))

        # 2. Kiểm tra tách X, y thực tế trên valid và test
        X_val, y_val = extract_X_y(valid_df)
        X_tst, y_tst = extract_X_y(test_df)
        self.assertEqual(X_val.shape, (85_346, 48))
        self.assertEqual(X_tst.shape, (85_372, 48))
        self.assertNotIn("sales", X_val.columns)
        self.assertNotIn("sales", X_tst.columns)
        self.assertEqual(len(y_val), 85_346)
        self.assertEqual(len(y_tst), 85_372)

        # 3. Kiểm tra 9 cột phân loại đồng nhất bộ từ điển giữa train, valid, test
        self.assertEqual(len(CATEGORICAL_FEATURE_COLS), 9)
        self.assertEqual(report["category_counts_aligned"]["item_id"], 3049)
        self.assertEqual(report["category_counts_aligned"]["dept_id"], 7)
        self.assertEqual(report["category_counts_aligned"]["cat_id"], 3)

        # 4. Kiểm tra mã băm SHA-256 của cả 4 file Parquet không hề thay đổi
        self.assertEqual(set(report["parquet_integrity_hashes"].keys()), set(EXPECTED_PARQUET_SHA256.keys()))
        for fname, info in report["parquet_integrity_hashes"].items():
            self.assertTrue(info["matches_baseline"], f"File {fname} bị thay đổi SHA-256!")

        # 5. Kiểm tra mã cold-start duy nhất
        self.assertEqual(report["cold_start_series_id"], COLD_START_SERIES_ID)


if __name__ == "__main__":
    unittest.main()
