"""Kiểm thử phần pipeline chạy trọn vẹn của src/features/build_features.py (chuyển từ notebook FE)."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.build_features import (
    build_feature_matrix,
    last_window_boundaries,
    run_feature_pipeline,
    validate_sales_clean,
    validate_split_outputs,
    write_splits,
)
from src.modeling.data_contract import EXPECTED_PARQUET_SHA256

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
HAS_DATA = (PROCESSED / "sales_clean.parquet").exists() and (ROOT / "data" / "calendar.csv").exists()


class TestPipelineHelpers(unittest.TestCase):
    def test_last_window_boundaries_relative_like_notebook(self) -> None:
        df = pd.DataFrame({"d_num": np.arange(71, 1942)})
        self.assertEqual(last_window_boundaries(df), (1885, 1913, 1941))
        df2 = pd.DataFrame({"d_num": np.arange(1, 1501)})  # cắt dữ liệu ở d_1500
        self.assertEqual(last_window_boundaries(df2), (1444, 1472, 1500))

    def test_write_splits_atomic_and_complete(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        try:
            frames = {k: pd.DataFrame({"a": [1, 2]}) for k in ("train", "valid", "test")}
            paths = write_splits(frames, tmp)
            self.assertEqual(sorted(p.name for p in tmp.iterdir()), ["test.parquet", "train.parquet", "valid.parquet"])
            self.assertFalse(any(p.suffix == ".tmp" for p in tmp.iterdir()))
            pd.testing.assert_frame_equal(pd.read_parquet(paths["valid"]), frames["valid"])
        finally:
            shutil.rmtree(tmp)


@unittest.skipUnless(HAS_DATA, "data/processed/sales_clean.parquet và data/calendar.csv là bắt buộc")
class TestPipelineOnRealData(unittest.TestCase):
    def test_validate_sales_clean_accepts_real_and_rejects_broken(self) -> None:
        sc = pd.read_parquet(PROCESSED / "sales_clean.parquet").sort_values(["id", "d_num"]).reset_index(drop=True)
        report = validate_sales_clean(sc, ROOT / "data" / "calendar.csv", expected_stores={"CA_1"})
        self.assertEqual(report["Trùng khoá (id, d_num)"], 0)
        self.assertEqual(report["Số chuỗi id"], 3049)

        with self.assertRaisesRegex(ValueError, "Cửa hàng"):
            validate_sales_clean(sc, ROOT / "data" / "calendar.csv", expected_stores={"TX_1"})
        broken = sc.head(1000).copy()
        broken["sales"] = broken["sales"].astype("float32")
        with self.assertRaisesRegex(ValueError, "Kiểu dữ liệu `sales`"):
            validate_sales_clean(broken, ROOT / "data" / "calendar.csv")
        dup = pd.concat([sc.head(100), sc.head(1)], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Trùng khoá"):
            validate_sales_clean(dup, ROOT / "data" / "calendar.csv")

    def test_full_pipeline_reproduces_contract_files_byte_for_byte(self) -> None:
        """Lệnh mới phải tạo ra đúng 3 file parquet mà notebook đã tạo (SHA-256 trong hợp đồng dữ liệu)."""
        tmp = Path(tempfile.mkdtemp())
        try:
            report = run_feature_pipeline(ROOT, out_dir=tmp)
            self.assertEqual(report["boundaries"], {"train_max_d": 1885, "valid_max_d": 1913, "test_max_d": 1941})
            self.assertEqual(report["rows_dropped_warmup"], 213_430)
            for name in ("train.parquet", "valid.parquet", "test.parquet"):
                digest = hashlib.sha256((tmp / name).read_bytes()).hexdigest()
                self.assertEqual(digest, EXPECTED_PARQUET_SHA256[name], name)
        finally:
            shutil.rmtree(tmp)

    def test_split_validation_rejects_overlap(self) -> None:
        sc = pd.read_parquet(PROCESSED / "sales_clean.parquet", filters=[("id", "in", ["FOODS_1_001_CA_1_evaluation"])])
        sc["id"] = sc["id"].cat.remove_unused_categories()
        feats = build_feature_matrix(sc)
        tr, va, te = feats[feats.d_num <= 1885], feats[(feats.d_num > 1885) & (feats.d_num <= 1913)], feats[feats.d_num > 1913]
        validate_split_outputs(tr, va, te)
        with self.assertRaisesRegex(ValueError, "chồng lấn"):
            validate_split_outputs(tr, pd.concat([va, tr.tail(1)]), te)


if __name__ == "__main__":
    unittest.main()
