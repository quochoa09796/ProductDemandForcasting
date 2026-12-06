# Mô hình cuối (dùng cho triển khai)

Bản sao của run `20261116T045139Z_lgbm_final_test_d2f7bc` (CP5, 2026-11-16).

| File | Nội dung |
|---|---|
| `model.txt` | LightGBM Booster (Poisson, 41 đặc trưng, 743 cây), refit trên d_71..d_1913 |
| `metadata.json` | Đặc trưng, tham số đã resolve, khoảng ngày, mã băm dữ liệu/code, phiên bản thư viện |
| `config.yaml` | Cấu hình đã dùng (bản đóng băng: `configs/lgbm_final.yaml`) |
| `metrics_test.json` | Kết quả đánh giá Test một lần: `WRMSSE_CA1_hier = 0.5162` |
| `feature_importance.json` | Độ quan trọng gain/split |

## Nạp và dự báo

```python
import lightgbm as lgb, json, numpy as np
from src.features.build_features import extract_X_y

booster = lgb.Booster(model_file="models/final/model.txt")
features = json.load(open("models/final/metadata.json"))["features"]
X, _ = extract_X_y(feature_rows, features)      # feature_rows: bảng 55 cột như train.parquet
pred = np.clip(booster.predict(X), 0, None)     # dự báo không âm
```

`feature_rows` phải được tạo bằng `src/features/build_features.py` với cùng hợp đồng dữ liệu (48 cột đặc trưng,
kiểu `category` cho 9 cột phân loại). Tập Test đã được đánh giá một lần; `config.yaml` ở đây có
`final_test_eval: true`, nhưng `train.py` từ chối chấm lại Test khi `reports/modeling/FINAL_TEST_EVALUATED.lock` tồn tại.
