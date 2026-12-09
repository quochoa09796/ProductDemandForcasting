# Thiết Kế Và Triển Khai Quy Trình MLOps Cho Hệ Thống Dự Báo Nhu Cầu Sản Phẩm
*(Design and Implementation of an MLOps Pipeline for a Product Demand Forecasting System)*

Đồ án chuyên ngành ngành Kỹ thuật phần mềm / Khoa học dữ liệu.

---

## 📖 1. Giới thiệu bài toán

Hệ thống tập trung giải quyết bài toán **Dự báo nhu cầu chuỗi cung ứng bán lẻ (Retail Demand Forecasting)** trên tập dữ liệu chuẩn **M5 Forecasting (Walmart)** từ Kaggle:
- **Mục tiêu:** Dự báo chính xác số lượng bán ra của từng sản phẩm tại từng cửa hàng trong **28 ngày tiếp theo** (từ ngày $T+1$ đến $T+28$).
- **Thách thức kỹ thuật:**
  1. **Quy mô dữ liệu lớn:** Toàn bộ 10 cửa hàng trong tập M5 gốc gồm 30.490 chuỗi sản phẩm × 1.941 ngày (~59,18 triệu ô, tương ứng **46.881.677 dòng** sau khi loại bỏ các tuần trước khi sản phẩm mở bán). Trong cấu hình mặc định chạy trên máy cá nhân, pipeline lọc cửa hàng **`CA_1`** (3.049 chuỗi, **4.788.267 dòng** sau khi lọc ngày chưa mở bán) và hỗ trợ mở rộng ra toàn bộ 10 cửa hàng qua tham số CLI `--stores ALL`.
  2. **Dữ liệu phân tán nhiều số 0 (Zero-Inflated / Intermittent Demand):** Hơn 55% ngày bán có doanh số bằng 0, phân phối lệch phải mạnh mẽ.
  3. **Nguy cơ rò rỉ thông tin tương lai (Data Leakage):** Dự báo trước 28 ngày đòi hỏi toàn bộ thông tin lịch sử phải được dịch chuyển tối thiểu 28 ngày (`shift >= 28`).
  4. **Nghẽn tài nguyên trên máy cá nhân:** Các file CSV gốc quá nặng, dễ gây tràn bộ nhớ (Out-Of-Memory) khi huấn luyện.

---

## 🏗️ 2. Kiến trúc tổng thể của Pipeline (MLOps Flow)

Quy trình MLOps được thiết kế tuần tự, tối ưu hóa qua từng giai đoạn và sử dụng định dạng **Parquet (Snappy)** giúp nén dung lượng, tăng tốc độ đọc ghi gấp hàng chục lần so với CSV truyền thống:

```mermaid
flowchart TD
    A["Dữ liệu gốc (data/*.csv)"] --> B["Bước 1: src/data/prepare_data.py"]
    B --> C["data/processed/sales_clean.parquet"]
    C --> E["Bước 2: src/features/build_features.py (notebook FE chỉ gọi module)"]
    E --> F["Tập Train, Valid (CV), Test (parquet)"]
    C --> D["Bước 3: EDA_pipeline.ipynb"]
    F --> D
    F --> G["Bước 4: src/modeling (train, experiments) + Modeling_pipeline.ipynb"]
    G --> H["Mỗi lần chạy: models/runs/<run_id>/ (model.txt, metadata.json, metrics)"]
    G --> I["Readiness gate → refit → đánh giá Test một lần (src/modeling/final.py)"]
    I --> J["Mô hình triển khai: models/final/ + reports/modeling/"]
```

---

## 📂 3. Chi tiết các Notebook Pipeline vừa tạo

Bộ 3 Notebook được chuẩn hóa lại toàn diện từ các file nghiên cứu thô ban đầu (`EDA.ipynb`, `FeatureEnggineering.ipynb`, `Modeling.ipynb`):

### 📊 3.1. `EDA_pipeline.ipynb` – Khám Phá & Phân Tích Dữ Liệu
Tập trung làm sáng tỏ bản chất chuỗi thời gian bán lẻ để định hướng cho kỹ thuật tạo đặc trưng:
- **Xử lý Zero-Sales & Phân loại Syntetos-Boylan:** Chỉ ra 55.2% ngày có số bán bằng 0; 72% chuỗi thuộc nhóm *Intermittent* (nhu cầu gián đoạn) và 17.9% thuộc nhóm *Lumpy* (thất thường). Điều này gợi ý dùng hàm mất mát cho dữ liệu đếm (Poisson/Tweedie) thay cho MSE; so sánh thực nghiệm ở CP4 chọn Poisson, nhưng chênh lệch với Tweedie 1.1 chỉ ~0.5% (`reports/modeling/objectives.md`).
- **Tính chu kỳ theo tuần (Day-of-Week Effect):** Thứ Bảy và Chủ nhật có sức mua cao hơn ngày thường **41.7%**.
- **Chương trình tem phiếu thực phẩm (SNAP):** Ngày mở phát tem phiếu làm doanh số nhóm hàng `FOODS` tăng vọt **+12.3%** so với ngày thường.
- **Tác động của ngày lễ/sự kiện:** Các ngày SuperBowl, LaborDay kích cầu mạnh (+18% đến +28%), trong khi Giáng sinh (25/12) doanh số giảm về 0 do siêu thị đóng cửa.
- **Độ co giãn theo giá (Price Elasticity):** Khi sản phẩm giảm giá dưới mức trung bình của chính nó, sản lượng bán ra tăng gấp 1.2 – 1.4 lần.
- **Hệ số tự tương quan (Autocorrelation - ACF):** Đạt các đỉnh tại các bội số của 7 ngày (7, 14, 21, 28, 35,...), chứng minh chu kỳ tuần lặp lại rất đều đặn.

---

### ⚙️ 3.2. `src/features/build_features.py` + `FeatureEngineering_pipeline.ipynb` – Kỹ Thuật Tạo Đặc Trưng
Toàn bộ logic nằm trong module `src/features/build_features.py` (nguồn duy nhất); notebook chỉ gọi các hàm của module
và hiển thị kết quả. Chạy cả bước không cần notebook: `python -m src.features.build_features`
(kết quả giống từng byte với file notebook đã tạo, được kiểm thử bằng SHA-256).
Khắc phục hoàn toàn tình trạng chạy quá 45 phút và nghẽn RAM >12GB của file cũ bằng **Vectorization** và **Groupby trực tiếp**:
- **Nguyên tắc chống rò rỉ dữ liệu (Preventing Data Leakage):** Mọi đặc trưng chuỗi thời gian đều bắt buộc trễ ít nhất 28 ngày (`shift >= 28`) để đảm bảo mô hình không "nhìn thấy trước" doanh số của chu kỳ dự báo.
- **48 Đặc Trưng Đầu Vào (`FEATURE_COLS`, trong 55 cột của parquet = 48 đặc trưng + `sales` + 6 cột metadata):**
  0. **Nhóm Định danh (5):** `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id` (kiểu `category`; `store_id`, `state_id` là hằng số khi chỉ chạy CA_1).
  1. **Nhóm Lịch, Sự kiện & SNAP (19):** `month`, `year`, `event_name_1`, `event_type_1`, `event_name_2`, `event_type_2`, `snap`, `week_number`, `day_of_month`, `day_of_week`, `is_weekend`, `month_start`, `month_end`, `quarter_start`, `quarter_end`, `year_start`, `year_end`, `season`, `has_event`.
  2. **Nhóm Giá bán (7, tính lũy tiến nhân quả ≤ t):** `sell_price`, `price_max`, `price_mean`, `price_norm` (giá hiện tại / giá max), `price_rel_mean` (giá hiện tại / giá TB), `price_change_w` (% đổi giá sau 7 ngày), `price_nunique`.
  3. **Nhóm Trễ Lịch Sử (Lags, 7):** Các độ trễ bội số của 7: `lag_28`, `lag_35`, `lag_42`, `lag_49`, `lag_56`, `lag_63`, `lag_70`.
  4. **Nhóm Thống Kê Trượt (Rolling Statistics, 8):** Trung bình và độ lệch chuẩn trượt trên chuỗi dịch 28 ngày: `roll_mean_7`, `roll_std_7`, `roll_mean_14`, `roll_std_14`, `roll_mean_28`, `roll_std_28`, `roll_mean_56`, `roll_std_56`.
  5. **Đặc trưng độ đều đặn & EWM (2):** `nonzero_ratio_28` (tỷ lệ ngày có bán trong tháng), `ewm_sales_28` (trung bình hàm mũ `alpha=0.10`).
- **Phân chia tập dữ liệu theo thời gian (Time-Based Splitting):**
  - **Train Set:** 4.404.119 dòng (từ `2011-04-09` đến `2016-03-27`).
  - **Validation Set (CV):** 85.346 dòng (28 ngày từ `2016-03-28` đến `2016-04-24`).
  - **Test Set:** 85.372 dòng (28 ngày cuối cùng từ `2016-04-25` đến `2016-05-22`).
- **Thời gian thực thi:** **~11 giây** (lệnh CLI), tiêu thụ RAM **~600 MB** (tiết kiệm 95% tài nguyên so với bản cũ).

---

### 🤖 3.3. Modeling (`src/modeling/` + `Modeling_pipeline.ipynb`)

`Modeling_pipeline.ipynb` chỉ điều phối; logic nằm trong các module đã kiểm thử:

| Module | Vai trò |
|---|---|
| `src/modeling/metrics.py` | WRMSSE phân cấp CA_1: 4 cấp (store total, category, department, item). Trọng số = doanh thu trong `(origin-28, origin]`; mẫu số = toàn bộ lịch sử từ ngày bán đầu tiên (float64); khớp dự báo theo khóa `(id, d_num)`; không fallback âm thầm. |
| `src/modeling/baselines.py` | 5 baseline chỉ dùng lịch sử ≤ origin: zero, `lag28_naive` (M0), `seasonal_naive_7`, `ma28_flat`, `roll_mean_7_lag28`. |
| `src/modeling/protocol.py` | Origin d_1885 (Validation), d_1857 (backtest chứa Easter 2016), d_1913 (Test) và khóa Test `FINAL_TEST_EVAL = False`. |
| `src/modeling/train.py` + `configs/*.yaml` | Huấn luyện LightGBM theo cấu hình, lưu run có phiên bản trong `models/runs/<run_id>/`. |
| `src/modeling/experiments.py` | So sánh objective, ablation M0–M5/L1–L4, training window. |
| `src/modeling/error_analysis.py` | Lỗi theo horizon, department, demand class (chỉ dùng lịch sử ≤ origin), bias, zero, importance. |
| `src/modeling/final.py` | Readiness gate → refit d_71..d_1913 với số vòng cố định → đánh giá Test **một lần** (có file khóa). |
| `src/modeling/evaluation.py`, `persistence.py` | Dựng thước đo + thực tế cho một origin; lưu run có phiên bản kèm metadata (commit git, mã băm code/dữ liệu, phiên bản thư viện). |

**Quy trình đã thực hiện (CP0 → CP5):**
1. **CP0 – Tái lập môi trường:** ghim phiên bản thư viện, lock file, script libomp; đưa `src/`, `tests/`, `configs/` vào Git.
2. **CP1 – Thước đo:** cài đặt lại WRMSSE đúng định nghĩa M5 cho 4 tầng của CA_1; 8 kiểm thử + đối chiếu với một cách tính độc lập.
3. **CP2 – Baseline & giao thức:** 5 baseline; khóa tập Test bằng code; mỗi lần chạy lưu vào thư mục riêng.
4. **CP3 – LightGBM đầu tiên:** huấn luyện theo cấu hình, bật bagging thật sự, chạy lại cho kết quả giống hệt từng bit.
5. **CP4 – Thực nghiệm:** so sánh 5 hàm mục tiêu, 10 cấu hình ablation (M0–M5, L1–L4), 3 cửa sổ huấn luyện trên 2 origin
   (d_1885 Validation, d_1857 backtest chứa Easter); chọn theo quy tắc khai báo trước.
6. **CP5 – Mô hình cuối:** LightGBM **Poisson**, **41 đặc trưng** (bỏ nhóm lag), **toàn bộ lịch sử**, **743 cây**;
   refit trên d_71..d_1913 và đánh giá Test một lần.

**`WRMSSE_CA1_hier` là thước đo riêng cho CA_1, không so sánh được với leaderboard M5 chính thức.**
Kết quả cũ (WRMSSE 0.8599 / 0.9476) là **lỗi thời**; artifact cũ được cách ly ở `*/archive_obsolete_20261026/` trên máy local và không đưa lên Git.

---

## 📈 4. Bảng Kết Quả Thực Nghiệm

| Tiêu chí so sánh | File Code Cũ (`*.ipynb`) | Pipeline Mới (`*_pipeline.ipynb`) | Cải thiện |
|---|---|---|---|
| **Thời gian Feature Engineering** | > 45 phút | **~25 giây** | **Nhanh hơn 100 lần** |
| **Dung lượng RAM cần thiết** | > 12 GB (dễ crash OOM) | **~600 MB - 1 GB** | **Tiết kiệm >90% RAM** |
| **Định dạng trung gian** | CSV cồng kềnh | **Parquet (Snappy)** | Nhẹ, giữ nguyên kiểu dữ liệu |
| **Bảo vệ chống rò rỉ dữ liệu** | Thủ công | **Tự động hóa với shift >= 28** | Chống Overfitting triệt để |

### Validation (origin d_1885, d_1886..d_1913) — dùng để chọn mô hình
Điểm LightGBM là *selection score* (early stopping trên chính cửa sổ này) nên lạc quan.

| Mô hình | Store | Category | Department | Item (L12) | **WRMSSE_CA1_hier** |
|---|---|---|---|---|---|
| LightGBM cuối (Poisson, 41 feature, toàn bộ lịch sử) | 0.2433 | 0.3229 | 0.4125 | 0.7951 | **0.4435** |
| Baseline tốt nhất: `lag28_naive` | 0.5054 | 0.5953 | 0.7071 | 1.0906 | 0.7246 |
| Baseline `ma28_flat` (tốt nhất ở cấp item) | 1.1158 | 1.0823 | 1.0957 | 0.8351 | 1.0322 |

Cấu hình cuối được chọn theo quy tắc khai báo trước (`reports/modeling/SELECTION_PROTOCOL.md`): trung bình hier trên
d_1885 và d_1857. Chi tiết: `reports/modeling/{objectives,ablation,windows,selection}.*`.

### Test (origin d_1913, d_1914..d_1941) — đánh giá MỘT LẦN, không dùng để chọn
Refit trên d_71..d_1913 với 743 vòng cố định. Báo cáo: `reports/modeling/final_test.md`.

| Mô hình | Store | Category | Department | Item (L12) | **WRMSSE_CA1_hier** |
|---|---|---|---|---|---|
| LightGBM cuối | 0.3525 | 0.4356 | 0.4786 | 0.7981 | **0.5162** |
| Baseline tốt nhất trên Test: `seasonal_naive_7` | 0.4725 | 0.5362 | 0.5829 | 1.0476 | 0.6598 |
| `lag28_naive` | 0.5006 | 0.5581 | 0.6039 | 1.1006 | 0.6908 |

Mô hình cuối giảm **21,8%** sai số so với baseline tốt nhất trên Test và thắng mọi baseline ở cả 4 tầng.

Hạn chế đã ghi nhận trên Test: mô hình dự báo thấp hơn thực tế **−4.9%** ở cấp cửa hàng (nhu cầu kỳ Test cao hơn
Validation; đặc trưng trễ ≥ 28 ngày phản ứng chậm). Không chỉnh mô hình sau khi xem Test.

---

## 📁 5. Cấu trúc thư mục dự án

```text
ProductDemandForcasting/
├── data/                              # KHÔNG có trên Git: tải bộ M5 từ Kaggle vào đây
│   ├── calendar.csv                   # Lịch, tuần, sự kiện và cờ SNAP (1.969 ngày)
│   ├── sell_prices.csv                # Giá bán theo cửa hàng, sản phẩm, tuần (6.841.121 dòng)
│   ├── sales_train_evaluation.csv     # Doanh số d_1 đến d_1941 (30.490 chuỗi)
│   ├── sales_train_validation.csv     # Doanh số d_1 đến d_1913 (30.490 chuỗi)
│   ├── sample_submission.csv          # Mẫu nộp kết quả Kaggle
│   └── processed/
│       ├── sales_clean.parquet        # Dữ liệu sạch đã lọc ngày chưa mở bán (4.788.267 dòng cho CA_1)
│       ├── sales_clean_metadata.json  # Metadata & kết quả kiểm định của bước tiền xử lý
│       ├── train.parquet              # Tập train (4.404.119 dòng)
│       ├── valid.parquet              # Tập validation / CV (85.346 dòng)
│       └── test.parquet               # Tập test (85.372 dòng)
├── src/
│   ├── data/prepare_data.py           # [Bước 1] Tiền xử lý & kiểm định dữ liệu từ CSV gốc
│   ├── features/build_features.py     # [Bước 2] 48 đặc trưng, chia tập, ghi parquet, cấu hình ablation
│   └── modeling/                      # [Bước 4] metrics, baselines, protocol, train, experiments, final
├── tests/                             # 57 kiểm thử unittest
├── configs/                           # lgbm_base.yaml, lgbm_final.yaml (đã đóng băng)
├── scripts/setup_lightgbm_libomp_macos.sh
├── models/
│   ├── runs/<run_id>/                 # model.txt, metadata.json, config.yaml, predictions, metrics (git-ignored)
│   └── final/                         # Mô hình cuối dùng cho triển khai (model.txt, metadata.json, config.yaml)
├── reports/
│   └── modeling/                      # Tóm tắt nghiên cứu, lựa chọn, báo cáo Test cuối
├── EDA_pipeline.ipynb                 # Phân tích khám phá dữ liệu chuẩn hóa
├── FeatureEngineering_pipeline.ipynb  # Trình bày bước tạo đặc trưng (gọi src/features)
├── Modeling_pipeline.ipynb            # Lớp điều phối Modeling (gọi src/modeling)
├── requirements.txt                   # Phụ thuộc trực tiếp (ghim ==)
├── requirements-lock.txt              # Khóa đầy đủ môi trường
├── .gitignore                         # Bỏ qua dữ liệu nặng và cache
└── README.md                          # Tài liệu hướng dẫn đồ án
```

---

## 🚀 6. Hướng dẫn chạy hệ thống từ đầu

### Bước 1: Tạo môi trường và cài đặt thư viện (tái lập được)
- **Python:** 3.13.15 (ghi trong `.python-version`). Đã kiểm chứng trên macOS arm64 (Apple Silicon).
- **`requirements.txt`:** các phụ thuộc trực tiếp, ghim `==`.
- **`requirements-lock.txt`:** khóa đầy đủ (gồm phụ thuộc bắc cầu) từ `pip freeze` của môi trường đã tạo kết quả.

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
# macOS: LightGBM cần libomp. Hoặc `brew install libomp`, hoặc chạy script (idempotent):
scripts/setup_lightgbm_libomp_macos.sh .venv
```

**Vì sao cần bước libomp?** Wheel `lightgbm-4.7.0` cho macOS arm64 liên kết `@rpath/libomp.dylib` và chỉ tìm ở
`/opt/homebrew/opt/libomp/lib` hoặc `/opt/local/lib/libomp`. Nếu không có Homebrew libomp, script sao chép
`libomp.dylib` (arm64) đi kèm wheel scikit-learn vào thư mục `lightgbm/lib`, thêm rpath `@loader_path` và ký lại
ad-hoc. Đây chính là thao tác thủ công trước đây, nay được script hóa.

### Bước 2: Chạy Pipeline Tiền xử lý tạo `sales_clean.parquet` và Kiểm thử
```bash
# Chạy tiền xử lý mặc định (mode=evaluation, cửa hàng CA_1 -> 4.788.267 dòng)
python -m src.data.prepare_data --mode evaluation --stores CA_1

# (Tùy chọn) Chạy cho toàn bộ 10 cửa hàng (46.881.677 dòng) hoặc tập validation (d_1..d_1913)
# python -m src.data.prepare_data --mode evaluation --stores ALL
# python -m src.data.prepare_data --mode validation --stores CA_1

# Kiểm thử riêng cho bước tiền xử lý
python -m unittest tests.test_prepare_data -v
```

> Dữ liệu gốc **không có trên Git**. Tải `calendar.csv`, `sell_prices.csv`, `sales_train_evaluation.csv`,
> `sales_train_validation.csv` từ cuộc thi Kaggle *M5 Forecasting – Accuracy* vào thư mục `data/`.

### Bước 3: Tạo đặc trưng và chia tập
```bash
python -m src.features.build_features          # ghi data/processed/{train,valid,test}.parquet
# (tùy chọn) --out-dir <thư mục khác>  |  --stores CA_1 để khóa phạm vi cửa hàng
```

### Bước 3b: Chạy các Notebook (trình bày)
Khởi chạy Jupyter hoặc mở trực tiếp trên VS Code / IDE (nếu mở từ thư mục ngoài dự án, đặt biến môi trường `export M5_PROJECT_ROOT=/duong/dan/ProductDemandForcasting`):
1. **`FeatureEngineering_pipeline.ipynb`**: trình bày từng bước tạo 48 đặc trưng bằng các hàm của module (kết quả ghi ra giống hệt lệnh ở Bước 3).
2. **`EDA_pipeline.ipynb`**: Phân tích khám phá trên `sales_clean.parquet` và đối chiếu phân phối `train/valid/test.parquet` ở Mục 9 (có guard kiểm tra split mới nhất).
3. **`Modeling_pipeline.ipynb`**: điều phối baseline, LightGBM (Validation), kết quả CP4 và phân tích lỗi. Test bị khóa.

### Bước 4: Modeling bằng CLI (tái lập được)
Cần chạy Bước 2 và Bước 3 trước (các kiểm thử dữ liệu đọc `data/processed/*.parquet`).
```bash
python -m unittest discover -s tests                       # 57 kiểm thử
python -m src.modeling.evaluation --origin 1885            # 5 baseline trên Validation
python -m src.modeling.train --config configs/lgbm_base.yaml
python -m src.modeling.experiments --study objectives      # hoặc ablation | windows
python -m src.modeling.final --readiness                   # kiểm tra trước khi mở khóa Test
# python -m src.modeling.final --final-test-eval           # CHỈ MỘT LẦN (đã chạy 2026-11-16, có file khóa)
```

### Bước 5: Dùng mô hình cuối (`models/final/`)
```python
import json
import lightgbm as lgb
import numpy as np
from src.features.build_features import extract_X_y

booster = lgb.Booster(model_file="models/final/model.txt")
features = json.load(open("models/final/metadata.json"))["features"]   # 41 đặc trưng
X, _ = extract_X_y(feature_rows, features)   # feature_rows: bảng cùng schema với train.parquet
pred = np.clip(booster.predict(X), 0, None)
```
Chi tiết: `models/final/README.md`.

---

## ⚠️ 7. Hạn chế hiện tại

1. **Dự báo thấp hơn thực tế −4,9% trên Test** ở cấp cửa hàng (thấp ở 6/7 nhóm hàng). Không được sửa dựa trên chính tập Test.
2. **Bằng chứng chọn mô hình còn mỏng:** chỉ 2 cửa sổ 28 ngày; các phương án top chênh < 1% (Poisson hơn Tweedie 1.1 ~0,5%).
3. **Chỉ một cửa hàng (CA_1):** `WRMSSE_CA1_hier` không so sánh được với leaderboard M5.

---

## 🔮 8. Các bước triển khai tiếp theo (Next MLOps Roadmap)
1. **Đóng gói dự báo:** lệnh `predict` nhận một ngày origin và trả về dự báo 28 ngày cho 3.049 sản phẩm từ `models/final/`, kèm kiểm thử khớp với dự báo đã lưu.
2. **Model Serving API:** ứng dụng **FastAPI** trả về dự báo 28 ngày theo mã sản phẩm; đóng gói Docker.
3. **Experiment Tracking:** tích hợp **MLflow** thay cho metadata JSON hiện tại.
4. **CI/CD & Pipeline Orchestration:** **GitHub Actions** chạy kiểm thử tự động; **DVC** quản lý phiên bản dữ liệu.
5. **Cải thiện mô hình:** rolling-origin backtest (4–6 origin) để chọn mô hình chắc chắn hơn; xử lý độ lệch −4,9%
   (mô hình riêng cho h = 1–7, đặc trưng bắt xu hướng); mở rộng ra 10 cửa hàng.
6. **Giám sát:** theo dõi sai số/độ lệch trên dữ liệu mới, cảnh báo data drift, lịch huấn luyện lại.
