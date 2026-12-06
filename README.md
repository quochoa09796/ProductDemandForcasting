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
    C --> E["Bước 2: FeatureEngineering_pipeline.ipynb"]
    E --> F["Tập Train, Valid (CV), Test (parquet)"]
    C --> D["Bước 3: EDA_pipeline.ipynb"]
    F --> D
    F --> G["Bước 4: Modeling_pipeline.ipynb"]
    G --> H["MLOps Artifacts: models/runs/<run_id>/ (model.txt, metadata.json, metrics)"]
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

### ⚙️ 3.2. `FeatureEngineering_pipeline.ipynb` – Kỹ Thuật Tạo Đặc Trưng
Khắc phục hoàn toàn tình trạng chạy quá 45 phút và nghẽn RAM >12GB của file cũ bằng **Vectorization** và **Groupby trực tiếp**:
- **Nguyên tắc chống rò rỉ dữ liệu (Preventing Data Leakage):** Mọi đặc trưng chuỗi thời gian đều bắt buộc trễ ít nhất 28 ngày (`shift >= 28`) để đảm bảo mô hình không "nhìn thấy trước" doanh số của chu kỳ dự báo.
- **48 Đặc Trưng Đầu Vào (`FEATURE_COLS`, trong 55 cột của parquet):**
  1. **Nhóm Lịch & Thời gian (Calendar):** `week_number`, `day_of_month`, `day_of_week`, `is_weekend`, `season`, `month_start`, `month_end`, `quarter_start`, `quarter_end`, `year_start`, `year_end`, `has_event`.
  2. **Nhóm Giá bán (Price - Điểm mới bổ sung):** `sell_price`, `price_max`, `price_mean`, `price_norm` (giá hiện tại / giá max), `price_rel_mean` (giá hiện tại / giá TB), `price_change_w` (% đổi giá sau 7 ngày), `price_nunique`.
  3. **Nhóm Trễ Lịch Sử (Lags):** Các độ trễ bội số của 7: `lag_28`, `lag_35`, `lag_42`, `lag_49`, `lag_56`, `lag_63`, `lag_70`.
  4. **Nhóm Thống Kê Trượt (Rolling Statistics):** Trung bình và độ lệch chuẩn trượt trên chuỗi dịch 28 ngày: `roll_mean_7`, `roll_std_7`, `roll_mean_14`, `roll_std_14`, `roll_mean_28`, `roll_std_28`, `roll_mean_56`, `roll_std_56`.
  5. **Đặc trưng độ đều đặn & EWM:** `nonzero_ratio_28` (tỷ lệ ngày có bán trong tháng), `ewm_sales_28` (trung bình hàm mũ `alpha=0.10`).
- **Phân chia tập dữ liệu theo thời gian (Time-Based Splitting):**
  - **Train Set:** 4.404.119 dòng (từ `2011-04-09` đến `2016-03-27`).
  - **Validation Set (CV):** 85.346 dòng (28 ngày từ `2016-03-28` đến `2016-04-24`).
  - **Test Set:** 85.372 dòng (28 ngày cuối cùng từ `2016-04-25` đến `2016-05-22`).
- **Thời gian thực thi:** **~25 giây**, tiêu thụ RAM **~600 MB** (tiết kiệm 95% tài nguyên so với bản cũ).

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

Hạn chế đã ghi nhận trên Test: mô hình dự báo thấp hơn thực tế **−4.9%** ở cấp cửa hàng (nhu cầu kỳ Test cao hơn
Validation; đặc trưng trễ ≥ 28 ngày phản ứng chậm). Không chỉnh mô hình sau khi xem Test.

---

## 📁 5. Cấu trúc thư mục dự án

```text
ProductDemandForcasting/
├── data/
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
│   ├── features/build_features.py     # [Bước 2] 48 đặc trưng, chia tập, cấu hình ablation
│   └── modeling/                      # [Bước 4] metrics, baselines, protocol, train, experiments, final
├── tests/                             # 51 kiểm thử unittest
├── configs/                           # lgbm_base.yaml, lgbm_final.yaml (đã đóng băng)
├── scripts/setup_lightgbm_libomp_macos.sh
├── models/
│   ├── runs/<run_id>/                 # model.txt, metadata.json, config.yaml, predictions, metrics (git-ignored)
│   └── final/                         # Mô hình cuối dùng cho triển khai (model.txt, metadata.json, config.yaml)
├── reports/
│   └── modeling/                      # Tóm tắt nghiên cứu, lựa chọn, báo cáo Test cuối
├── EDA_pipeline.ipynb                 # Phân tích khám phá dữ liệu chuẩn hóa
├── FeatureEngineering_pipeline.ipynb  # Tạo 48 đặc trưng chuỗi thời gian & giá + chia Train/Valid/Test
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

# Chạy bộ kiểm thử tự động xác minh chất lượng dữ liệu
python -m unittest discover -s tests -v
```

### Bước 3: Chạy các Notebook theo thứ tự
Khởi chạy Jupyter hoặc mở trực tiếp trên VS Code / IDE (nếu mở từ thư mục ngoài dự án, đặt biến môi trường `export M5_PROJECT_ROOT=/duong/dan/ProductDemandForcasting`):
1. **`FeatureEngineering_pipeline.ipynb`**: Đọc `data/processed/sales_clean.parquet`, trích xuất 48 đặc trưng và xuất `train.parquet`, `valid.parquet`, `test.parquet`.
2. **`EDA_pipeline.ipynb`**: Phân tích khám phá trên `sales_clean.parquet` và đối chiếu phân phối `train/valid/test.parquet` ở Mục 9 (có guard kiểm tra split mới nhất).
3. **`Modeling_pipeline.ipynb`**: điều phối baseline, LightGBM (Validation), kết quả CP4 và phân tích lỗi. Test bị khóa.

### Bước 4: Modeling bằng CLI (tái lập được)
```bash
python -m unittest discover -s tests                       # 51 kiểm thử
python -m src.modeling.evaluation --origin 1885            # 5 baseline trên Validation
python -m src.modeling.train --config configs/lgbm_base.yaml
python -m src.modeling.experiments --study objectives      # hoặc ablation | windows
python -m src.modeling.final --readiness                   # kiểm tra trước khi mở khóa Test
# python -m src.modeling.final --final-test-eval           # CHỈ MỘT LẦN (đã chạy 2026-11-16, có file khóa)
```

---

## 🔮 7. Các bước triển khai tiếp theo (Next MLOps Roadmap)
1. **Model Serving API:** Xây dựng ứng dụng **FastAPI** cung cấp REST API nhận mã sản phẩm/cửa hàng và trả về dự báo nhu cầu 28 ngày.
2. **Experiment Tracking:** Tích hợp **MLflow** để tự động log siêu tham số (Hyperparameters), metrics và artifacts mỗi lần train lại.
3. **CI/CD & Pipeline Orchestration:** Thiết lập pipeline tự động hóa bằng **DVC** và **GitHub Actions** để tự động kiểm thử và huấn luyện lại mô hình khi có dữ liệu mới.
