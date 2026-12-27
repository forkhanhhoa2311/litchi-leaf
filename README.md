# Nhận diện và Phân loại Bệnh trên Lá Cây Vải (Litchi Leaf Disease)

Đề tài nghiên cứu và xây dựng hệ thống nhận diện, phân loại 6 trạng thái bệnh trên lá cây vải sử dụng **ConvNeXt V2 kết hợp Transfer Learning** và đối chiếu thực nghiệm với **CNN Baseline** huấn luyện từ đầu trên PyTorch.

---

## 1. Mục tiêu đề tài

1. Xây dựng quy trình kiểm toán dữ liệu và loại bỏ **Data Leakage** (trùng lặp tuyệt đối SHA-256 và tương đồng gần pHash/dHash theo nhóm ảnh nguồn).
2. Thực nghiệm so sánh công bằng giữa hai hướng tiếp cận:
   - **Mô hình 1 — CNN Baseline**: Mạng CNN 4 blocks huấn luyện từ đầu (`from scratch`) để làm điểm chuẩn đối chiếu.
   - **Mô hình 2 — ConvNeXt V2 + Transfer Learning**: Mô hình `convnextv2_tiny.fcmae_ft_in1k` huấn luyện 2 giai đoạn (*Feature Extraction* $\rightarrow$ *Fine-tuning*).
3. Đánh giá định lượng đa chỉ số (Accuracy, Precision, Recall, Macro/Weighted F1-score, Confusion Matrix, thời gian huấn luyện, độ trễ suy luận, VRAM và kích thước mô hình).
4. Xây dựng giao diện web **Gradio** (`app.py`) cho phép người dùng tải ảnh lá vải lên để dự đoán bệnh, đối chiếu hai mô hình, hỗ trợ Test-Time Augmentation (TTA), thu hẹp vùng trung tâm và cảnh báo độ tin cậy thấp.

---

## 2. Bộ dữ liệu & Kiểm toán Data Leakage

### 2.1. Thông tin bộ dữ liệu gốc (`data/source/`)
Tổng cộng **9.000 ảnh** `.jpg` (hệ màu `RGB`, kích thước `480×638` và `638×480`, 0 ảnh lỗi) thuộc **6 lớp** (mỗi lớp **1.500 ảnh**):

| ID | Nhãn tiếng Anh | Nhãn tiếng Việt | Số ảnh gốc |
| :-: | :--- | :--- | :---: |
| 0 | `Black Spot` | Đốm đen | 1.500 |
| 1 | `Healthy Leaf` | Lá khỏe | 1.500 |
| 2 | `Insect Chewing Damage` | Lá bị côn trùng cắn | 1.500 |
| 3 | `Leaf Blight Disease` | Bệnh cháy lá | 1.500 |
| 4 | `Red Rust Disease` | Bệnh rỉ sắt đỏ | 1.500 |
| 5 | `Yellow Mosaic Virus` | Bệnh khảm vàng | 1.500 |

### 2.2. Kết quả kiểm toán Data Leakage trên `split.csv` cũ
Qua kiểm tra bằng `scripts/analyze_data.py` và `scripts/check_leakage.py` (`results/data_audit/leakage_report.json`):
- **Trùng lặp tuyệt đối (SHA-256)**: Phát hiện **336 nhóm** (`672` tệp) trùng SHA-256 từng byte (cặp `flipped_horizontal_<id>.jpg` và `mirrored_<id>.jpg`).
- **Rò rỉ tương đồng giữa các tập (pHash/dHash)**: Trên `split.csv` cũ (`6.168 train / 1.248 val / 1.248 test`), tại ngưỡng `pHash <= 6`, có **113.330 cặp** nghi ngờ chéo tập (`973/1.248` ảnh validation — 77,96%, và `987/1.248` ảnh test — 79,09% có ảnh tương đồng cao trong `train`). Nhiều `group_id` khác nhau có `phash_dist = 0` và `dhash_dist = 0`.

### 2.3. Bộ chia sạch `data/splits/split_clean.csv`
Bằng `scripts/prepare_clean_split.py`, dữ liệu được loại bỏ 336 bản sao trùng SHA-256 (còn **8.664 ảnh duy nhất**) và gom nhóm theo thành phần liên thông (*Connected Components*) dựa trên đại diện `source_id` (`pHash <= 2` và `dHash <= 4`):

| Nhãn | Nhóm sạch | Train | Validation | Test | Tổng |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Black Spot` | 28 | 1.028 | 208 | 208 | 1.444 |
| `Healthy Leaf` | 18 | 1.106 | 234 | 104 | 1.444 |
| `Insect Chewing Damage` | 18 | 1.040 | 274 | 130 | 1.444 |
| `Leaf Blight Disease` | 31 | 1.066 | 156 | 222 | 1.444 |
| `Red Rust Disease` | 27 | 898 | 234 | 312 | 1.444 |
| `Yellow Mosaic Virus` | 56 | 1.040 | 208 | 196 | 1.444 |
| **Tổng cộng** | **178** | **6.178** | **1.314** | **1.172** | **8.664** |

---

## 3. Kiến trúc Hai Mô hình

- **Mô hình 1 — CNN Baseline (`src/cnn_baseline.py`)**:
  - Input RGB `224 × 224` $\rightarrow$ 4 Convolution Blocks (`32 → 64 → 128 → 256`, mỗi block gồm `Conv2d(3×3) → BatchNorm2d → ReLU → MaxPool2d(2×2)`) $\rightarrow$ `AdaptiveAvgPool2d(1×1)` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Linear(256, 6)`.
  - Tổng tham số: **390.438** (huấn luyện từ đầu, không dùng pretrained weights).
- **Mô hình 2 — ConvNeXt V2 Tiny + Transfer Learning (`src/model.py`)**:
  - Kiến trúc `convnextv2_tiny.fcmae_ft_in1k` từ thư viện `timm` (**27.871.110** tham số).
  - Huấn luyện 2 giai đoạn:
    1. **Feature Extraction**: Đóng băng backbone, chỉ huấn luyện classifier (`lr = 1e-3`).
    2. **Fine-tuning**: Mở khóa 1–2 stage cuối + classifier với differential learning rate (`backbone_lr = 1e-5` / `2e-5`, `head_lr = 1e-4`).

---

## 4. Cấu trúc Thư mục Dự án

```text
litchi-leaf/
├── app.py                        # Giao diện web Gradio (upload ảnh, TTA, crop trung tâm, cảnh báo)
├── check_model.py                # Script kiểm tra nhanh checkpoint V1 trên GPU
├── requirements-lock.txt         # Danh sách phiên bản thư viện đã khóa
├── .env.example                  # Mẫu biến môi trường (PLANTNET_API_KEY)
├── data/
│   ├── annotations.csv           # Metadata 9.000 ảnh gốc
│   └── splits/
│       ├── split.csv             # Split gốc (giữ nguyên tham chiếu)
│       └── split_clean.csv       # Split sạch chống Data Leakage
├── notebooks/
│   └── project.py                # Mã nguồn Colab gốc (tham khảo)
├── results/                      # Báo cáo JSON/CSV và biểu đồ PNG (confusion matrix, curves)
├── scripts/
│   ├── analyze_data.py           # Thống kê ảnh, kích thước, phân bố lớp
│   ├── check_leakage.py          # Kiểm toán SHA-256 và pHash/dHash
│   ├── prepare_clean_split.py    # Sinh split_clean.csv theo nhóm nguồn sạch
│   ├── run_cnn_baseline.py       # Huấn luyện & đánh giá CNN Baseline
│   ├── run_convnextv2_tl.py      # Huấn luyện & đánh giá ConvNeXt V2 TL (2 giai đoạn)
│   └── compare_models.py         # Tổng hợp bảng so sánh & vẽ biểu đồ
├── src/
│   ├── config.py                 # Đường dẫn tương đối, hằng số nhãn bắt buộc (0..5)
│   ├── dataset.py                # LitchiDataset, preprocessing V1 & augmentation tập train
│   ├── model.py                  # Khởi tạo, nạp checkpoint, đóng băng/mở khóa stage
│   ├── cnn_baseline.py           # Kiến trúc BaselineCNN
│   ├── trainer.py                # Engine train/val (AMP FP16, seed, early stopping, CSV log)
│   └── evaluator.py              # Đánh giá test set, đo latency/VRAM/size, vẽ Confusion Matrix
└── tests/                        # Unit tests kiểm tra config, transform, model và AMP
```

*(Lưu ý: `data/source/`, `checkpoints/`, `.venv/`, `.env` và tệp `*.pth` được loại trừ khỏi Git qua `.gitignore`.)*

---

## 5. Hướng dẫn Cài đặt & Khởi chạy

### 5.1. Yêu cầu môi trường
- Python `3.13+`, CUDA `12.6` (đã kiểm thử trên Windows, GPU `NVIDIA Quadro RTX 3000 6 GB`).

### 5.2. Cài đặt thư viện
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-lock.txt
```
*(Nếu cần biến môi trường API sau này, sao chép `.env.example` thành `.env` và điền key tương ứng.)*

### 5.3. Chuẩn bị dữ liệu & trọng số
- Đặt 6 thư mục ảnh gốc vào `data/source/<Ten_Lop>/`.
- Nếu chưa có trọng số, chạy huấn luyện trên `split_clean.csv`:
```powershell
.\.venv\Scripts\python.exe scripts\run_cnn_baseline.py
.\.venv\Scripts\python.exe scripts\run_convnextv2_tl.py
.\.venv\Scripts\python.exe scripts\compare_models.py
```

### 5.4. Chạy kiểm thử đơn vị & Khởi chạy Web Demo
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe app.py
```
Truy cập địa chỉ local hiển thị trên terminal (mặc định `http://127.0.0.1:7860`).

---

## 6. Kết quả Thực nghiệm (Trên `split_clean.csv`, `1.172` ảnh test)

### 6.1. Đợt 1 — Baseline Augmentation (`results/comparison/model_comparison.csv`)

| Chỉ số | CNN Baseline | ConvNeXt V2 Tiny + TL |
| :--- | :---: | :---: |
| **Test Accuracy** | `99.83%` (`1.170/1.172`) | **`100.00%`** (`1.172/1.172`) |
| **Macro F1-score** | `0.9982` | **`1.0000`** |
| **Weighted F1-score** | `0.9983` | **`1.0000`** |
| **Tổng tham số** | **390.438** | 27.871.110 (S2 trainable: 15.491.334) |
| **Kích thước file (MB)** | **1.50 MB** | 106.38 MB |
| **Thời gian huấn luyện** | **1.478,07s** (17 epochs, best: 9) | 2.270,14s (10 + 15 epochs, best: S1:10, S2:14) |
| **Peak VRAM huấn luyện** | **661.99 MB** | 800.25 MB |
| **Inference (`bs=1` / `bs=32`)** | **1.05 ms** / **0.50 ms** | 11.42 ms / 4.58 ms |

### 6.2. Đợt 2 — Nâng cấp Augmentation (`_aug`: `RandomResizedCrop`, `ColorJitter(0.35)`, `RandomErasing`, `label_smoothing=0.1`)

| Chỉ số | CNN Baseline (`_aug`) | ConvNeXt V2 Tiny + TL (`_aug`) |
| :--- | :---: | :---: |
| **Test Accuracy** | **`100.00%`** (`1.172/1.172`) | **`100.00%`** (`1.172/1.172`) |
| **Macro / Weighted F1** | **`1.0000`** | **`1.0000`** |
| **Kích thước file (MB)** | **1.50 MB** | 106.38 MB |
| **Eval Peak VRAM** | **507.50 MB** | 1004.50 MB |
| **Inference (`bs=1` / `bs=32`)** | **2.87 ms** / **4.27 ms** | 12.15 ms / 4.58 ms |

- **Hiệu quả của `label_smoothing=0.1` + Augmentation mạnh**: Kiểm thử trên ảnh kết cấu mô phỏng lệch điều kiện ánh sáng cho thấy biên độ logits cực đoan của CNN Baseline giảm khoảng 10× (từ `[-83.23, +52.85]` / `100.00%` ảo xuống `[-9.45, +5.89]` / `67.85%`).

---

## 7. Trạng thái Hoàn thành, Hạn chế & Hướng Phát triển

### Đã hoàn thành
- Kiểm toán toàn bộ 9.000 ảnh, phát hiện và xử lý Data Leakage bằng `split_clean.csv`.
- Chuẩn hóa mã nguồn tách biệt (`src/`, `scripts/`, `tests/`), chạy ổn định với AMP FP16 trên GPU 6 GB.
- Huấn luyện, đánh giá và xuất biểu đồ so sánh đầy đủ cho cả CNN Baseline và ConvNeXt V2 Tiny + Transfer Learning.
- Xây dựng giao diện Gradio `app.py` tích hợp TTA, thu hẹp vùng trung tâm và cảnh báo độ tin cậy thấp (`< 65%`).

### Hạn chế hiện tại
- **Domain Shift (Nền phòng lab vs Thực địa)**: Tập dữ liệu gốc chỉ có `18–56` nhóm lá đơn/lớp đặt trên nền trắng sáng (`13,5%–39,1%` pixel trắng). Khi đưa ảnh chụp cả cành nhiều lá ngoài trời hoặc ánh sáng phức tạp, cả hai mô hình vẫn dễ bị nhiễu bởi nền và các lá chồng lấn.
- **Chưa có bộ lọc loài / OOD hoàn chỉnh trong `app.py`**: Ảnh ngoài loài vải (ví dụ lá hoa hồng) mới được cảnh báo dựa trên ngưỡng xác suất thấp, chưa tích hợp lại Pl@ntNet API hoặc bộ tách từng lá.

### Hướng phát triển tiếp theo
1. Thu thập **External Test Set** ảnh thực tế ngoài vườn và bổ sung ảnh thực địa (hoặc áp dụng *Background Replacement* tách nền trắng ghép lên nền tự nhiên) vào tập `train`.
2. Tích hợp bộ phát hiện lá đơn (Object Detection / Leaf Gate) trước bước phân loại để xử lý ảnh chụp cả cành cây ngoài trời.
3. Tích hợp lại `src/species.py` (Pl@ntNet API qua `.env`) và ngưỡng Energy/Entropy OOD vào `app.py`.
