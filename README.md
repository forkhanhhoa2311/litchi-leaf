# Phát hiện và phân loại bệnh trên lá cây vải (BDLitchi — Stage 3.1)

## 1. Giới thiệu đề tài

Đề tài nghiên cứu ứng dụng Deep Learning trong phát hiện và phân loại bệnh trên lá cây vải thông qua hình ảnh, tập trung so sánh hai mô hình:
- **CNN Baseline** (huấn luyện từ đầu).
- **ConvNeXt V2 Tiny + Transfer Learning**.

Ưu tiên hàng đầu hiện tại là làm sạch, kiểm duyệt nhãn, kiểm soát Data Leakage và chuẩn bị dữ liệu chất lượng trước khi chia tập và huấn luyện.

## 2. Phạm vi dữ liệu hiện tại (5 lớp `IN_SCOPE`)

Từ bộ dữ liệu gốc **BDLitchi** (`6.311` ảnh), nhóm đã thu hẹp phạm vi huấn luyện xuống **5 lớp (`5.237` ảnh, `50` phiên chụp)**. Toàn bộ `6.311` bản ghi vẫn được giữ nguyên trong `data/annotations/manifest.csv`.

| Label ID (5 lớp) | Nhãn gốc | Tên tiếng Việt | Số ảnh | Phạm vi |
|---|---|---|---:|---|
| 0 | Black Spot | Đốm đen | 1.045 | `IN_SCOPE` |
| 1 | Healthy Leaf | Lá khỏe | 988 | `IN_SCOPE` |
| 2 | Insect Chewing Damage | Lá bị côn trùng cắn | 1.160 | `IN_SCOPE` |
| 3 | Leaf Blight Disease | Bệnh cháy lá | 965 | `IN_SCOPE` |
| 4 | Red Rust Disease | Bệnh rỉ sắt đỏ | 1.079 | `IN_SCOPE` |
| OUT | Yellow Mosaic Virus | Bệnh khảm vàng | 1.074 | `OUT_OF_SCOPE` |

## 3. Cài đặt nhanh cho thành viên kiểm duyệt (không cần PyTorch / GPU)

Yêu cầu: Python `>= 3.10`. Xem hướng dẫn chi tiết tại **[docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md)**.

```powershell
git clone <URL_REPOSITORY>
cd litchi-leaf
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-annotation.txt
```

> **Lưu ý dữ liệu ảnh**: Thư mục `data/raw/` không được đẩy lên GitHub (bị chặn bởi `.gitignore`). Hãy tải bộ ảnh gốc BDLitchi được chia sẻ riêng và đặt vào `data/raw/`.

## 4. Chạy công cụ kiểm duyệt theo nhóm

Mỗi thành viên sử dụng một `reviewer_id` riêng. Kết quả được lưu độc lập tại `data/reviews/<reviewer_id>/` và **không ghi đè** `manifest.csv` gốc hoặc kết quả của thành viên khác.

```powershell
# Thay member_1 bằng ID của bạn (member_1, member_2, member_3)
python annotation_app.py --reviewer member_1
```

Truy cập: **http://127.0.0.1:7861**

Phân công mẫu nằm tại `data/reviews/assignments.example.csv` (hỗ trợ theo `disease_label`, `session_id`, hoặc `image_id`).

### Tổng hợp kết quả & phát hiện xung đột

```powershell
python scripts/merge_reviews.py
```

Báo cáo tổng hợp và danh sách xung đột được xuất tại `results/annotation/merged/` (`merge_summary.md`, `conflicts_report.csv`). Các trường xung đột **không bị tự động ghi đè**.

## 5. Kiểm thử

```powershell
python -m unittest discover -s tests -v
```

## 6. Môi trường huấn luyện (dành cho giai đoạn sau)

Nếu thực hiện huấn luyện GPU, cài đặt bộ thư viện đầy đủ từ `requirements-lock.txt` (môi trường tham chiếu: Windows, Python `3.13`, PyTorch CUDA, GPU NVIDIA Quadro RTX 3000 6GB VRAM).

## 7. Tiến độ hiện tại

- [x] Thu thập dữ liệu BDLitchi (`6.311` ảnh).
- [x] EDA, làm sạch sơ bộ và phân nhóm ứng viên mẫu lá.
- [x] Kiểm toán tương đồng liên phiên (`499` cặp ưu tiên `IN_SCOPE`).
- [x] Thu hẹp phạm vi nghiên cứu từ 6 lớp xuống 5 lớp (`5.237` ảnh `IN_SCOPE`).
- [x] Hoàn thiện công cụ kiểm duyệt 5 tab (`annotation_app.py`) hỗ trợ đa thành viên (`data/reviews/`).
- [x] Script tổng hợp và phát hiện xung đột (`scripts/merge_reviews.py`).
- [ ] Kiểm duyệt dữ liệu bởi 3 thành viên.
- [ ] Chia tập Train/Validation/Test theo nhóm và kiểm tra Data Leakage.
- [ ] Huấn luyện và so sánh CNN Baseline vs ConvNeXt V2 + Transfer Learning.
- [ ] Kiểm thử trên ảnh thực tế (`external_test`) và triển khai ứng dụng Web.

## 8. Bảo mật & `.gitignore`

Repository không lưu trữ `data/raw/`, `data/source/`, `data/processed/`, `data/external_test/`, `checkpoints/`, `.venv/`, `.env`, API key, `results/annotation/backups/` và `results/annotation/annotation_history.jsonl`.
