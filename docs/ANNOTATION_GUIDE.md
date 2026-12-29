# Hướng dẫn kiểm duyệt dữ liệu nhóm — BDLitchi Stage 3.1

Tài liệu này hướng dẫn 3 thành viên clone repository về máy cá nhân, cài môi trường nhẹ (không cần PyTorch/CUDA/GPU), đặt dữ liệu ảnh đúng thư mục, kiểm duyệt độc lập theo `reviewer_id` và gửi kết quả qua Pull Request.

---

## 1. Phạm vi dữ liệu hiện tại

- **Tổng bản ghi tham chiếu (`data/annotations/manifest.csv`)**: `6.311` ảnh.
- **Phạm vi kiểm duyệt & huấn luyện (`IN_SCOPE` — 5 lớp, `5.237` ảnh, `50` phiên chụp)**:
  - `Black Spot` (Đốm đen): `1.045` ảnh
  - `Healthy Leaf` (Lá khỏe): `988` ảnh
  - `Insect Chewing Damage` (Lá bị côn trùng cắn): `1.160` ảnh
  - `Leaf Blight Disease` (Bệnh cháy lá): `965` ảnh
  - `Red Rust Disease` (Bệnh rỉ sắt đỏ): `1.079` ảnh
- **Ngoài phạm vi (`OUT_OF_SCOPE`)**: `Yellow Mosaic Virus` (`1.074` ảnh) — gắn `training_eligible=NO`, `exclusion_reason=CLASS_OUT_OF_SCOPE`. **Không đưa trở lại phạm vi huấn luyện.**

---

## 2. Các tệp dữ liệu cần chia sẻ riêng (không nằm trên GitHub)

Do `.gitignore` chặn dữ liệu nặng, trưởng nhóm cần chia sẻ riêng qua Google Drive / OneDrive:
- **`data/raw/`** — Toàn bộ 6 thư mục lớp ảnh gốc BDLitchi (`6.311` ảnh).

Các tệp metadata tham chiếu đã có sẵn trong repository:
- `data/annotations/manifest.csv`
- `results/annotation/session_summary.csv`
- `results/annotation/review_queue.csv`
- `results/cleaning/quality_review.csv`

---

## 3. Cài đặt môi trường (không cần PyTorch / CUDA / GPU)

Yêu cầu: **Python `>= 3.10`** (đã kiểm thử trên Python `3.13.14`).

```powershell
# 1. Clone repository
git clone <URL_REPOSITORY>
cd litchi-leaf

# 2. Tạo nhánh riêng cho thành viên (ví dụ: member_1)
git checkout -b review/member_1

# 3. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 4. Cài thư viện nhẹ chỉ dành cho công cụ kiểm duyệt
pip install -r requirements-annotation.txt
```

Đặt dữ liệu ảnh gốc vào đúng cấu trúc:
```text
litchi-leaf/
└── data/
    └── raw/
        ├── Black Spot/
        ├── Healthy Leaf/
        ├── Insect Chewing Damage/
        ├── Leaf Blight Disease/
        ├── Red Rust Disease/
        └── Yellow Mosaic Virus/
```

---

## 4. Khởi chạy ứng dụng theo `reviewer_id`

Mỗi thành viên **bắt buộc dùng `reviewer_id` riêng** (chỉ gồm chữ cái, số, `_`, `-`):

```powershell
# Thành viên 1
python annotation_app.py --reviewer member_1

# Thành viên 2
python annotation_app.py --reviewer member_2

# Thành viên 3
python annotation_app.py --reviewer member_3
```

Truy cập trình duyệt tại: **http://127.0.0.1:7861**

- Nếu có phân công riêng, sao chép `data/reviews/assignments.example.csv` thành `data/reviews/assignments.csv` và chạy thêm cờ `--only-assigned` (hoặc tích chọn *Chỉ hiển thị mục được phân công* trên giao diện).
- Mọi quyết định của bạn được **lưu riêng** trong `data/reviews/<reviewer_id>/`:
  - `annotations.csv` (chất lượng, nhãn đề xuất, triệu chứng, mặt lá, `training_eligible`, `specimen_id`)
  - `session_reviews.csv` (trạng thái kiểm duyệt phiên chụp)
  - `similarity_reviews.csv` (quyết định cặp ảnh tương đồng)
  - `history.jsonl` (lịch sử thao tác)
- **File `data/annotations/manifest.csv` gốc được giữ nguyên làm dữ liệu tham chiếu, không bị ghi đè.**
- Khi tắt và mở lại ứng dụng với cùng `--reviewer`, toàn bộ kết quả đã lưu sẽ tự động được khôi phục.

---

## 5. Hướng dẫn sử dụng 5 Tab & tiêu chí chọn trạng thái

### Tab 1 — Kiểm duyệt chất lượng
- Mặc định lấy mẫu ngẫu nhiên **50 ảnh/lớp** (`seed=42`). Có thể lọc *Có cảnh báo*, *Chưa kiểm duyệt thủ công*, *Đã kiểm duyệt thủ công* hoặc tìm theo `image_id` / tên file.
- **Trạng thái**:
  - `AUTO_PASSED`: Đạt kiểm tra tự động (chưa có người xác nhận thủ công).
  - `MANUAL_KEEP`: Người kiểm duyệt đã xem trực tiếp và xác nhận ảnh rõ, đủ dùng.
  - `NEEDS_REVIEW`: Ảnh khó đánh giá, cần trao đổi thêm.
  - `EXCLUDE`: Loại khỏi huấn luyện (bắt buộc ghi lý do: `BLURRY`, `OCCLUDED`, `NON_LEAF`, `BAD_CROP`, ...).

### Tab 2 — Kiểm duyệt phiên chụp
- Hiển thị **50 phiên `IN_SCOPE`** (mỗi phiên lấy tối đa 12 ảnh đại diện trải đều theo thời gian; có tùy chọn mở rộng toàn phiên).
- Chọn từng `image_id` để so sánh *Ảnh gốc* và *Ảnh crop*.
- Nếu đủ bằng chứng nhiều ảnh là **cùng một chiếc lá vật lý**, chọn các ảnh đó và gán chung `specimen_id`.
- Đánh dấu `REPRESENTATIVE_CHECKED` khi đã xem ảnh đại diện (không mặc định `VERIFIED` cho toàn bộ phiên).

### Tab 3 — Kiểm duyệt ảnh tương đồng
- Hiển thị **499 cặp `IN_SCOPE`** ưu tiên `P1_CROSS_CLASS_CONFLICT` (`319`), `P2_CROSS_SESSION_SAME_SPECIMEN` (`100`), `P4_SYMPTOM_OR_PAIR_REVIEW` (`80`).
- **Quyết định**:
  - `SAME_SPECIMEN`: Hai ảnh chắc chắn chụp cùng một chiếc lá.
  - `DIFFERENT_SPECIMEN`: Hai chiếc lá khác nhau.
  - `UNCERTAIN`: Chưa đủ bằng chứng hình ảnh.
  - `LABEL_NEEDS_EXPERT_REVIEW`: Nghi ngờ sai nhãn nguồn, cần cả nhóm/chuyên gia đối chiếu.

### Tab 4 — Gán nhãn & Triệu chứng (5.237 ảnh `IN_SCOPE`)
- Chế độ mặc định **Ưu tiên `NEEDS_REVIEW` trước** sắp xếp `1.566` ảnh cần xem lại lên đầu nhưng vẫn giữ đủ `5.237` ảnh.
- Xem song song *Ảnh gốc* và *Ảnh crop vùng lá*; **`source_label` là bất biến**.
- Điền:
  - `proposed_label`: Nhãn đề xuất (hoặc `UNCERTAIN`, `OTHER_MIXED`).
  - `leaf_side`: `UPPER` (mặt trên), `LOWER` (mặt dưới), `UNKNOWN`.
  - `symptom_visibility`: `CLEAR`, `PARTIAL`, `NOT_VISIBLE`, `UNCERTAIN`.
  - `observed_symptoms`: Chọn nhiều triệu chứng thực tế nhìn thấy.
  - `label_review_status`: `SOURCE_ACCEPTED` (giữ nhãn nguồn), `VERIFIED` (chỉ chọn khi chắc chắn có căn cứ), `NEEDS_REVIEW`, `UNCERTAIN`, `EXCLUDED`.
  - `training_eligible`: `YES` / `NO` / `PENDING`.
- Hỗ trợ **Hoàn tác (Undo)** và **Áp dụng hàng loạt** theo `candidate_specimen_id` (yêu cầu tích xác nhận).

### Tab 5 — Tổng quan dữ liệu
- Nhấn **Làm mới thống kê** để xem tiến độ hiện tại của riêng bạn theo từng lớp.

---

## 6. Quy trình gửi kết quả qua Pull Request & tổng hợp xung đột

```powershell
# Kiểm tra chỉ commit thư mục của mình (TUYỆT ĐỐI KHÔNG add data/raw/)
git status
git add data/reviews/member_1/
git commit -m "review(member_1): cap nhat ket qua kiem duyet"
git push -u origin review/member_1
```

Mở **Pull Request** trên GitHub để gộp vào nhánh chính.

Sau khi đủ 3 thành viên gửi PR, trưởng nhóm chạy script tổng hợp:

```powershell
python scripts/merge_reviews.py
```

Kết quả được xuất tại `results/annotation/merged/`:
- `merge_summary.md`: Báo cáo tổng số bản ghi đã duyệt, đồng thuận và xung đột.
- `conflicts_report.csv`: Danh sách **tất cả các trường bị xung đột** giữa các thành viên (không tự động ghi đè).
- `merged_annotations.csv`, `merged_session_reviews.csv`, `merged_similarity_reviews.csv`.
