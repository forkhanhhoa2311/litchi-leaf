# Hướng dẫn triển khai kiểm duyệt nhóm 3 thành viên — BDLitchi (Giai đoạn 3.1)

Tài liệu này hướng dẫn chi tiết cách triển khai công cụ [annotation_app.py](../annotation_app.py) cho **3 thành viên** trên **3 máy tính riêng biệt**, bảo toàn toàn bộ kết quả đã kiểm duyệt trước đó của trưởng nhóm.

---

## 1. Phân công kiểm duyệt (`data/reviews/assignments.csv`)

Tổng phạm vi nghiên cứu: **5 lớp `IN_SCOPE` — 5.237 ảnh — 50 phiên chụp**. (`Yellow Mosaic Virus`: `1.074` ảnh nằm ngoài phạm vi `OUT_OF_SCOPE`, không đưa vào huấn luyện.)

| Reviewer ID | Lớp được phân công | Số ảnh | Thư mục lưu kết quả riêng |
|---|---|---:|---|
| `member_1` | `Black Spot` (1.045) + `Healthy Leaf` (988) | **2.033** | `data/reviews/member_1/` |
| `member_2` | `Insect Chewing Damage` (1.160) + `Leaf Blight Disease` (965) | **2.125** | `data/reviews/member_2/` |
| `member_3` | `Red Rust Disease` (1.079) | **1.079** | `data/reviews/member_3/` |
| **Tổng** | **5 lớp `IN_SCOPE`** | **5.237** | |

> **Lưu ý cho `member_1`**: Toàn bộ kết quả đã kiểm duyệt trước đó (gồm `256` ảnh `MANUAL_KEEP`, `2` ảnh `EXCLUDE`, `342` ảnh đã gán `specimen_id` và `169` ảnh thuộc phiên đã kiểm tra mẫu đại diện ở `Black Spot`) đã nằm sẵn trong `data/annotations/manifest.csv` và `results/annotation/session_summary.csv`. Khi `member_1` chạy `--reviewer member_1`, toàn bộ kết quả cũ được **nạp làm nền tham chiếu** và **mọi thao tác mới được lưu riêng tại `data/reviews/member_1/`**, không mất hay ghi đè dữ liệu cũ.

---

## 2. Danh sách tệp cần có / cần chia sẻ riêng

### Đã có trong GitHub (thành viên nhận tự động khi `git clone`)
- `annotation_app.py`, `src/scope_config.py`, `src/specimen_tools.py`
- `scripts/merge_reviews.py`
- `requirements-annotation.txt` (nhẹ, **không cần PyTorch, CUDA hoặc GPU**)
- `data/annotations/manifest.csv` (bản tham chiếu 6.311 dòng)
- `data/reviews/assignments.csv` (bảng phân công 3 thành viên)
- `results/annotation/session_summary.csv`
- `results/annotation/review_queue.csv`
- `results/cleaning/quality_review.csv`

### Bị `.gitignore` chặn — **cần trưởng nhóm chia sẻ riêng** (Google Drive / OneDrive)
- **`data/raw/`** — Toàn bộ 6 thư mục ảnh gốc BDLitchi (`6.311` ảnh).

### Không được gửi lên GitHub
- `data/raw/`, `data/source/`, `data/processed/`, `data/external_test/`
- `.venv/`, `.env`, API key, `checkpoints/`, `*.pth`, `*.pt`
- `results/annotation/backups/`, `results/annotation/annotation_history.jsonl`

---

## 3. Cài đặt trên máy từng thành viên (Windows / PowerShell)

Yêu cầu: **Python `>= 3.10`** (đã kiểm thử trên Python `3.13.14`), Git.

```powershell
# 1. Clone repository
git clone <URL_REPOSITORY_GITHUB>
cd litchi-leaf

# 2. Tạo nhánh làm việc riêng (thay member_X bằng member_1 / member_2 / member_3)
git checkout -b review/member_X

# 3. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 4. Cài thư viện nhẹ dành riêng cho công cụ kiểm duyệt
pip install -r requirements-annotation.txt
```

Giải nén bộ ảnh gốc được chia sẻ vào đúng đường dẫn:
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

## 4. Khởi chạy ứng dụng & chọn `Reviewer ID`

Chạy đúng lệnh của mình (cờ `--only-assigned` giúp tự lọc đúng các lớp được phân công):

```powershell
# Thành viên 1 (Black Spot, Healthy Leaf)
.\.venv\Scripts\python.exe annotation_app.py --reviewer member_1 --only-assigned

# Thành viên 2 (Insect Chewing Damage, Leaf Blight Disease)
.\.venv\Scripts\python.exe annotation_app.py --reviewer member_2 --only-assigned

# Thành viên 3 (Red Rust Disease)
.\.venv\Scripts\python.exe annotation_app.py --reviewer member_3 --only-assigned
```

Mở trình duyệt tại: **http://127.0.0.1:7861**

Kiểm tra thanh trên cùng phải hiển thị:
- `Reviewer ID`: đúng mã của bạn (`member_1` / `member_2` / `member_3`).
- `Đang lưu kết quả cho: member_X (data/reviews/member_X/)`.
- Nếu cổng `7861` đang bận, thêm `--port 7862`.

---

## 5. Hướng dẫn sử dụng Tab 1–5

### Tab 1 — Kiểm duyệt chất lượng
- Chọn bộ lọc (*Lấy mẫu ngẫu nhiên theo lớp `seed=42`*, *Có cảnh báo*, *Chưa/Đã kiểm duyệt thủ công*) hoặc tìm theo `image_id` / tên file.
- Đánh giá và chọn: `MANUAL_KEEP` (ảnh rõ, giữ dùng), `NEEDS_REVIEW` (cần trao đổi thêm), hoặc `EXCLUDE` (loại bỏ, ghi rõ lý do: `BLURRY`, `OCCLUDED`, `NON_LEAF`, ...).
- Bấm **Lưu & Ảnh tiếp theo**. *Hệ thống không tự mặc định `MANUAL_KEEP` cho ảnh chưa duyệt.*

### Tab 2 — Kiểm duyệt phiên chụp & quản lý `specimen_id`
- Theo dõi tiến độ kiểm duyệt phiên trên thanh đầu tab; dùng **⬅ Phiên trước** / **Phiên tiếp theo chưa kiểm duyệt ➡**.
- So sánh **Ảnh gốc** và **Ảnh crop vùng lá** của từng `image_id`.
- Gán `specimen_id` cho các ảnh chắc chắn cùng một chiếc lá vật lý:
  - Ô `specimen_id` tự động đề xuất mã mới tiếp theo theo lớp (`SPEC_BS_xxx`, `SPEC_HL_xxx`, `SPEC_ICD_xxx`, `SPEC_LBD_xxx`, `SPEC_RRD_xxx`).
  - Dùng dropdown **Chọn `specimen_id` đã xác nhận cùng lớp** để tái sử dụng mã cũ (khi chọn chỉ điền vào ô nhập, không tự lưu).
  - Nếu ảnh đã có `specimen_id` khác, hệ thống cảnh báo và yêu cầu tích **Xác nhận ghi đè**.
- **Thư viện mẫu lá đã xác nhận** tự động cập nhật bảng, dropdown và gallery ngay sau mỗi lần lưu.
- Bấm **Đánh dấu phiên đã kiểm tra mẫu đại diện** (`REPRESENTATIVE_CHECKED`) khi đã xem ảnh đại diện.

### Tab 3 — Kiểm duyệt ảnh tương đồng
- Xem song song cặp ảnh A/B cùng `queue_id`, lý do ưu tiên (`P1_CROSS_CLASS_CONFLICT`, `P2_CROSS_SESSION_SAME_SPECIMEN`, `P4_SYMPTOM_OR_PAIR_REVIEW`), `pHash`, `SSIM`, nhãn nguồn và thời gian chụp.
- Chọn quyết định: `SAME_SPECIMEN`, `DIFFERENT_SPECIMEN`, `UNCERTAIN`, hoặc `LABEL_NEEDS_EXPERT_REVIEW`, rồi bấm **Lưu & Cặp tiếp theo**.

### Tab 4 — Gán nhãn & Triệu chứng
- Mặc định sắp xếp **`NEEDS_REVIEW` lên đầu** nhưng vẫn giữ toàn bộ ảnh trong phạm vi phân công.
- Xem song song **Ảnh gốc** và **Ảnh crop vùng lá**; `source_label` là **bất biến**.
- Điền `proposed_label`, `leaf_side` (`UPPER` / `LOWER` / `UNKNOWN`), `symptom_visibility`, `observed_symptoms`, `quality_review_status`, `label_review_status`, `training_eligible`, `review_note`.
- Hỗ trợ **Hoàn tác (Undo)** và **Áp dụng hàng loạt** theo `candidate_specimen_id` (yêu cầu tích xác nhận).

### Tab 5 — Tổng quan dữ liệu
- Bấm **Làm mới thống kê** để xem tiến độ hiện tại trong workspace của bạn.

---

## 6. Lưu kết quả & tệp bàn giao bắt buộc

Mỗi khi nhấn **Lưu**, dữ liệu được ghi ngay vào **`data/reviews/<reviewer_id>/`**. Tắt và mở lại ứng dụng với cùng `--reviewer` sẽ khôi phục đầy đủ toàn bộ quyết định đã lưu.

**Các tệp mỗi thành viên phải bàn giao** (chỉ trong thư mục của riêng mình):
- `data/reviews/<reviewer_id>/annotations.csv` *(chất lượng, nhãn đề xuất, triệu chứng, mặt lá, `training_eligible`, `specimen_id`)*
- `data/reviews/<reviewer_id>/session_reviews.csv` *(trạng thái phiên chụp)*
- `data/reviews/<reviewer_id>/similarity_reviews.csv` *(quyết định cặp ảnh tương đồng)*
- `data/reviews/<reviewer_id>/history.jsonl` *(lịch sử thao tác)*

Gửi qua **Git Branch + Pull Request** (khuyến nghị):
```powershell
git status
# Kiểm tra chỉ có thay đổi trong data/reviews/member_X/
git add data/reviews/member_X/
git commit -m "review(member_X): cap nhat ket qua kiem duyet"
git push -u origin review/member_X
```
Sau đó mở **Pull Request** trên GitHub. *(TUYỆT ĐỐI KHÔNG `git add data/raw/` hay sửa `data/annotations/manifest.csv` gốc.)*

---

## 7. Hợp nhất kết quả & xem lại trên máy trưởng nhóm

Sau khi gộp đủ 3 thư mục `data/reviews/member_1/`, `member_2/`, `member_3/`, trưởng nhóm chạy:

```powershell
.\.venv\Scripts\python.exe scripts/merge_reviews.py
```

Các tệp xuất ra tại **`results/annotation/merged/`** (không sửa đổi `manifest.csv` gốc):
- `merge_summary.md` — báo cáo tổng số bản ghi đã duyệt, đồng thuận (`AGREED`) và xung đột (`CONFLICT`).
- `conflicts_report.csv` — liệt kê từng trường bị xung đột giữa các thành viên (kể cả xung đột `specimen_id`). **Không tự động ghi đè.**
- `merged_annotations.csv`, `merged_session_reviews.csv`, `merged_similarity_reviews.csv`.

> **Lưu ý hiện trạng hiển thị sau hợp nhất**: `annotation_app.py` hiện **chưa có tính năng tự nạp `results/annotation/merged/`** vào giao diện. Sau khi chốt hết các mục trong `conflicts_report.csv`, trưởng nhóm kiểm tra trực tiếp trên các tệp CSV trong `results/annotation/merged/` hoặc xây dựng thêm script import/apply riêng (được phê duyệt trước khi chạy) để cập nhật bản manifest tổng hợp mới.
