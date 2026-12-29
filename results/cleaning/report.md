# Báo cáo Giai đoạn 2 — Làm sạch & Phân nhóm Ứng viên Mẫu lá BDLitchi

> Script thực thi: `scripts/clean_data.py` (chạy bằng `.venv\Scripts\python.exe`).
>
> Trạng thái tuân thủ: **KHÔNG** xóa/sửa/đổi tên/di chuyển ảnh trong `data/raw/`, **KHÔNG** tự ý đổi nhãn bệnh, **KHÔNG** tạo augmentation, **KHÔNG** chia Train/Val/Test, **KHÔNG** huấn luyện mô hình, **KHÔNG** tạo checkpoint, **KHÔNG** tạo app gán nhãn mới và **KHÔNG** commit/push GitHub.

---

## 1. Kiểm tra kết quả EDA & Trùng lặp pixel

- Đã đối chiếu `results/eda/inventory.csv` với đĩa thực tế: **`6.311 / 6.311` ảnh tồn tại**, `0` ảnh thiếu/hỏng.
- **Trùng lặp pixel sau giải mã (SHA-256 trên mảng RGB thô)**: **`0` nhóm (`0` ảnh)** — mọi ảnh trong BDLitchi đều có nội dung pixel khác nhau. *(Không suy luận là 6.311 mẫu lá độc lập vì cùng một lá có thể chụp nhiều góc/nhiều khung hình).*
- **Nguồn timestamp**: **`6.311 / 6.311` (`100%`)** ảnh đọc được trực tiếp từ **`EXIF_DateTimeOriginal`** (ưu tiên cao nhất).

---

## 2. Kiểm duyệt chất lượng & Tên tệp bất thường (`quality_review.csv`)

- Tổng cộng **`14` ảnh** được đưa vào danh sách kiểm duyệt chất lượng (chưa loại vật lý, tất cả đề xuất `REVIEW`):
  - **`2`** ảnh cảnh báo mờ (`blur_laplacian_non_bg < 45`).
  - **`12`** tệp tên bất thường (`8` tệp `.trashed-*`, `3` tệp `*_BURST*_COVER`, `1` tệp `* - Copy`).
- Contact sheet trực quan: `results/cleaning/figures/quality_review_contact_sheet.png`.

---

## 3. Phân tích chuỗi thời gian chụp (EXIF `DateTimeOriginal`)

Toàn bộ `6.311` ảnh chỉ được chụp trong **`6` ngày** và **`59` phiên chụp (`session_id`, ngưỡng nghỉ `60s`)**:

| Cửa sổ thời gian | Số nhóm | Trung vị kích thước | Trung bình kích thước | Lớn nhất | Nhóm đơn lẻ | Nhóm trộn nhiều lớp |
| :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5s`** | 1.284 | 3 | 4.92 | 74 | 416 | **0** |
| **`10s`** | 521 | 6 | 12.11 | 179 | 72 | **0** |
| **`15s`** | 318 | 9 | 19.85 | 179 | 23 | **0** |
| **`30s`** | 148 | 25 | 42.64 | 188 | 3 | **0** |
| **`60s`** | 59 | 73 | 106.97 | 393 | 0 | **0** |

- **Phát hiện quan trọng**: Ngay cả ở cửa sổ `60s`, **`mixed_class_groups = 0`** — tức mỗi lớp bệnh được chụp thành từng đợt riêng biệt. Vì vậy, `session_id` (ngưỡng `60s`) **không được** đánh đồng với `specimen_id`.
- Biểu đồ phân bố khoảng cách thời gian: `results/cleaning/figures/time_gap_distribution.png`.

---

## 4. Tách sơ bộ vùng lá & Kiểm tra tương đồng ứng viên

- **Phương pháp**: Border-connected flood-fill trong không gian HSV (`S <= 42 & V >= 158`) kết hợp mở/đóng hình thái `(3,3)` và giữ thành phần liên thông lớn nhất. Cách này chỉ loại nền trắng nối với biên ảnh nên **bảo toàn vùng bệnh vàng/nâu/đỏ/hoại tử bên trong phiến lá**.
- **Kết quả**: **`6.311 / 6.311` mask đạt ngưỡng tin cậy (`unreliable_leaf_masks = 0`)**. Ảnh crop chỉ dùng để phân tích tương đồng, **không** thay thế ảnh gốc. Contact sheet kiểm tra: `results/cleaning/figures/leaf_crop_review_sheet.png`.
- **So sánh cặp ứng viên trong cửa sổ `dt <= 30s`** (pHash 64-bit trên vùng lá + SSIM ảnh xám `128×128` căn chỉnh cả bản lật ngang):
  - **`HIGH_CONFIDENCE_CANDIDATE`**: `exact_pixel_dup` hoặc `(crop_phash <= 8 & SSIM >= 0.72 & dt <= 15s)` hoặc `(SSIM >= 0.85 & crop_phash <= 6)` $\rightarrow$ **`16.106` cặp**.
  - **`NEEDS_REVIEW`**: `(crop_phash <= 10 & SSIM >= 0.55)` hoặc `(dt <= 10s & crop_phash <= 12)` $\rightarrow$ **`2.988` cặp**.
  - **`LOW_CONFIDENCE`** (đã lọc bỏ khỏi danh sách ưu tiên): **`38.045` cặp**.
  - **Xung đột chéo lớp (`cross_class_review.csv`)**: **`0` cặp** có bằng chứng mạnh trong cửa sổ `dt <= 30s` (củng cố nhận định `10.278` cặp khác lớp ở EDA là dương tính giả do nền trắng).
- **Chống gộp dây chuyền (non-transitive star-anchor)**: Chỉ gắn ảnh con vào một ảnh neo thuộc `HIGH_CONFIDENCE_CANDIDATE` cùng lớp, **không** dùng Union-Find bắc cầu `A→B→C`. Kết quả thu được **`4.385` `candidate_specimen_id`** từ `6.311` ảnh; cột `specimen_id` được để trống chờ người dùng xác nhận.

---

## 5. Manifest `data/annotations/manifest.csv`

- Đủ **16 cột bắt buộc**, `6.311` dòng (mỗi ảnh 1 dòng), giữ nguyên nhãn gốc BDLitchi.
- Phân bổ `review_status`: **`PENDING = 4.645`**, **`NEEDS_REVIEW = 1.666`**, **`VERIFIED = 0`**.
- `training_eligible`: tất cả **`PENDING`** (chưa tự động phê duyệt trước khi kiểm duyệt).

---

## 6. Hạn chế & Đề xuất bước tiếp theo

1. Số cặp `HIGH_CONFIDENCE_CANDIDATE` (`16.106`) còn lớn vì nhiều ảnh được chụp liên tiếp cùng chiếc lá trong `15s`. Ở bước tiếp theo, khi chia Train/Val/Test hoặc kiểm duyệt, nên **ưu tiên xem và gom ở cấp `session_id` (`59` phiên) / `time-block`** kết hợp `candidate_specimen_id` để loại bỏ triệt để nguy cơ rò rỉ dữ liệu giữa các tập.
2. Toàn bộ ảnh đều từ một thiết bị (`OPPO A17`) trên nền trắng phòng lab — đây vẫn là hạn chế Domain Shift lớn cần lưu ý khi đánh giá trên ảnh thực địa.
