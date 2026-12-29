# Báo cáo Kiểm toán Bổ sung — Giai đoạn 3 (BDLitchi)

- Tổng số ảnh trong `manifest.csv`: **6311** | Tổng số phiên (`session_id`): **59**
- Số cặp `HIGH_CONFIDENCE_CANDIDATE` bị tách khác `candidate_specimen_id` (do quy tắc chống gộp bắc cầu): **13126**
- Số cặp tương đồng mạnh giữa các phiên khác nhau (`crop_pHash <= 4 & SSIM >= 0.70`):
  - Khác lớp (`P1_CROSS_CLASS_CONFLICT`): **319** cặp
  - Cùng lớp (`P2_CROSS_SESSION_SAME_SPECIMEN`): **1714** cặp
- Tổng số mục trong `review_queue.csv`: **499**

## Thống kê `session_id` theo từng lớp

| Lớp bệnh | Số phiên (`session_id`) | Tổng ảnh | Ảnh/phiên (Min–Max) |
| :--- | :---: | :---: | :---: |
| Black Spot | 14 | 1045 | 4–190 |
| Healthy Leaf | 13 | 988 | 29–255 |
| Insect Chewing Damage | 10 | 1160 | 3–393 |
| Leaf Blight Disease | 6 | 965 | 9–389 |
| Red Rust Disease | 7 | 1079 | 4–368 |
| Yellow Mosaic Virus | 9 | 1074 | 44–261 |

## Đánh giá khả thi chia Train/Val/Test theo `session_id` (Chưa chia tập)

- Các lớp có **6–13 phiên** (`Black Spot`, `Healthy Leaf`, `Insect Chewing Damage`, `Leaf Blight Disease`, `Red Rust Disease`, `Yellow Mosaic Virus`). Nếu chia theo `session_id`, các lớp chỉ có **6–7 phiên** sẽ rất nhạy cảm với kích thước phiên (mỗi phiên 1–393 ảnh). Vì vậy, việc dùng `split_group_id` kết hợp kiểm duyệt các cặp tương đồng liên phiên (`P2_CROSS_SESSION_SAME_SPECIMEN`) giúp tránh cả rò rỉ lẫn mất cân bằng cực đoan.

## Giới hạn của các ngưỡng tự động

- `crop_pHash <= 4` + `SSIM >= 0.70` giúp lọc mạnh dương tính giả nền trắng từ EDA (`10.278` cặp), nhưng vẫn có thể bỏ sót cặp xoay góc lớn (`>30°`) hoặc gộp nhầm hai lá có dáng thuôn giống nhau. Quyết định cuối cùng vẫn cần người dùng duyệt trên Tab 3.