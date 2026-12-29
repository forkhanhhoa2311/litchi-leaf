# Báo cáo điều chỉnh phạm vi dữ liệu (Giai đoạn 3.1 — 6 lớp -> 5 lớp)

- Thời gian thực hiện: `2026-12-29 13:33:50`
- Bản sao lưu trước khi chuyển đổi: `results/annotation/backups/*_20261229_133348.csv`

## 1. Lý do thu hẹp phạm vi
- Lớp `Yellow Mosaic Virus` (Bệnh khảm vàng) có triệu chứng khó phân biệt qua ảnh đơn lẻ và biểu hiện không nhất quán giữa mặt trên và mặt dưới lá.
- Giữ lại 5 lớp có triệu chứng hình thái rõ ràng hơn để tập trung nâng cao chất lượng nhãn và khả năng tổng quát hóa cho CNN Baseline và ConvNeXt V2 + Transfer Learning.

## 2. So sánh trước và sau điều chỉnh
| Chỉ tiêu | Trước (6 lớp) | Sau (5 lớp IN_SCOPE) | Ngoài phạm vi (OUT_OF_SCOPE) |
|---|---:|---:|---:|
| Tổng số bản ghi trong manifest | 6311 | 5237 | 1074 |
| Số phiên chụp (session_id) | 59 | 50 | 9 |
| Số cặp trong hàng đợi tương đồng | 499 | 499 | 0 |

## 3. Phân bố theo lớp bệnh
| Label ID (5 lớp) | Nhãn gốc | Tiếng Việt | Số ảnh | Trạng thái phạm vi |
|---|---|---|---:|---|
| 0 | Black Spot | Đốm đen | 1045 | `IN_SCOPE` |
| 1 | Healthy Leaf | Lá khỏe | 988 | `IN_SCOPE` |
| 2 | Insect Chewing Damage | Lá bị côn trùng cắn | 1160 | `IN_SCOPE` |
| 3 | Leaf Blight Disease | Bệnh cháy lá | 965 | `IN_SCOPE` |
| 4 | Red Rust Disease | Bệnh rỉ sắt đỏ | 1079 | `IN_SCOPE` |
| OUT | Yellow Mosaic Virus | Bệnh khảm vàng | 1074 | `OUT_OF_SCOPE` |

## 4. Bảo toàn dữ liệu và quy tắc trạng thái
- Không xóa, di chuyển hay sửa đổi ảnh gốc trong `data/raw/`.
- Toàn bộ 6.311 bản ghi được giữ nguyên trong `data/annotations/manifest.csv`.
- Các ảnh `Yellow Mosaic Virus` (1074 ảnh) được gắn `scope_status=OUT_OF_SCOPE`, `training_eligible=NO`, `exclusion_reason=CLASS_OUT_OF_SCOPE`.
- Phân bố `quality_review_status` hiện tại: `{"AUTO_PASSED": 6297, "NEEDS_REVIEW": 13, "MANUAL_KEEP": 1}` (tách biệt `AUTO_PASSED` và `MANUAL_KEEP`).
- Không tự động gắn `VERIFIED` cho nhãn bệnh.