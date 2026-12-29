# Báo cáo EDA & Kiểm toán Bộ dữ liệu BDLitchi (Giai đoạn 1)

> Script thực thi: `scripts/eda.py` (`seed = 42`). Thư mục đầu ra: `results/eda/`.
>
> Trạng thái tuân thủ: **CHỈ EDA & KIỂM TOÁN** — không xóa/di chuyển/đổi tên ảnh trong `data/raw/`, không sửa nhãn, không tạo augmentation, không chia tập Train/Val/Test, không huấn luyện mô hình, không tạo checkpoint và không commit/push GitHub. Đã bổ sung `data/raw/` vào `.gitignore`.

---

## 1. Phương pháp & Ngưỡng cảnh báo sử dụng

1. **Kiểm kê & tính toàn vẹn tệp**: Đọc trực tiếp từng tệp trong 6 thư mục lớp của `data/raw/`, kiểm tra định dạng thực tế (`Pillow`), kích thước (`W×H`), hệ màu, dung lượng (`KB`), quy luật tên tệp và metadata EXIF (`Make`, `Model`, `DateTime`).
2. **Chất lượng ảnh (chỉ gắn cờ cảnh báo, không tự động loại ảnh)**:
   - **Độ mờ (`Variance of Laplacian`)**: Tính đồng thời trên toàn ảnh (`blur_laplacian_full`) và riêng trên vùng không phải nền trắng (`blur_laplacian_non_bg`, loại sơ bộ pixel `S <= 38` và `V >= 175` để tránh nền trắng kéo tụt phương sai). Ngưỡng cảnh báo mờ: **`< 45.0`**.
   - **Độ sáng (`brightness_mean`)**: Ngưỡng quá tối `< 50.0`, quá sáng `> 220.0` (trên thang `0–255`).
   - **Độ phân giải thấp (`LOW_RES`)**: Cảnh báo nếu cạnh ngắn nhất `< 224 px`.
   - **Tỷ lệ nền sáng trung tính (`bg_bright_neutral_ratio`)**: Ước lượng sơ bộ tỷ lệ pixel `S <= 38 & V >= 175` (không phải segmentation).
3. **Kiểm tra trùng lặp**:
   - **SHA-256**: Phát hiện ảnh trùng byte tuyệt đối.
   - **pHash 64-bit (`hash_size=8`)**: Kiểm tra cả ảnh gốc và ảnh lật ngang với khoảng cách Hamming **`<= 6`** để tìm ứng viên gần trùng cùng lớp và khác lớp. *Không tự động gộp mẫu lá chỉ dựa vào pHash.*

---

## 2. Kết quả Kiểm kê & Phân bố Lớp (`inventory.csv`, `class_distribution.csv`)

- **Tổng số tệp**: **`6.311` ảnh** (`100%` `.jpg` / `JPEG` / `RGB`), **`0` ảnh lỗi/corrupt**, **`0` phần mở rộng bất thường**.
- **Kích thước ảnh**: Chỉ có 2 kích thước đồng nhất: `638×480` (`4.412` ảnh, `69.9%`) và `480×638` (`1.899` ảnh, `30.1%`).
- **Dung lượng tệp**: `318.65 KB` (nhỏ nhất) – `335.26 KB` (trung vị) – `335.90 KB` (trung bình) – `354.41 KB` (lớn nhất).

| ID | Nhãn gốc | Nhãn tiếng Việt | Số ảnh | SHA-256 duy nhất | Cảnh báo mờ (`<45`) | Tối / Sáng / Low-res | Tỷ lệ nền sáng TB | Độ nét non-bg TB | Độ sáng TB |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `Black Spot` | Đốm đen | **1.045** | 1.045 | 1 | 0 / 0 / 0 | `83.28%` | `765.39` | `194.36` |
| 1 | `Healthy Leaf` | Lá khỏe | **988** | 988 | 0 | 0 / 0 / 0 | `79.67%` | `706.18` | `189.62` |
| 2 | `Insect Chewing Damage` | Lá bị côn trùng cắn | **1.160** | 1.160 | 0 | 0 / 0 / 0 | `81.04%` | `616.95` | `189.93` |
| 3 | `Leaf Blight Disease` | Bệnh cháy lá | **965** | 965 | 1 | 0 / 0 / 0 | `80.44%` | `433.79` | `186.92` |
| 4 | `Red Rust Disease` | Bệnh rỉ sắt đỏ | **1.079** | 1.079 | 0 | 0 / 0 / 0 | `78.85%` | `724.93` | `185.18` |
| 5 | `Yellow Mosaic Virus` | Bệnh khảm vàng | **1.074** | 1.074 | 0 | 0 / 0 / 0 | **`86.82%`** | `585.07` | `196.74` |
| — | **Tổng cộng** | | **6.311** | **6.311** | **2** | **0 / 0 / 0** | **`~81.7%`** | — | — |

---

## 3. Phân tích Nguồn Ảnh, EXIF & Quy luật Tên tệp

- **Metadata EXIF hiện diện trên `6.311 / 6.311` (`100%`) ảnh**:
  - Thiết bị chụp: **`100%` chụp bằng `OPPO A17`**.
  - Khoảng thời gian chụp: từ **`2025:04:28 12:16:32`** đến **`2025:07:12 14:27:39`**.
- **Quy luật tên tệp** (toàn bộ `6.311` tên tệp đều chứa chuỗi ngày `YYYYMMDD`):
  - `IMG<N>`: **`6.144`** tệp (ảnh chụp thông thường).
  - `IMG<N>_<N>`: **`155`** tệp (ảnh có hậu tố số thứ tự/biến thể).
  - `.trashed-<N>-IMG<N>`: **`8`** tệp rác từ thùng rác Android *(tên tệp bất thường cần rà soát)*.
  - `IMG<N>_BURST<N>_COVER`: **`3`** tệp ảnh chụp liên tiếp (*burst*).
  - `IMG<N> - Copy`: **`1`** tệp bản sao *(tên tệp bất thường cần rà soát)*.

---

## 4. Kiểm tra Trùng lặp & Xung đột Nhãn

- **Trùng lặp tuyệt đối (SHA-256)**: **`0` nhóm** (`6.311 / 6.311` tệp có mã băm duy nhất — *khác hẳn bộ 9.000 ảnh offline-augmented cũ*).
- **Ứng viên gần trùng (pHash `<= 6`, cả ảnh gốc và lật ngang)**:
  - Tổng cộng **`31.686`** cặp (`near_duplicates.csv`), gồm **`21.408`** cặp cùng lớp và **`10.278`** cặp khác lớp (`cross_class_conflicts.csv`).
- **Phân tích hạn chế của pHash trên BDLitchi**:
  - Do **`78.85% – 86.82%`** diện tích mỗi ảnh là nền trắng phẳng đồng nhất (chụp cùng máy `OPPO A17` trong môi trường lab), phép biến đổi DCT 8×8 của `pHash` bị chi phối rất mạnh bởi nền trắng. Vì vậy con số `31.686` cặp **chứa lượng lớn dương tính giả (false positives)** — **tuyệt đối không được dùng pHash đơn lẻ để tự động gộp mẫu lá hoặc đổi nhãn**.

---

## 5. Các Phát hiện Quan trọng & Hạn chế

1. **Chất lượng kỹ thuật tốt hơn hẳn bộ 9.000 ảnh cũ**: Không có ảnh hỏng, không có ảnh quá tối/quá sáng/low-res, chỉ `2` ảnh cảnh báo mờ (`blur_laplacian_non_bg < 45`).
2. **Domain Shift nền trắng rất mạnh vẫn tồn tại**: Trung bình **`78.9% – 86.8%`** ảnh là nền sáng trung tính (`Yellow Mosaic Virus` cao nhất ở `86.82%`).
3. **12 tên tệp bất thường cần kiểm tra ở giai đoạn làm sạch**: `8` tệp `.trashed-*`, `3` tệp `*_BURST*_COVER`, `1` tệp `* - Copy`.
4. **Hạn chế của `100%` cùng một thiết bị (`OPPO A17`)**: Dữ liệu đồng nhất về camera, ánh sáng và nền phòng lab, nên độ chính xác cao trên tập nội bộ sẽ không tự động đảm bảo khả năng tổng quát hóa trên ảnh thực địa chụp ngoài vườn.

---

## 6. Đề xuất cho Giai đoạn Làm sạch & Xây dựng `specimen_id`

1. **Xây dựng `specimen_id` dựa trên chuỗi thời gian EXIF (`DateTime`)**:
   - Toàn bộ `6.311` ảnh có EXIF `DateTime` từ cùng một máy `OPPO A17`. Có thể gom các ảnh chụp **liên tiếp trong cửa sổ thời gian ngắn** (ví dụ $\Delta t \le 10$–$30$ giây) trong cùng một lớp làm **ứng viên cùng mẫu lá/cùng phiên chụp** (`session_id` / `candidate_specimen_id`), sau đó kết hợp **SSIM/pHash trên vùng lá đã cắt sơ bộ** và **duyệt trực quan** để xác nhận.
   - Tuyệt đối không mặc định 6.311 ảnh là 6.311 chiếc lá độc lập khi chưa kiểm tra cửa sổ thời gian EXIF.
2. **Rà soát 12 tên tệp bất thường** (`.trashed-*`, `*_BURST*_COVER`, `* - Copy`) và 2 ảnh cảnh báo mờ.
3. **Kiểm tra trực quan contact sheet**: Các biểu đồ và contact sheet đã được xuất tại `results/eda/figures/`:
   - `class_distribution.png`, `dimensions_and_aspect.png`, `file_size_distribution.png`, `blur_by_class.png`, `brightness_by_class.png`
   - `contact_sheet_<class>.png` (12 ảnh ngẫu nhiên/lớp, `seed=42`)
   - `contact_sheet_low_quality.png`
   - `contact_sheet_duplicates_and_conflicts.png`
