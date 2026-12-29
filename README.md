# Phát hiện và phân loại bệnh trên lá cây vải

## 1. Giới thiệu đề tài

Đề tài nghiên cứu ứng dụng Deep Learning trong phát hiện và phân loại bệnh trên lá cây vải thông qua hình ảnh, hỗ trợ nhận biết tình trạng bệnh và phục vụ chăm sóc cây trồng.

Nghiên cứu tập trung xây dựng, đánh giá và so sánh hai mô hình CNN Baseline và ConvNeXt V2 kết hợp Transfer Learning.

## 2. Mục tiêu nghiên cứu

- Xây dựng bộ dữ liệu có chất lượng phục vụ huấn luyện.
- Kiểm soát hiện tượng rò rỉ dữ liệu (Data Leakage).
- Xây dựng mô hình CNN Baseline từ đầu.
- Áp dụng Transfer Learning với ConvNeXt V2.
- So sánh hiệu quả của hai mô hình.
- Đánh giá khả năng tổng quát hóa trên hình ảnh thực tế.
- Nghiên cứu khả năng nhận diện và từ chối ảnh không phải lá vải.
- Xây dựng ứng dụng Web hỗ trợ người dùng tải ảnh và dự đoán bệnh.

## 3. Bộ dữ liệu

Sử dụng dữ liệu ảnh gốc từ bộ dữ liệu BDLitchi, gồm 6.311 ảnh thuộc 6 lớp.

| ID | Lớp | Tên tiếng Việt | Số ảnh |
|---|---|---|---:|
| 0 | Black Spot | Đốm đen | 1045 |
| 1 | Healthy Leaf | Lá khỏe | 988 |
| 2 | Insect Chewing Damage | Lá bị côn trùng cắn | 1160 |
| 3 | Leaf Blight Disease | Bệnh cháy lá | 965 |
| 4 | Red Rust Disease | Bệnh rỉ sắt đỏ | 1079 |
| 5 | Yellow Mosaic Virus | Bệnh khảm vàng | 1074 |
| | **Tổng cộng** | | **6311** |

## 4. Mô hình nghiên cứu

### CNN Baseline

- Xây dựng mạng nơ-ron tích chập từ đầu.
- Trích xuất đặc trưng hình ảnh thông qua các lớp Convolution.
- Sử dụng làm mô hình cơ sở để so sánh.

### ConvNeXt V2 + Transfer Learning

- Sử dụng kiến trúc ConvNeXt V2 Tiny.
- Tận dụng trọng số đã được huấn luyện trước.
- Áp dụng Feature Extraction và Fine-tuning.
- Điều chỉnh lớp phân loại đầu ra phù hợp với 6 lớp dữ liệu.

## 5. Quy trình nghiên cứu

1. Thu thập dữ liệu.
2. Phân tích khám phá dữ liệu (EDA).
3. Kiểm tra và làm sạch dữ liệu.
4. Phân nhóm ứng viên mẫu lá.
5. Kiểm duyệt và gán nhãn bán tự động.
6. Kiểm soát Data Leakage.
7. Chia tập Train, Validation và Test.
8. Tiền xử lý và Data Augmentation.
9. Huấn luyện mô hình.
10. Đánh giá và so sánh kết quả.
11. Kiểm thử trên dữ liệu thực tế.
12. Triển khai ứng dụng Web.

## 6. Kết quả phân tích dữ liệu ban đầu

- Tổng số ảnh: 6.311.
- Số lớp: 6.
- Số ảnh lỗi hoặc không đọc được: 0.
- Số phiên chụp: 59.
- Số ảnh cần kiểm duyệt chất lượng: 14.
- Số cặp tương đồng mạnh khác lớp: 319.
- Số cặp tương đồng mạnh cùng lớp liên phiên: 1.714.
- Số cặp ưu tiên kiểm duyệt: 499.

Các cặp tương đồng được xem là ứng viên cần kiểm tra, chưa phải kết luận về ảnh trùng lặp hoặc sai nhãn.

## 7. Công cụ và công nghệ

| Công nghệ | Mục đích |
|---|---|
| Python | Ngôn ngữ lập trình |
| PyTorch | Xây dựng và huấn luyện mô hình |
| timm | Sử dụng ConvNeXt V2 |
| OpenCV | Xử lý hình ảnh |
| Pillow | Đọc và biến đổi ảnh |
| Pandas | Quản lý dữ liệu và nhãn |
| NumPy | Tính toán dữ liệu |
| Matplotlib | Trực quan hóa |
| ImageHash | Phân tích tương đồng ảnh |
| Gradio | Xây dựng giao diện kiểm duyệt |
| CUDA | Tăng tốc tính toán bằng GPU |
| Git/GitHub | Quản lý mã nguồn |

## 8. Môi trường thực nghiệm

- Hệ điều hành: Windows.
- IDE: Antigravity.
- Python: 3.13.
- GPU: NVIDIA Quadro RTX 3000 (6GB VRAM).
- Framework: PyTorch hỗ trợ CUDA.

## 9. Hướng dẫn sử dụng

### Cài đặt môi trường

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
```

### Phân tích dữ liệu

```powershell
python scripts/eda.py
```

### Làm sạch dữ liệu

```powershell
python scripts/clean_data.py
```

### Chuẩn bị dữ liệu kiểm duyệt

```powershell
python scripts/prepare_annotation.py
```

### Khởi chạy công cụ kiểm duyệt

```powershell
python annotation_app.py
```

Truy cập: http://127.0.0.1:7861

### Chạy kiểm thử

```powershell
python -m unittest discover -s tests -v
```

## 10. Tiến độ thực hiện

- [x] Thu thập dữ liệu.
- [x] Thiết lập môi trường GPU.
- [x] Phân tích EDA.
- [x] Làm sạch sơ bộ.
- [x] Phân nhóm ứng viên mẫu lá.
- [x] Kiểm toán tương đồng liên phiên.
- [x] Xây dựng công cụ kiểm duyệt.
- [ ] Hoàn thiện chức năng gán nhãn.
- [ ] Kiểm duyệt và hoàn thiện dữ liệu.
- [ ] Chia tập dữ liệu.
- [ ] Tiền xử lý và Augmentation.
- [ ] Huấn luyện CNN Baseline.
- [ ] Huấn luyện ConvNeXt V2.
- [ ] Đánh giá và so sánh mô hình.
- [ ] Kiểm thử trên dữ liệu thực tế.
- [ ] Triển khai ứng dụng Web.

## 11. Lưu ý

Dự án đang trong quá trình nghiên cứu và phát triển. Dữ liệu nguồn, môi trường ảo, thông tin bảo mật và trọng số mô hình không được lưu trực tiếp trong repository.

Các kết quả đánh giá mô hình sẽ được cập nhật sau khi hoàn thành quá trình kiểm duyệt dữ liệu, chia tập và huấn luyện.
