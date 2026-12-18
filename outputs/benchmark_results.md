# Kết quả thực nghiệm đánh giá hệ thống (Phần 4)

- **Nguồn video:** `sample_test.mp4`

## 1. Đối chứng độ chính xác tách vùng người — IoU (TC-01)

| Phương pháp tách vùng | Số khung GT | IoU (Mặt nạ thô) | IoU (Sau tinh chỉnh) |
| --- | ---: | ---: | ---: |
| Cổ điển (MOG2 + HSV/YCrCb) | 20 | 0.1478 | 0.1492 |
| MediaPipe (Selfie Seg) | 20 | 0.9735 | 0.9672 |

## 2. Đánh giá ổn định biên liên khung hình — ΔM_t (TC-02)

| Phương pháp | ΔM_t (Tắt tinh chỉnh) | ΔM_t (Bật tinh chỉnh) | Mức giảm dao động |
| --- | ---: | ---: | ---: |
| Cổ điển | 0.01198 | 0.00747 | 37.6% |
| MediaPipe | 0.00689 | 0.00663 | 3.8% |

## 3. Hiệu năng CPU và thời gian từng module — Bảng 4.2 (TC-05)

| Cấu hình thử nghiệm | Độ phân giải | Tách vùng | Tinh chỉnh | FPS TB | Thu (ms) | Tách (ms) | Hiệu ứng (ms) | Đạt chỉ tiêu | Nhận xét biên / ổn định |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Xóa phông nền | 640×480 | Cổ điển | Tắt | 184.4 | 0.10 | 1.11 | 4.22 | Đạt (≥25) | ΔM_t=0.0297; biên thô dễ rung hơn |
| Xóa phông nền | 640×480 | Cổ điển | Bật | 150.0 | 0.09 | 2.44 | 4.14 | Đạt (≥25) | ΔM_t=0.0257; biên mượt & ổn định |
| Xóa phông nền | 640×480 | MediaPipe | Tắt | 168.8 | 0.09 | 1.60 | 4.23 | Đạt (≥25) | ΔM_t=0.0068; biên thô dễ rung hơn |
| Xóa phông nền | 640×480 | MediaPipe | Bật | 140.6 | 0.10 | 2.98 | 4.03 | Đạt (≥25) | ΔM_t=0.0064; biên mượt & ổn định |
| Xóa phông nền | 1280×720 | MediaPipe | Bật | 77.6 | 0.29 | 3.81 | 8.80 | Đạt (≥18) | ΔM_t=0.0064; biên mượt & ổn định |
| Hiệu ứng vùng người (Sketch) | 640×480 | MediaPipe | Bật | 158.1 | 0.09 | 2.81 | 3.43 | Đạt (≥25) | ΔM_t=0.0064; biên mượt & ổn định |
| Gắn nhãn dán mặt (Affine 2D) | 640×480 | MediaPipe | Bật | 161.9 | 0.09 | 5.20 | 0.89 | Đạt (≥25) | ΔM_t=0.0018; biên mượt & ổn định |
