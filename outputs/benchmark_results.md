# Kết quả thực nghiệm đánh giá hệ thống (Phần 4)

## Cấu hình môi trường & dữ liệu thử nghiệm

- **CPU:** `AMD Ryzen 9 7945HX with Radeon Graphics (32 luồng logic)`
- **RAM:** `31.7 GB`
- **Hệ điều hành:** `Windows 10 (AMD64)`
- **Môi trường phần mềm:** Python `3.10.11`, OpenCV `4.10.0`, MediaPipe `0.10.14`
- **Nguồn video TC-01 / TC-05:** `sample_test.mp4`
- **Nguồn video TC-02 (chủ thể đứng yên):** `sample_tc02_stationary.mp4` (tham số EMA $\alpha = 0.60$)

## 1. Đối chứng độ chính xác tách vùng người — IoU (TC-01)

| Phương pháp tách vùng | Số khung GT | IoU (Mặt nạ thô) | IoU (Sau tinh chỉnh) |
| --- | ---: | ---: | ---: |
| Cổ điển (MOG2 + HSV/YCrCb) | 20 | 0.1461 | 0.1489 |
| MediaPipe (Selfie Seg) | 20 | 0.9736 | 0.9674 |

## 2. Đánh giá ổn định biên liên khung hình trên chủ thể đứng yên — ΔM_t (TC-02)

| Phương pháp | Tham số EMA (α) | ΔM_t (Tắt tinh chỉnh) | ΔM_t (Bật tinh chỉnh) | Mức giảm dao động |
| --- | ---: | ---: | ---: | ---: |
| Cổ điển | 0.60 | 0.02165 | 0.00779 | 64.0% |
| MediaPipe | 0.60 | 0.00050 | 0.00025 | 49.1% |

## 3. Hiệu năng CPU và thời gian từng module — Bảng 4.2 (TC-05)

| Cấu hình thử nghiệm | Độ phân giải | Tách vùng | Tinh chỉnh | FPS TB | Thu (ms) | Tách (ms) | Hiệu ứng (ms) | Đạt chỉ tiêu | Nhận xét biên / ổn định |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Xóa phông nền | 640×480 | Cổ điển | Tắt | 86.5 | 0.54 | 6.85 | 4.17 | Đạt (≥25) | ΔM_t=0.0297; biên thô dễ rung hơn |
| Xóa phông nền | 640×480 | Cổ điển | Bật | 53.7 | 0.56 | 13.86 | 4.18 | Đạt (≥25) | α=0.60, ΔM_t=0.0258; biên mượt & ổn định |
| Xóa phông nền | 640×480 | MediaPipe | Tắt | 75.6 | 0.55 | 8.40 | 4.26 | Đạt (≥25) | ΔM_t=0.0068; biên thô dễ rung hơn |
| Xóa phông nền | 640×480 | MediaPipe | Bật | 47.9 | 0.56 | 15.92 | 4.40 | Đạt (≥25) | α=0.60, ΔM_t=0.0064; biên mượt & ổn định |
| Xóa phông nền | 1280×720 | MediaPipe | Bật | 28.1 | 1.87 | 26.60 | 7.11 | Đạt (≥18) | α=0.60, ΔM_t=0.0064; biên mượt & ổn định |
| Hiệu ứng vùng người (Sketch) | 640×480 | MediaPipe | Bật | 41.5 | 0.55 | 15.54 | 8.02 | Đạt (≥25) | α=0.60, ΔM_t=0.0064; biên mượt & ổn định |
| Gắn nhãn dán mặt (Affine 2D) | 640×480 | MediaPipe | Bật | 30.4 | 0.50 | 30.29 | 2.11 | Đạt (≥25) | α=0.60, ΔM_t=0.0018; biên mượt & ổn định |
