# Hệ thống tách người, tinh chỉnh biên vùng tách và phủ hiệu ứng ảnh thời gian thực trên CPU

Ứng dụng xử lý ảnh thời gian thực chạy hoàn toàn cục bộ trên **CPU** bằng Python, hỗ trợ tách 3 vùng quan tâm (**Khuôn mặt**, **Người**, **Hậu cảnh**), đối chứng trực tiếp giữa 3 chế độ tách vùng (**MediaPipe Đa lớp**, **MediaPipe Nhanh**, **Cổ điển**), tinh chỉnh & ổn định mặt nạ theo thời gian, áp dụng **11 hiệu ứng theo vùng ROI** và hiển thị song song ở chế độ đối chứng **2×2**.

- **Nhóm thực hiện:** Nhóm 23 — Trần Thiên Bảo (`24110162`), Hoa Vĩ Khang (`24110240`), Nguyễn Ngọc Thoại (`24110342`).
- **Mục tiêu hiệu năng CPU:** tối thiểu **25 FPS** tại `640×480` và **18 FPS** tại `1280×720`.

---

## 1. Tính năng chính

- **3 chế độ tách vùng ROI (`face`, `person`, `background`):**
  - **MP Đa lớp (`selfie_multiclass_256x256.tflite` — mặc định):** mô hình 6 lớp (`background`, `hair`, `body-skin`, `face-skin`, `clothes`, `others`), tính xác suất chủ thể theo tỷ số $\frac{\max(P_{\text{fg}})}{\max(P_{\text{fg}}) + P_{\text{bg}}}$ để loại bỏ nhiễu cộng dồn trên bóng nền.
  - **MP Nhanh (`selfie_segmenter.tflite`):** mô hình nhị phân gọn nhẹ (244 KB) cho tốc độ tối đa trên CPU.
  - **Cổ điển (`classical`):** trừ nền thích nghi `MOG2` kết hợp phân ngưỡng màu da `HSV ∩ YCrCb` và `Haar Cascade` / thành phần liên thông lớn nhất.
- **Chuỗi tinh chỉnh và ổn định mặt nạ (bật/tắt trực tiếp trên giao diện):**
  - Luôn thực hiện tinh chỉnh trên mặt nạ chủ thể trước, chỉ đảo `1 - mask` sau cùng khi chọn ROI `background` để không làm ăn mòn chi tiết tay/tóc.
  - Phân ngưỡng trễ 2 mức (`hysteresis_threshold_mask`) kết hợp lọc hình thái học (`Opening → Closing`) co giãn kích thước nhân theo độ phân giải.
  - Lọc bám biên thực `Guided Filter` (`guided_filter_mask`) kết hợp `Gaussian Feathering`.
  - Lọc ổn định theo thời gian **Motion-Adaptive EMA** (`smooth_mask_ema(..., adaptive=True)`): giữ chống rung mạnh ở vùng biên tĩnh và tự tăng hệ số $\alpha$ cục bộ tại vùng cử động nhanh.
- **11 hiệu ứng xử lý ảnh phân theo 3 vùng ROI** kèm thanh trượt cường độ (`0.0 – 1.0`) và độ mượt EMA (`0.10 – 1.00`).
- **Giao diện CustomTkinter 2 cột trực tiếp:** hiển thị toàn khung hoặc lưới đối chứng **2×2** (`Ảnh gốc | Mặt nạ thô | Mặt nạ tinh chỉnh | Kết quả`), hỗ trợ bật **CLAHE (kênh L trong LAB)** khi thiếu sáng, nạp ảnh nền/nhãn dán PNG tùy chọn, chụp ảnh kết quả và nút **Xuất 11 mẫu** hàng loạt.

---

## 2. Danh mục 11 hiệu ứng theo vùng ROI

| Vùng ROI | Mã hiệu ứng | Mô tả kỹ thuật (`src/effects.py`) |
| --- | --- | --- |
| `face` | `face_blur` | Làm mờ Gaussian trên vùng khuôn mặt (downscale `0.5×` khi rộng ≥ 960 px) |
| `face` | `face_mosaic` | Khảm ô vuông (`INTER_NEAREST`) tính trung bình có trọng số theo `face_mask` để tránh lem màu nền ở viền hàm |
| `face` | `face_smooth` | Làm mịn da giữ biên bằng bộ lọc song phương (`cv2.bilateralFilter`) |
| `face` | `face_sticker` | Gắn nhãn dán PNG RGBA (`glasses.png`, `cat_ears.png`) bằng biến đổi **Affine 2D** (co giãn theo khoảng cách 2 mắt, xoay góc $-\theta$, trộn kênh alpha) |
| `person` | `person_gray` | Chuyển vùng người sang tông trắng đen nổi bật chủ thể |
| `person` | `person_clahe` | Tăng tương phản cục bộ bằng `CLAHE` riêng kênh độ sáng `L` trong không gian `LAB` |
| `person` | `person_sketch` | Tranh vẽ nét chì kết hợp độ lớn gradient `Sobel` và biên `Canny` |
| `person` | `person_glow` | Tạo viền sáng neon tỏa chủ yếu ra ngoài đường biên `Canny` của mặt nạ người |
| `background` | `bg_blur` | Xóa phông **Normalized Background-Only Blur** ($\frac{\text{Gaussian}(I \cdot W_{\text{bg}})}{\text{Gaussian}(W_{\text{bg}})}$) giúp loại bỏ quầng lem màu (halo) quanh chủ thể |
| `background` | `bg_replace` | Thay phông nền ảnh tĩnh tự động cắt giữa (`center-crop`) giữ đúng tỷ lệ |
| `background` | `bg_cartoon` | Phong cách hoạt hình (`Bilateral` 2 lượt + `Median` + `adaptiveThreshold`), khử nét viền đen giả sát đường cắt chủ thể |

---

## 3. Cấu trúc dự án

```text
03_Tieu_Luan_Cuoi_Ky_App/
├── main.py                      # Giao diện CustomTkinter 2 cột và vòng lặp xử lý thời gian thực
├── export_demo_samples.py       # Xuất trọn bộ 11 mẫu hiệu ứng, lưới 3×4 và ảnh đối chứng trước/sau
├── evaluate.py                  # Đo đạc định lượng tự động (TC-01 IoU, TC-02 ΔM_t, TC-05 FPS/độ trễ)
├── generate_evidence.py         # Xuất bộ ảnh minh chứng 2×2 cho TC-01..TC-04 vào outputs/evidence/
├── requirements.txt             # Danh sách thư viện Python phụ thuộc
├── README.md                    # Tài liệu kỹ thuật và hướng dẫn chạy dự án
├── src/
│   ├── __init__.py              # Export công khai các lớp và hàm lõi
│   ├── capture.py               # Module 1: VideoSource (webcam/video lặp, ưu tiên CAP_DSHOW trên Windows), mirror, resize, CLAHE (LAB)
│   ├── segmentation.py          # Module 2: MaskSegmenter (MediaPipe Đa lớp/Nhanh & Cổ điển), Hysteresis, Morphology, Guided Filter, Adaptive EMA
│   ├── effects.py               # Module 3: 11 hiệu ứng ROI và phủ nhãn dán Affine 2D
│   └── compositor.py            # Module 4: Alpha Blending (cv2.blendLinear), lưới 2×2, FPSCounter, save_snapshot
├── assets/
│   ├── models/
│   │   ├── selfie_multiclass_256x256.tflite  # MediaPipe Selfie Multiclass Segmenter (6 lớp)
│   │   ├── selfie_segmenter.tflite           # MediaPipe Selfie Segmenter gọn nhẹ
│   │   └── face_landmarker.task              # MediaPipe Face Landmarker (468 điểm mốc)
│   ├── bg_office_modern.jpg     # Ảnh nền mặc định văn phòng hiện đại
│   ├── bg_office.jpg            # Ảnh nền mẫu văn phòng
│   ├── bg_beach.jpg             # Ảnh nền mẫu bãi biển
│   ├── glasses.png              # Nhãn dán kính mắt (PNG RGBA)
│   └── cat_ears.png             # Nhãn dán tai mèo (PNG RGBA)
├── outputs/
│   ├── benchmark_results.csv    # Bảng số liệu đo đạc định lượng (.csv)
│   ├── benchmark_results.md     # Bảng số liệu đo đạc định lượng (.md)
│   └── evidence/                # Ảnh minh chứng đối chứng TC-01..TC-04
└── tests/
    └── test_pipeline.py         # Bộ kiểm thử đơn vị tự động bằng pytest (68 test cases)
```

---

## 4. Cài đặt môi trường

Yêu cầu **Python 3.10 – 3.12**.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 5. Hướng dẫn chạy

### Chạy ứng dụng giao diện (`main.py`)

```bash
# Mở trực tiếp Webcam (tự chuyển sang video mẫu nếu máy không có camera)
python main.py

# Chạy bằng video mẫu tạo sẵn
python main.py --demo

# Chạy với tệp video và cấu hình chỉ định
python main.py --video path/to/video.mp4 --resolution 1280x720 --mp-model multiclass --roi background --effect bg_blur
```

Các tham số dòng lệnh chính của `main.py`:

| Tham số | Giá trị hợp lệ / Mặc định | Mô tả |
| --- | --- | --- |
| `--demo` | cờ bật | Dùng video mẫu `assets/sample_test.mp4` |
| `--video <path>` | đường dẫn tệp | Mở tệp video đầu vào (`.mp4`, `.avi`, `.mov`, `.mkv`) |
| `--resolution` | `640x480` (mặc định), `1280x720` | Độ phân giải xử lý ban đầu |
| `--method` | `mediapipe` (mặc định), `classical` | Nhánh tách vùng ban đầu |
| `--mp-model` | `multiclass` (mặc định), `selfie` | Mô hình MediaPipe sử dụng |
| `--roi` | `face`, `person`, `background` (mặc định) | Vùng quan tâm ROI ban đầu |
| `--effect` | mã hiệu ứng (mặc định `bg_blur`) | Hiệu ứng ban đầu thuộc ROI tương ứng |
| `--no-grid` | cờ bật | Tắt chế độ đối chứng `2×2` lúc khởi động |
| `--snapshot <path>` | đường dẫn tệp PNG | Lưu 1 khung hình sau khi chạy ổn định rồi thoát |
| `--auto-close <sec>` | số giây (`float`) | Tự động đóng cửa sổ sau `N` giây |

### Xuất bộ 11 mẫu hiệu ứng (`export_demo_samples.py`)

Có thể bấm trực tiếp nút **Xuất 11 mẫu** trên giao diện `main.py` hoặc chạy từ dòng lệnh:

```bash
python export_demo_samples.py --video path/to/video.mp4 --frame 45
python export_demo_samples.py --image path/to/portrait.png --out-dir outputs/demo_11_effects
```

Kết quả được lưu tại `outputs/demo_11_effects/`, gồm ảnh gốc, các ảnh rời cho từng hiệu ứng, lưới tổng hợp `demo_11_effects_grid.png`, lưới `demo_grid_2x2_bg_blur.png` và ảnh đối chứng `compare_before_after_accuracy.png`.

### Chạy đo đạc thực nghiệm (`evaluate.py`, `generate_evidence.py`)

```bash
# Chạy đầy đủ TC-01, TC-02, TC-05 và xuất bảng kết quả + ảnh minh chứng
python evaluate.py --save-evidence

# Chạy với bộ video và mặt nạ Ground Truth riêng
python evaluate.py --video video.mp4 --gt-dir gt_masks/ --tc02-video stationary.mp4 --ema-alpha 0.6 --save-evidence

# Xuất riêng 4 ảnh minh chứng 2×2 (TC-01..TC-04)
python generate_evidence.py
```

### Chạy kiểm thử tự động (`pytest`)

```bash
pytest tests/test_pipeline.py -v
```

---

## 6. Kết quả kiểm thử & hiệu năng thực đo

- **Bộ kiểm thử tự động (`tests/test_pipeline.py`):** **68 / 68 passed**, bao phủ toàn bộ 4 module lõi, chuỗi tinh chỉnh (`Hysteresis`, `Opening → Closing`, `Guided Filter`, `Motion-Adaptive EMA`, tính đối xứng mặt nạ nền/người), toàn bộ 11 hiệu ứng (bao gồm chống halo ở `bg_blur`, xoay đúng dấu $-\theta$ ở `face_sticker`), khung `2×2` và các hàm đo `evaluate.py` / `generate_evidence.py`.
- **Hiệu năng CPU thực đo cho luồng `bg_blur` (có tinh chỉnh đầy đủ, `infer_width = 320`):**

| Chế độ tách vùng | `640×480` (Chỉ tiêu ≥ 25 FPS) | `1280×720` (Chỉ tiêu ≥ 18 FPS) |
| --- | --- | --- |
| **MP Đa lớp (`multiclass`)** | **51.3 FPS** (`19.50 ms/khung`) | **40.7 FPS** (`24.57 ms/khung`) |
| **MP Nhanh (`selfie`)** | **192.7 FPS** (`5.19 ms/khung`) | **97.4 FPS** (`10.27 ms/khung`) |

- **Thực nghiệm chuẩn trên Windows CPU (`AMD Ryzen 9 7945HX`, `31.7 GB RAM`, `evaluate.py`):**
  - **TC-01 (IoU):** Cổ điển `0.1461 → 0.1489` | MediaPipe `0.9736 → 0.9674`.
  - **TC-02 (Giảm dao động biên $\Delta M_t$, $\alpha = 0.60$):** Cổ điển giảm **64.0%** | MediaPipe giảm **49.1%**.
  - **TC-05 (FPS trung bình):** `640×480` đạt **30.4 – 86.5 FPS**, `1280×720` (`bg_blur` + tinh chỉnh) đạt **28.1 FPS**.
