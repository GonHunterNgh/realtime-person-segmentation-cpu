# Hệ thống tách người, tinh chỉnh biên vùng tách và phủ hiệu ứng ảnh thời gian thực trên CPU

Đồ án cuối kỳ môn **Xử lý ảnh số** (PGS.TS. Hoàng Văn Dũng — Khoa CNTT, Trường ĐH Sư phạm Kỹ thuật TP.HCM / ĐH Công nghệ Kỹ thuật TP.HCM).

Ứng dụng chạy hoàn toàn cục bộ trên **CPU** bằng Python, cho phép tách vùng quan tâm (**Khuôn mặt / Người / Hậu cảnh**), đối chứng trực tiếp giữa nhánh **MediaPipe** và nhánh **Cổ điển**, bật/tắt chuỗi **tinh chỉnh mặt nạ** (Hình thái học -> Làm mượt biên -> Ổn định thời gian EMA), phủ **11 hiệu ứng / ảnh nền / nhãn dán 2D** và quan sát song song ở chế độ đối chứng **2×2**.

- **Chỉ tiêu hiệu năng CPU theo đề cương:** đạt tối thiểu **25 FPS** ở `640×480` và tối thiểu **18 FPS** ở `1280×720`.
- **Thực đo trên máy Windows (CPU AMD Ryzen 9 7945HX, 31.7 GB RAM):** đạt **30.4–86.5 FPS** ở `640×480` và **28.1 FPS** ở `1280×720` (`bg_blur` + tinh chỉnh).

---

## 1. Cấu trúc thư mục

```text
03_Tieu_Luan_Cuoi_Ky_App/
├── main.py                  # Giao diện CustomTkinter 2 cột (đúng Hình 3.3)
├── evaluate.py              # Script thực nghiệm Phần 4 (TC-01 IoU, TC-02 đứng yên ΔM_t, TC-05 Bảng 4.2)
├── generate_evidence.py     # Xuất bộ ảnh đối chứng 2×2 cho TC-01..TC-04 vào outputs/evidence/
├── requirements.txt         # Danh sách thư viện Python cần cài
├── README.md                # Tài liệu chạy chương trình & bản đồ đọc code ôn vấn đáp
├── src/
│   ├── __init__.py          # Gom toàn bộ hàm/lớp lõi để import gọn
│   ├── capture.py           # Module 1: Đọc webcam/video (ưu tiên CAP_DSHOW trên Windows), mirror, resize, CLAHE kênh L (LAB)
│   ├── segmentation.py      # Module 2: Tách vùng ROI (MediaPipe / Cổ điển) + chuỗi tinh chỉnh Mask
│   ├── effects.py           # Module 3: 11 hiệu ứng theo 3 ROI + dán nhãn PNG Affine 2D
│   └── compositor.py        # Module 4: Alpha Blending (cv2.blendLinear), khung đối chứng 2×2, FPSCounter, lưu ảnh
├── assets/
│   ├── models/              # Mô hình MediaPipe Tasks (.tflite / .task) chạy offline trên CPU
│   ├── bg_office.jpg        # Ảnh nền mẫu văn phòng (1280×720)
│   ├── bg_beach.jpg         # Ảnh nền mẫu bãi biển (1280×720)
│   ├── glasses.png          # Nhãn dán kính râm (PNG có kênh alpha)
│   ├── cat_ears.png         # Nhãn dán tai mèo (PNG có kênh alpha)
│   ├── mustache.png         # Nhãn dán ria mép (PNG có kênh alpha)
│   ├── sample_test.mp4      # Video mẫu chuyển động tự sinh khi chạy evaluate.py hoặc main.py --demo
│   └── sample_tc02_stationary.mp4  # Video mẫu đứng yên tự sinh dành riêng cho TC-02
├── outputs/                 # Ảnh chụp từ giao diện, mặt nạ GT mẫu, evidence/ (TC-01..TC-04) và benchmark (.csv / .md)
└── tests/
    └── test_pipeline.py     # Bộ kiểm thử tự động kiểm tra toàn bộ 4 module (52 test cases)
```

---

## 2. Cài đặt và chạy nhanh

> **Lưu ý phiên bản Python:** Nên dùng **Python 3.10 – 3.12** (tránh Python 3.14 vì một số bản MediaPipe/OpenCV cũ chưa hỗ trợ đầy đủ). Nếu máy đã có sẵn `.venv` trong thư mục dự án, chỉ cần kích hoạt rồi chạy ngay.

### Cài đặt môi trường mới

```bash
cd 03_Tieu_Luan_Cuoi_Ky_App
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Chạy ứng dụng giao diện (`main.py`)

```bash
# Chạy mặc định: mở Webcam (nếu máy chưa có camera hoặc chưa cấp quyền sẽ tự chuyển sang Video mẫu)
python main.py

# Chạy thẳng video mẫu có sẵn (không cần webcam)
python main.py --demo

# Mở một tệp video tự quay và chọn sẵn hiệu ứng
python main.py --video path/to/my_video.mp4 --roi face --effect face_sticker
```

### Chạy thực nghiệm lấy số liệu Bảng 4.1 & 4.2 (`evaluate.py`) và ảnh minh chứng (`generate_evidence.py`)

```bash
# Chạy 1 lệnh duy nhất: tự tạo video mẫu, video đứng yên TC-02, 20 mặt nạ GT và xuất bảng + ảnh minh chứng 2×2
python evaluate.py --save-evidence

# Hoặc chạy trên video tự quay của nhóm (tách riêng clip đứng yên --tc02-video cho TC-02)
python evaluate.py --video video_tu_quay.mp4 --gt-dir thu_muc_gt_masks/ --tc02-video video_dung_yen.mp4 --ema-alpha 0.6 --save-evidence

# Xuất riêng bộ 4 ảnh đối chứng 2×2 cho TC-01..TC-04 (có thể truyền video thật cho từng TC)
python generate_evidence.py --video real.mp4 --gt-dir real_gt/ --tc02-video stay.mp4 --tc03-video tilt.mp4 --tc04-video lowlight.mp4
```

Kết quả được in ngay trên terminal và tự lưu thành các tệp dễ đưa vào báo cáo:
- `outputs/benchmark_results.csv` (mở trực tiếp bằng Excel không lỗi tiếng Việt, ghi đủ `ema_alpha` và mức giảm `TC-02`)
- `outputs/benchmark_results.md` (bảng Markdown kèm cấu hình phần cứng CPU/RAM/OS sẵn sàng sao chép vào Word)
- `outputs/evidence/tc01_classical_vs_mediapipe.png`, `tc02_raw_vs_refined.png`, `tc03_sticker_tracking.png`, `tc04_lowlight_clahe.png` và `evidence_summary.md`

### Chạy bộ test tự động (`pytest`)

```bash
pytest -v
```

---

## 3. Bản đồ đọc code (ôn trước khi vấn đáp)

Để nắm trọn luồng xử lý từ khung hình đầu vào đến ảnh hiển thị trên màn hình, đọc theo đúng thứ tự **6 bước** sau:

### Bước 1 — `src/capture.py` (Module 1: Thu nhận & Tiền xử lý)
- **`VideoSource`**: Quản lý thống nhất cả webcam (`int`) lẫn tệp video (`Path`), tự tua về khung 0 khi hết video để chạy lặp đối chứng.
- **`preprocess_frame`**: Lật ngang (`cv2.flip(..., 1)`), đưa về kích thước chuẩn `640×480` hoặc `1280×720` (`INTER_AREA` khi thu nhỏ, `INTER_LINEAR` khi phóng to).
- **`apply_clahe_lab`**: Chuyển `BGR -> LAB` (Ch. 1 & Ch. 2), chạy `CLAHE` chỉ trên **kênh độ sáng L** rồi ghép lại `LAB -> BGR` để cứu vùng tối/ngược sáng mà không làm lệch sắc độ màu da.

### Bước 2 — `src/segmentation.py` (Module 2: Tách vùng ROI & Tinh chỉnh mặt nạ)
- **Nhánh chính (`mediapipe` — Ch. 5 & Ch. 7 Deep CNN):**
  - `_segment_person_mediapipe`: Dùng `selfie_segmenter.tflite` tách vùng người `float32 [0, 1]`. Khi `roi="background"`, đảo mặt nạ bằng `1.0 - person_mask`.
  - `_segment_face_mediapipe`: Dùng `face_landmarker.task` dựng đa giác bao lồi (`cv2.convexHull`) cho vùng mặt và lấy tọa độ hai mắt `(left_eye, right_eye)` (luôn sắp xếp `x_L <= x_R`) cùng đầu mũi `nose`.
- **Nhánh đối chứng (`classical` — Ch. 4, Ch. 5 & Ch. 6):**
  - `detect_skin_mask`: Giao (`AND`) hai dải màu da trong không gian **HSV** và **YCrCb** để tách sắc độ khỏi độ sáng.
  - `_segment_person_classical`: Hợp giữa trừ nền thích nghi **MOG2** (bắt chuyển động) và `detect_skin_mask` (giữ mặt/tay khi đứng yên).
  - `_segment_face_classical`: Dùng Haar Cascade (trên OpenCV 4.x) hoặc thành phần liên thông lớn nhất của màu da (`connectedComponentsWithStats`, Ch. 4) khi chạy OpenCV 5.x (bản OpenCV 5.1 đã bỏ `CascadeClassifier`).
- **Chuỗi tinh chỉnh mặt nạ 3 bước (trọng tâm môn Xử lý ảnh số):**
  1. `refine_morphology` **(Ch. 4 — Hình thái học):** Nhị phân hóa ở ngưỡng `0.5` -> **Phép Mở** ($M \circ B = (M \ominus B) \oplus B$, xóa đốm nhiễu ngoài) -> **Phép Đóng** ($M \bullet B = (M \oplus B) \ominus B$, lấp lỗ khuyết bên trong) với phần tử cấu trúc hình elip (`MORPH_ELLIPSE`).
  2. `feather_mask` **(Ch. 2 — Lọc không gian):** Lọc thông thấp `cv2.GaussianBlur` làm dịu ranh giới 0/1 thành dải chuyển tiếp mềm, giảm răng cưa ở tóc và vai.
  3. `smooth_mask_ema` **(Ổn định theo thời gian):** Bộ lọc trung bình trượt hàm mũ:
     $$M_t = \alpha \cdot M_{\text{curr}} + (1 - \alpha) \cdot M_{t-1}$$
     Tự động đặt lại (`reset`) khi đổi độ phân giải, nguồn video, phương pháp hoặc ROI để không bị bóng mờ khung cũ.

### Bước 3 — `src/effects.py` (Module 3: Hiệu ứng theo ROI & Phủ ảnh)
Tất cả 11 hiệu ứng theo Bảng 3.1 được điều phối qua hàm `apply_effect`:

| Vùng ROI | Mã hiệu ứng | Hàm cài đặt | Kỹ thuật Xử lý ảnh số (Giáo trình) |
| --- | --- | --- | --- |
| `face` | `face_blur` | `effect_face_blur` | Lọc thông thấp Gaussian (Ch. 2) |
| `face` | `face_mosaic` | `effect_face_mosaic` | Giảm mẫu (`INTER_AREA`) + phóng lân cận gần nhất (`INTER_NEAREST`) |
| `face` | `face_smooth` | `effect_face_smooth` | Lọc song phương giữ biên `cv2.bilateralFilter` (Ch. 2) |
| `face` | `face_sticker` | `apply_face_sticker` | Biến đổi **Affine 2D** (tịnh tiến, co giãn theo khoảng cách 2 mắt, xoay góc $-\theta$) + trộn alpha PNG (Ch. 6) |
| `person` | `person_gray` | `effect_person_gray` | Biến đổi ảnh mức xám + pha trộn tuyến tính `addWeighted` (Ch. 1–2) |
| `person` | `person_clahe` | `effect_person_clahe` | Cân bằng lược đồ xám cục bộ CLAHE kênh L trong LAB (Ch. 2) |
| `person` | `person_sketch` | `effect_person_sketch` | Độ lớn gradient **Sobel** ($\sqrt{G_x^2+G_y^2}$) kết hợp biên **Canny** và đảo âm bản `255 - edge` (Ch. 2 & Ch. 5) |
| `person` | `person_glow` | `effect_person_glow` | Tách đường biên mặt nạ (Canny) -> Giãn nở `dilate` -> Gaussian -> cộng sáng có bão hòa (Ch. 4 & Ch. 5) |
| `background` | `bg_blur` | `effect_bg_blur` | Lọc Gaussian trên vùng đảo mặt nạ (downscale 0.5× ở 720p để giữ FPS cao) |
| `background` | `bg_replace` | `effect_bg_replace` | Cắt tỉa giữ tỷ lệ (`_resize_cover`) + thay phông nền ảnh tĩnh |
| `background` | `bg_cartoon` | `effect_bg_cartoon` | Làm phẳng màu bằng 2 lượt `bilateralFilter` + nét biên `medianBlur` + `adaptiveThreshold` (Ch. 2 & Ch. 5) |

### Bước 4 — `src/compositor.py` (Module 4: Trộn ảnh & Đối chứng 2×2)
- **`blend_with_mask`**: Trộn ảnh vector hóa bằng NumPy (không dùng vòng lặp điểm ảnh):
  $$I_{\text{out}}(x, y) = m(x, y) \cdot I_{\text{fg}}(x, y) + (1 - m(x, y)) \cdot I_{\text{bg}}(x, y)$$
- **`build_comparison_grid`**: Ghép 4 ô đúng Hình 3.3 (`1. Anh goc`, `2. Mat na tho`, `3. Mat na tinh chinh`, `4. Ket qua`).
- **`FPSCounter` & `save_snapshot`**: Tính FPS trung bình trên cửa sổ trượt 25–30 khung hình và lưu ảnh chụp vào `outputs/`.

### Bước 5 — `main.py` (Giao diện CustomTkinter)
- Lớp `DigitalImageApp` dựng đúng bố cục 2 cột Hình 3.3 (trái ~75% hiển thị video giữ nguyên tỷ lệ + thanh thông số; phải ~25% gồm đủ 8 nhóm điều khiển).
- Vòng lặp khung hình chạy bằng `self.after(15, self._update_frame)` ngay trên luồng giao diện để tránh xung đột đa luồng trên macOS/Windows và giữ code đơn giản dễ đọc.
- Khi đổi ROI (`Mặt` / `Người` / `Nền`), dropdown hiệu ứng tự cập nhật tương ứng; nếu máy không mở được Webcam sẽ tự chuyển sang `assets/sample_test.mp4` kèm thông báo thay vì văng lỗi.

### Bước 6 — `evaluate.py` (Đo đạc thực nghiệm Phần 4)
- `create_sample_video`: Tạo video mẫu chuyển động có nền phòng nhiều chi tiết + 20 mặt nạ chuẩn Ground Truth.
- `compute_iou` (TC-01): $\text{IoU} = \frac{|M_{\text{pred}} \cap M_{\text{gt}}|}{|M_{\text{pred}} \cup M_{\text{gt}}|}$.
- `compute_mask_jitter` (TC-02): $\Delta M_t = \text{mean}(|M_t - M_{t-1}|)$.
- `evaluate_tc05_table42` (TC-05): Đo FPS và chia rõ thời gian từng bước (`Thu`, `Tách`, `Hiệu ứng` tính bằng ms) cho đúng các cấu hình trong Bảng 4.2.

---

## 4. Những câu hỏi hay gặp khi bảo vệ (vấn đáp)

1. **Vì sao góc xoay nhãn dán phải truyền `-angle_deg` vào `cv2.getRotationMatrix2D`?**
   Trong hệ tọa độ ảnh, trục $Y$ hướng **xuống dưới**. Khi người dùng nghiêng đầu sang phải (mắt phải thấp hơn mắt trái), $y_R - y_L > 0 \Rightarrow \theta = \text{atan2}(y_R - y_L, x_R - x_L) > 0$ (xoay **cùng** chiều kim đồng hồ). Trong khi đó `cv2.getRotationMatrix2D` quy ước góc dương là xoay **ngược** chiều kim đồng hồ. Vì vậy cần đảo dấu `-angle_deg` để kính/nhãn dán nghiêng đúng chiều khuôn mặt.
2. **Vì sao nhánh Cổ điển (`MOG2 + HSV/YCrCb`) có IoU thấp hơn nhiều so với MediaPipe?**
   Màu da chỉ nhận diện được mặt và tay chứ không tách được quần áo/tóc, lại dễ nhận nhầm đồ gỗ hoặc tường màu vàng-nâu trong phòng. Còn MOG2 phụ thuộc nền tĩnh: khi người ngồi ít cử động, phần thân dần bị hấp thụ vào nền. MediaPipe (mạng Deep CNN nhẹ) hiểu ngữ nghĩa toàn bộ cơ thể người nên đạt IoU cao hơn hẳn, nhưng vẫn cần chuỗi hậu xử lý hình thái học + Gaussian + EMA để làm sạch nhiễu biên và giảm rung.
3. **Làm sao hệ thống vẫn đạt > 70 FPS ở độ phân giải `1280×720` chỉ trên CPU?**
   Ở `MaskSegmenter`, ảnh đầu vào được thu gọn về chiều rộng `320px` trước khi đưa qua mạng tách vùng và chuỗi hình thái học, rồi mới nội suy tuyến tính (`INTER_LINEAR`) mặt nạ về `1280×720`. Các bộ lọc nặng như `GaussianBlur` xóa phông hoặc `bilateralFilter` hoạt hình cũng chạy trên ảnh thu gọn `0.5×` rồi phóng lại, giữ chất lượng thị giác mượt mà mà giảm khoảng 4 lần số điểm ảnh cần tính.
4. **Vì sao không chạy CLAHE trực tiếp trên ảnh BGR?**
   Nếu cân bằng sáng độc lập trên 3 kênh B, G, R, tỷ lệ giữa các kênh màu bị thay đổi dẫn đến sai màu da và xuất hiện ám màu lạ. Chuyển sang không gian **LAB** rồi chỉ chạy CLAHE trên kênh độ sáng **L** giúp giữ nguyên sắc độ màu ở hai kênh A và B.

---

## 5. Kết quả thực nghiệm mẫu (đo từ `python evaluate.py --save-evidence` trên Windows CPU)

- **Cấu hình máy đo:** `AMD Ryzen 9 7945HX (32 luồng logic)`, `31.7 GB RAM`, `Windows 10`, Python `3.10.11`, OpenCV `4.10.0`, MediaPipe `0.10.14`.
- **TC-01 (IoU trên 20 khung Ground Truth mẫu):**
  - Cổ điển (`MOG2 + HSV/YCrCb`): `0.1461` (thô) -> `0.1489` (sau tinh chỉnh)
  - MediaPipe (`Selfie Segmenter`): `0.9736` (thô) -> `0.9674` (sau tinh chỉnh, biên mềm hơn)
- **TC-02 (Độ dao động biên $\Delta M_t$ trên chuỗi đứng yên `sample_tc02_stationary.mp4`, $\alpha = 0.60$, Tắt -> Bật tinh chỉnh):**
  - Cổ điển: `0.02165` -> `0.00779` (**giảm 64.0%**)
  - MediaPipe: `0.00050` -> `0.00025` (**giảm 49.1%**)
- **TC-05 (Hiệu năng CPU — Bảng 4.2):**
  - `Xóa phông nền (640×480, Cổ điển, Tắt/Bật)`: **86.5 / 53.7 FPS** (Đạt $\ge 25$)
  - `Xóa phông nền (640×480, MediaPipe, Tắt/Bật)`: **75.6 / 47.9 FPS** (Đạt $\ge 25$)
  - `Xóa phông nền (1280×720, MediaPipe, Bật)`: **28.1 FPS** (Đạt $\ge 18$)
  - `Hiệu ứng vùng người — Sketch (640×480, MediaPipe, Bật)`: **41.5 FPS** (Đạt $\ge 25$)
  - `Gắn nhãn dán mặt — Affine 2D (640×480, MediaPipe, Bật)`: **30.4 FPS** (Đạt $\ge 25$)
