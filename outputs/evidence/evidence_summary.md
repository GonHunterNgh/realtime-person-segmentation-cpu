# Ảnh minh chứng thực nghiệm (TC-01 .. TC-04)

| Kịch bản | Tệp ảnh đầu ra | Tóm tắt định lượng |
| --- | --- | --- |
| **TC-01** | `tc01_classical_vs_mediapipe.png` | Cổ điển IoU=`0.1379` vs MediaPipe IoU=`0.9683` (frame #20) |
| **TC-02** | `tc02_raw_vs_refined.png` | Chuỗi đứng yên ($\alpha=0.60$): $\Delta M_t$ giảm từ `0.00050` xuống `0.00026` (**-48.9%**) |
| **TC-03** | `tc03_sticker_tracking.png` | Nhãn dán `glasses.png` bám theo 4 tư thế (thẳng / nghiêng trái / nghiêng phải / phóng to) |
| **TC-04** | `tc04_lowlight_clahe.png` | Độ sáng trung bình kênh L: `69.1` → `90.2`; tương phản vùng tối (`FG_std`): `17.0` → `23.4`; IoU tách người: `0.981` → `0.985` |

> **Chạy lại trên video người thật của nhóm:**
> ```bash
> python generate_evidence.py --video real.mp4 --gt-dir real_gt/ --tc02-video stay.mp4 --tc03-video tilt.mp4 --tc04-video lowlight.mp4
> ```
