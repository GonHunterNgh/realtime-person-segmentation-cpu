"""
Module 4 (Core): Tổng hợp ảnh theo mặt nạ mềm, khung đối chứng 2x2, đo FPS và lưu ảnh.

Nhiệm vụ chính theo đề cương:
- Trộn ảnh (Alpha Blending) theo công thức vector hóa trên NumPy:
      I_out = m * I_fg + (1 - m) * I_bg
- Dựng khung hiển thị đối chứng 2x2 đúng Hình 3.3:
      [1. Ảnh gốc | 2. Mặt nạ thô]
      [3. Mặt nạ tinh chỉnh | 4. Kết quả đầu ra]
- Bộ đếm FPS trượt mượt và lưu thời gian xử lý từng bước (ms).
- Chụp và lưu ảnh kết quả vào thư mục outputs/ kèm mốc thời gian.
"""

from collections import deque
from datetime import datetime
from pathlib import Path
import time
import cv2
import numpy as np


def blend_with_mask(
    fg_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Trộn hai ảnh theo mặt nạ mềm bằng công thức Alpha Blending trên NumPy:
        I_out(x, y) = m(x, y) * I_fg(x, y) + (1 - m(x, y)) * I_bg(x, y)

    Trong đó:
        - fg_bgr: Ảnh đã áp hiệu ứng (hoặc ảnh lớp phủ), dtype uint8.
        - bg_bgr: Ảnh gốc (phần giữ nguyên), dtype uint8.
        - mask: Mặt nạ mềm float32 trong đoạn [0.0, 1.0], kích thước (H, W).
                Giá trị 1.0 lấy hoàn toàn từ fg_bgr, giá trị 0.0 giữ nguyên bg_bgr.
    """
    # Đảm bảo mặt nạ cùng kích thước (H, W) với ảnh đầu vào
    h, w = bg_bgr.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    # Chuẩn hóa mặt nạ về [0, 1] float32 liên tục trong bộ nhớ
    w1 = np.ascontiguousarray(np.clip(mask.astype(np.float32, copy=False), 0.0, 1.0))
    w2 = 1.0 - w1

    # Ưu tiên cv2.blendLinear (SIMD đa luồng C++ trong OpenCV) để tránh cấp phát nhiều
    # mảng float32 lớn trên Windows, giữ đúng công thức I_out = w1 * fg + w2 * bg.
    if fg_bgr.dtype == np.uint8 and bg_bgr.dtype == np.uint8 and hasattr(cv2, "blendLinear"):
        return cv2.blendLinear(fg_bgr, bg_bgr, w1, w2)

    alpha = w1[:, :, np.newaxis]
    blended = alpha * fg_bgr.astype(np.float32) + (1.0 - alpha) * bg_bgr.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def decontaminate_foreground(
    frame_bgr: np.ndarray,
    person_mask: np.ndarray,
) -> np.ndarray:
    """
    Khử lem màu nền cũ (Color Spill / Foreground Color Decontamination) trên dải biên
    bán trong suốt (0.04 < alpha < 0.96) quanh tóc và vai trước khi ghép lên nền mới.

    Nguyên lý vật lý (Image Matting): tại biên, ảnh camera là I = a*F + (1-a)*B_cũ.
    Hàm ước lượng màu chủ thể sạch F_clean bằng trung bình có trọng số alpha^2 từ vùng
    lõi chủ thể lân cận ở tỷ lệ 0.5x rồi thay thế mềm trong dải biên, giữ nguyên 100%
    điểm ảnh lõi (alpha >= 0.96) và vùng nền ngoài (alpha <= 0.04).
    """
    h, w = frame_bgr.shape[:2]
    m = person_mask.astype(np.float32, copy=False)
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    m = np.clip(m, 0.0, 1.0)

    edge_band = (m > 0.04) & (m < 0.96)
    if not np.any(edge_band):
        return frame_bgr

    sw, sh = (w // 2, h // 2) if w >= 640 else (w, h)
    small_img = (
        cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        if (sw, sh) != (w, h)
        else frame_bgr
    ).astype(np.float32)
    small_m = (
        cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA)
        if (sw, sh) != (w, h)
        else m
    )

    # Chỉ ước lượng màu sạch từ vùng lõi chắc chắn (alpha >= 0.85) để không bị lẫn màu tường ở dải biên
    w_fg = np.where(small_m >= 0.85, small_m * small_m, 0.0).astype(np.float32)
    num = cv2.GaussianBlur(small_img * w_fg[:, :, np.newaxis], (11, 11), 0)
    den = cv2.GaussianBlur(w_fg, (11, 11), 0)[:, :, np.newaxis]
    clean_small = np.where(den > 1e-2, num / np.maximum(den, 1e-2), small_img)
    clean_small = np.clip(clean_small, 0, 255).astype(np.uint8)

    if (sw, sh) != (w, h):
        clean_full = cv2.resize(clean_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        clean_full = clean_small

    # Chỉ thay màu trong dải biên bán trong suốt; cường độ khử tỷ lệ với (1 - alpha)
    spill_w = np.where(edge_band, np.clip((1.0 - m) * 1.15, 0.0, 0.85), 0.0).astype(np.float32)
    return blend_with_mask(clean_full, frame_bgr, spill_w)


def mask_to_bgr(mask: np.ndarray) -> np.ndarray:
    """Chuyển mặt nạ mềm float32 [0, 1] thành ảnh xám 3 kênh BGR (0..255) để hiển thị."""
    mask_u8 = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR)


def _draw_tile_label(tile_bgr: np.ndarray, text: str) -> np.ndarray:
    """Vẽ nhãn gọn đẹp trên nền tối góc trên-trái của mỗi ô trong khung đối chứng 2x2."""
    out = tile_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55 if out.shape[1] >= 320 else 0.42
    thickness = 1

    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 8, 6
    box_w = min(out.shape[1], text_w + pad_x * 2)
    box_h = min(out.shape[0], text_h + baseline + pad_y * 2)

    # Làm tối nhẹ vùng nền sau chữ để chữ trắng luôn dễ đọc trên cả nền sáng và nền tối
    overlay = out[0:box_h, 0:box_w]
    out[0:box_h, 0:box_w] = (overlay * 0.45).astype(np.uint8)

    cv2.putText(
        out,
        text,
        (pad_x, pad_y + text_h),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return out


def build_comparison_grid(
    original_bgr: np.ndarray,
    raw_mask: np.ndarray,
    refined_mask: np.ndarray,
    output_bgr: np.ndarray,
    target_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """
    Dựng khung hình đối chứng 2x2 theo Hình 3.3 của đề cương:
        - Ô trên-trái:  1. Ảnh gốc
        - Ô trên-phải:  2. Mặt nạ thô (Raw Mask)
        - Ô dưới-trái:  3. Mặt nạ sau tinh chỉnh (Refined Mask)
        - Ô dưới-phải:  4. Ảnh kết quả đầu ra (Output)

    Tham số:
        target_size: (width, height) tổng của lưới 2x2. Nếu None sẽ giữ đúng kích thước ảnh gốc.
    """
    h, w = original_bgr.shape[:2]
    total_w, total_h = target_size if target_size is not None else (w, h)
    tile_w = max(1, total_w // 2)
    tile_h = max(1, total_h // 2)

    # Thu gọn từng thành phần về đúng kích thước 1/4 khung hiển thị
    tile_orig = cv2.resize(original_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
    tile_raw = cv2.resize(mask_to_bgr(raw_mask), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
    tile_ref = cv2.resize(mask_to_bgr(refined_mask), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
    tile_out = cv2.resize(output_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

    # Gắn nhãn tiếng Việt không dấu (OpenCV putText hỗ trợ ASCII) cho từng ô
    tile_orig = _draw_tile_label(tile_orig, "1. Anh goc")
    tile_raw = _draw_tile_label(tile_raw, "2. Mat na tho")
    tile_ref = _draw_tile_label(tile_ref, "3. Mat na tinh chinh")
    tile_out = _draw_tile_label(tile_out, "4. Ket qua")

    # Ghép 2 hàng x 2 cột
    top_row = np.hstack((tile_orig, tile_raw))
    bottom_row = np.hstack((tile_ref, tile_out))
    grid = np.vstack((top_row, bottom_row))

    # Vẽ đường kẻ mảnh phân tách 4 ô cho dễ nhìn
    line_color = (70, 70, 70)
    cv2.line(grid, (tile_w, 0), (tile_w, grid.shape[0] - 1), line_color, 1)
    cv2.line(grid, (0, tile_h), (grid.shape[1] - 1, tile_h), line_color, 1)

    return grid


class FPSCounter:
    """
    Đo tốc độ xử lý FPS trượt mượt (moving average) và thời gian từng bước (ms).
    """

    def __init__(self, window_size: int = 30):
        self.window_size = max(1, int(window_size))
        self.frame_times: deque[float] = deque(maxlen=self.window_size)
        self.step_times: dict[str, deque[float]] = {}
        self._frame_start: float | None = None

    def start_frame(self) -> float:
        """Đánh dấu thời điểm bắt đầu xử lý 1 khung hình."""
        self._frame_start = time.perf_counter()
        return self._frame_start

    def end_frame(self, step_times_ms: dict[str, float] | None = None) -> float:
        """
        Kết thúc 1 khung hình, cập nhật lịch sử thời gian và trả về FPS trung bình trượt.
        """
        now = time.perf_counter()
        if self._frame_start is not None:
            dt = max(now - self._frame_start, 1e-6)
            self.frame_times.append(dt)
        self._frame_start = None

        if step_times_ms:
            for name, ms in step_times_ms.items():
                if name not in self.step_times:
                    self.step_times[name] = deque(maxlen=self.window_size)
                self.step_times[name].append(float(ms))

        return self.get_fps()

    def get_fps(self) -> float:
        """Tính FPS trung bình trên cửa sổ trượt gần nhất."""
        if not self.frame_times:
            return 0.0
        avg_dt = sum(self.frame_times) / len(self.frame_times)
        return 1.0 / avg_dt if avg_dt > 0 else 0.0

    def get_step_averages(self) -> dict[str, float]:
        """Trả về thời gian xử lý trung bình (ms) của từng bước đã ghi nhận."""
        return {
            name: (sum(values) / len(values))
            for name, values in self.step_times.items()
            if values
        }

    def reset(self) -> None:
        """Đặt lại toàn bộ thống kê FPS và thời gian bước."""
        self.frame_times.clear()
        self.step_times.clear()
        self._frame_start = None


def save_snapshot(
    frame_bgr: np.ndarray,
    output_dir: str | Path = "outputs",
    prefix: str = "snapshot",
) -> Path:
    """
    Lưu ảnh kết quả vào thư mục outputs/ kèm mốc thời gian đến mili-giây.
    Trả về đường dẫn Path của tệp ảnh vừa lưu.
    """
    out_folder = Path(output_dir)
    out_folder.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    file_path = out_folder / f"{prefix}_{timestamp}.png"
    cv2.imwrite(str(file_path), frame_bgr)
    return file_path
