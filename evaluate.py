"""
Script thực nghiệm & đánh giá hệ thống (Phần 4 — Bảng 4.1 và Bảng 4.2).

Chức năng chính:
1. Tự tạo video mẫu (assets/sample_test.mp4) kèm tập mặt nạ chuẩn Ground Truth
   (outputs/sample_gt/) nếu người dùng chưa tự quay video.
2. TC-01: Đo độ chính xác tách vùng bằng chỉ số IoU:
          IoU = |M_pred ∩ M_gt| / |M_pred ∪ M_gt|
          so sánh trực tiếp nhánh Cổ điển (MOG2 + màu da) với nhánh MediaPipe.
3. TC-02: Đo độ dao động biên liên khung hình:
          ΔM_t = mean(|M_t - M_(t-1)|)
          khi Tắt và khi Bật chuỗi tinh chỉnh (Opening -> Closing -> Gaussian -> EMA).
4. TC-05: Đo FPS trung bình và thời gian từng module (ms/khung hình) cho đúng 5 cấu hình
          trong Bảng 4.2 ở 640x480 (>= 25 FPS) và 1280x720 (>= 18 FPS).
5. In bảng kết quả đẹp ra terminal và xuất file outputs/benchmark_results.csv, .md.

Cách chạy nhanh:
    python evaluate.py
    python evaluate.py --video duong_dan_video.mp4 --gt-dir thu_muc_gt/
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from src import (
    FPSCounter,
    MaskSegmenter,
    RESOLUTIONS,
    VideoSource,
    apply_effect,
    get_sticker_preset,
)


APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
DEFAULT_VIDEO_PATH = ASSETS_DIR / "sample_test.mp4"
DEFAULT_TC02_VIDEO_PATH = ASSETS_DIR / "sample_tc02_stationary.mp4"
DEFAULT_OUTPUT_DIR = APP_DIR / "outputs"
DEFAULT_GT_DIR = DEFAULT_OUTPUT_DIR / "sample_gt"


def collect_hardware_info() -> dict[str, str]:
    """Thu thập thông số phần cứng & môi trường thực thi (CPU, RAM, OS, Python, OpenCV, MediaPipe)."""
    cpu_name = platform.processor() or platform.machine() or "Unknown CPU"
    if sys.platform.startswith("win"):
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val:
                    cpu_name = str(val).strip()
        except Exception:
            pass

    elif sys.platform == "darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2
            ).strip()
            if brand:
                cpu_name = brand
        except Exception:
            pass

    ram_str = "N/A"
    if sys.platform.startswith("win"):
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_gb = stat.ullTotalPhys / (1024 ** 3)
                ram_str = f"{ram_gb:.1f} GB"
        except Exception:
            pass
    elif sys.platform == "darwin":
        try:
            mem_bytes = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            )
            ram_str = f"{mem_bytes / (1024 ** 3):.1f} GB"
        except Exception:
            pass
    elif hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            ram_str = f"{(pages * page_size) / (1024 ** 3):.1f} GB"
        except Exception:
            pass

    return {
        "cpu": f"{cpu_name} ({os.cpu_count() or '?'} luồng logic)",
        "ram": ram_str,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "mediapipe": getattr(mp, "__version__", "unknown"),
    }


# =====================================================================
# 1. TẠO VIDEO MẪU & MẶT NẠ CHUẨN (GROUND TRUTH) ĐỂ CHẠY THỰC NGHIỆM NGAY
# =====================================================================

def _draw_synthetic_person(
    bg_bgr: np.ndarray,
    center_x: int,
    center_y: int,
    tilt_deg: float = 0.0,
    noise_rng: np.random.Generator | None = None,
    noise_sigma: float = 4.0,
    brightness_scale: float = 1.0,
    person_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vẽ 1 nhân vật bán thân đơn giản trên nền phòng để tạo khung hình thử nghiệm
    và mặt nạ chuẩn Ground Truth chính xác từng điểm ảnh.
    Trả về (frame_bgr, gt_mask_u8 với 0=nền, 255=người).
    """
    h, w = bg_bgr.shape[:2]
    person_layer = np.zeros((h, w, 3), dtype=np.uint8)
    gt_mask = np.zeros((h, w), dtype=np.uint8)

    # Tọa độ đầu và thân tính theo tâm (center_x, center_y)
    head_cx, head_cy = center_x, center_y - 45
    torso_cx, torso_cy = center_x, center_y + 265

    # Thân áo và vai kéo kín xuống mép dưới khung hình (màu xanh navy)
    cv2.ellipse(person_layer, (torso_cx, torso_cy), (160, 210), 0, 180, 360, (95, 65, 50), -1)
    cv2.ellipse(gt_mask, (torso_cx, torso_cy), (160, 210), 0, 180, 360, 255, -1)

    # Cổ áo sáng nhỏ ở giữa
    cv2.ellipse(person_layer, (torso_cx, torso_cy - 190), (34, 22), 0, 0, 180, (225, 225, 230), -1)

    # Cổ (màu da tự nhiên trong BGR: B=148, G=178, R=222)
    cv2.rectangle(person_layer, (head_cx - 24, head_cy + 55), (head_cx + 24, head_cy + 125), (145, 174, 218), -1)
    cv2.rectangle(gt_mask, (head_cx - 24, head_cy + 55), (head_cx + 24, head_cy + 125), 255, -1)

    # Tai hai bên
    cv2.ellipse(person_layer, (head_cx - 62, head_cy + 2), (10, 18), 0, 0, 360, (145, 175, 220), -1)
    cv2.ellipse(person_layer, (head_cx + 62, head_cy + 2), (10, 18), 0, 0, 360, (145, 175, 220), -1)
    cv2.ellipse(gt_mask, (head_cx - 62, head_cy + 2), (10, 18), 0, 0, 360, 255, -1)
    cv2.ellipse(gt_mask, (head_cx + 62, head_cy + 2), (10, 18), 0, 0, 360, 255, -1)

    # Khuôn mặt (hình bầu dục màu da)
    cv2.ellipse(person_layer, (head_cx, head_cy), (64, 80), 0, 0, 360, (152, 182, 226), -1)
    cv2.ellipse(gt_mask, (head_cx, head_cy), (64, 80), 0, 0, 360, 255, -1)

    # Mái tóc phía trên đầu
    cv2.ellipse(person_layer, (head_cx, head_cy - 28), (67, 58), 0, 180, 360, (36, 30, 28), -1)
    cv2.ellipse(gt_mask, (head_cx, head_cy - 28), (67, 58), 0, 180, 360, 255, -1)

    # Lông mày, mắt, mũi và miệng để MediaPipe FaceLandmarker nhận diện rõ 2 mắt & mũi
    eye_y = head_cy - 10
    cv2.line(person_layer, (head_cx - 38, eye_y - 14), (head_cx - 12, eye_y - 16), (45, 38, 35), 3)
    cv2.line(person_layer, (head_cx + 12, eye_y - 16), (head_cx + 38, eye_y - 14), (45, 38, 35), 3)

    for ex in (head_cx - 25, head_cx + 25):
        cv2.ellipse(person_layer, (ex, eye_y), (10, 6), 0, 0, 360, (242, 242, 245), -1)
        cv2.circle(person_layer, (ex, eye_y), 4, (35, 30, 28), -1)

    # Sống mũi nhẹ và miệng cười
    cv2.line(person_layer, (head_cx, eye_y + 4), (head_cx - 2, head_cy + 16), (125, 152, 195), 2)
    cv2.ellipse(person_layer, (head_cx, head_cy + 36), (20, 9), 0, 0, 180, (95, 95, 168), 3)

    # Xoay / co giãn nhân vật quanh cổ để mô phỏng nghiêng đầu hoặc thay đổi khoảng cách camera
    if abs(tilt_deg) > 0.01 or abs(person_scale - 1.0) > 0.01:
        pivot = (float(center_x), float(center_y + 80))
        rot_mat = cv2.getRotationMatrix2D(pivot, tilt_deg, float(person_scale))
        person_layer = cv2.warpAffine(person_layer, rot_mat, (w, h), flags=cv2.INTER_LINEAR)
        gt_mask = cv2.warpAffine(gt_mask, rot_mat, (w, h), flags=cv2.INTER_NEAREST)

    # Ghép nhân vật lên ảnh nền phòng theo đúng mặt nạ Ground Truth
    frame = bg_bgr.copy()
    fg_pixels = gt_mask > 127
    frame[fg_pixels] = person_layer[fg_pixels]

    # Biến thiên độ sáng nhẹ (mô phỏng đèn phòng / tự động cân bằng phơi sáng webcam)
    if abs(brightness_scale - 1.0) > 1e-4:
        frame = np.clip(frame.astype(np.float32) * float(brightness_scale), 0, 255).astype(np.uint8)

    # Thêm nhiễu cảm biến webcam để kiểm chứng bộ lọc ổn định biên EMA
    if noise_rng is not None and noise_sigma > 0.0:
        noise = noise_rng.normal(0.0, float(noise_sigma), frame.shape).astype(np.float32)
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return frame, gt_mask


def _make_demo_room_bg(width: int, height: int) -> np.ndarray:
    """
    Vẽ nền phòng làm việc sắc nét (cửa sổ, kệ sách, đồng hồ, mặt bàn) để khi thử
    Xóa phông (bg_blur) hoặc Hoạt hình (bg_cartoon) thấy rõ sự khác biệt trên khung 2x2.
    """
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    # Tường sáng nhẹ tông xám-xanh mát (tránh trùng màu da quá nhiều nhưng vẫn có đồ gỗ)
    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, np.newaxis]
    bg[:, :, 0] = np.clip(230 - 25 * y_grad, 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(226 - 22 * y_grad, 0, 255).astype(np.uint8)
    bg[:, :, 2] = np.clip(218 - 18 * y_grad, 0, 255).astype(np.uint8)

    # Cửa sổ bên trái với khung sắc nét và bầu trời xanh ngoài cửa
    win_x1, win_y1 = int(width * 0.05), int(height * 0.10)
    win_x2, win_y2 = int(width * 0.30), int(height * 0.58)
    cv2.rectangle(bg, (win_x1, win_y1), (win_x2, win_y2), (240, 205, 165), -1)
    cv2.rectangle(bg, (win_x1, win_y1), (win_x2, win_y2), (110, 115, 125), 5)
    cv2.line(bg, ((win_x1 + win_x2) // 2, win_y1), ((win_x1 + win_x2) // 2, win_y2), (110, 115, 125), 4)
    cv2.line(bg, (win_x1, (win_y1 + win_y2) // 2), (win_x2, (win_y1 + win_y2) // 2), (110, 115, 125), 4)

    # Kệ sách bên phải với nhiều sách nhiều màu sắc (chi tiết biên rõ cho bài test xóa phông)
    sh_x1, sh_y1 = int(width * 0.68), int(height * 0.14)
    sh_x2, sh_y2 = int(width * 0.95), int(height * 0.72)
    cv2.rectangle(bg, (sh_x1, sh_y1), (sh_x2, sh_y2), (185, 192, 200), -1)
    cv2.rectangle(bg, (sh_x1, sh_y1), (sh_x2, sh_y2), (85, 105, 130), 6)
    shelf_colors = [(70, 95, 195), (65, 145, 75), (175, 110, 55), (55, 155, 195), (140, 80, 145)]
    for row in range(3):
        ry = sh_y1 + int((sh_y2 - sh_y1) * (row + 1) / 3)
        cv2.line(bg, (sh_x1, ry), (sh_x2, ry), (85, 105, 130), 5)
        bx = sh_x1 + 10
        for b_idx in range(6):
            bw = 14 + ((b_idx + row) % 3) * 4
            bh = 44 + ((b_idx * 2 + row) % 3) * 10
            if bx + bw < sh_x2 - 8:
                color = shelf_colors[(b_idx + row) % len(shelf_colors)]
                cv2.rectangle(bg, (bx, ry - bh), (bx + bw, ry - 3), color, -1)
                cv2.rectangle(bg, (bx, ry - bh), (bx + bw, ry - 3), (50, 50, 55), 1)
            bx += bw + 4

    # Đồng hồ treo tường nhỏ ở góc trên giữa-trái
    clk_c = (int(width * 0.42), int(height * 0.16))
    cv2.circle(bg, clk_c, 24, (248, 248, 250), -1)
    cv2.circle(bg, clk_c, 24, (75, 80, 90), 3)
    cv2.line(bg, clk_c, (clk_c[0], clk_c[1] - 14), (45, 45, 50), 2)
    cv2.line(bg, clk_c, (clk_c[0] + 11, clk_c[1] + 5), (45, 45, 50), 2)

    # Mặt bàn gỗ phía dưới (tạo thử thách thực tế cho nhánh màu da cổ điển)
    desk_y = int(height * 0.80)
    cv2.rectangle(bg, (0, desk_y), (width, height), (115, 142, 178), -1)
    cv2.line(bg, (0, desk_y), (width, desk_y), (85, 108, 138), 3)

    return bg


def create_sample_video(
    video_path: str | Path = DEFAULT_VIDEO_PATH,
    gt_dir: str | Path | None = DEFAULT_GT_DIR,
    num_frames: int = 50,
    size: tuple[int, int] = (640, 480),
    fps: float = 30.0,
) -> tuple[Path, list[int]]:
    """
    Tạo 1 đoạn video mẫu ngắn (mặc định 50 khung hình 640x480) có người di chuyển & nghiêng đầu nhẹ,
    đồng thời xuất 20 mặt nạ chuẩn Ground Truth (nếu truyền gt_dir) để chạy thực nghiệm TC-01..TC-05.
    """
    video_file = Path(video_path)
    video_file.parent.mkdir(parents=True, exist_ok=True)

    w, h = size
    # Dùng nền phòng sắc nét có nhiều chi tiết để thấy rõ hiệu ứng xóa phông & hoạt hình
    bg = _make_demo_room_bg(w, h)

    # Chọn 20 chỉ số khung hình đại diện (từ khung 6 trở đi để MOG2 kịp ổn định nền)
    gt_indices: list[int] = []
    gt_folder: Path | None = None
    if gt_dir is not None:
        gt_folder = Path(gt_dir)
        gt_folder.mkdir(parents=True, exist_ok=True)
        for old_png in gt_folder.glob("frame_*.png"):
            old_png.unlink()
        start_idx = min(6, max(0, num_frames - 20))
        gt_indices = sorted(
            {int(round(v)) for v in np.linspace(start_idx, num_frames - 1, min(20, num_frames))}
        )
    gt_index_set = set(gt_indices)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_file), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Không thể khởi tạo VideoWriter để ghi: {video_file}")

    rng = np.random.default_rng(42)
    try:
        for i in range(num_frames):
            t = i / max(1, num_frames - 1)
            # Nhân vật dịch chuyển ngang mượt mà và nghiêng đầu nhẹ ±6 độ
            dx = int(round(math.sin(2.0 * math.pi * t) * 34))
            dy = int(round(math.cos(2.0 * math.pi * t) * 6))
            tilt = math.sin(2.0 * math.pi * t) * 6.0

            frame, gt_mask = _draw_synthetic_person(
                bg,
                center_x=(w // 2) + dx,
                center_y=(h // 2) + dy,
                tilt_deg=tilt,
                noise_rng=rng,
            )
            writer.write(frame)

            if gt_folder is not None and i in gt_index_set:
                cv2.imwrite(str(gt_folder / f"frame_{i:04d}.png"), gt_mask)
    finally:
        writer.release()

    return video_file, gt_indices


def create_stationary_tc02_video(
    video_path: str | Path = DEFAULT_TC02_VIDEO_PATH,
    num_frames: int = 50,
    size: tuple[int, int] = (640, 480),
    fps: float = 30.0,
) -> Path:
    """
    Tạo đoạn video mẫu ĐỨNG YÊN dành riêng cho TC-02 (ổn định biên liên khung hình ΔM_t):
    - Chủ thể giữ nguyên vị trí tâm khung hình (không dịch chuyển ngang) để ΔM_t cô lập đúng
      nhiễu rung biên thay vì trộn lẫn chuyển động thân người.
    - Bổ sung nhiễu cảm biến webcam (Gaussian noise) và dao động độ sáng đèn phòng nhẹ
      giống điều kiện quay webcam thực tế trong nhà.
    """
    video_file = Path(video_path)
    video_file.parent.mkdir(parents=True, exist_ok=True)

    w, h = size
    bg = _make_demo_room_bg(w, h)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_file), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Không thể khởi tạo VideoWriter để ghi: {video_file}")

    rng = np.random.default_rng(2026)
    try:
        for i in range(num_frames):
            # Giữ nguyên vị trí chủ thể (đứng yên); chỉ thay đổi nhiễu cảm biến & phơi sáng đèn nhẹ
            flicker = 1.0 + 0.045 * math.sin(2.0 * math.pi * i / 5.0) + float(rng.normal(0.0, 0.018))
            frame, _ = _draw_synthetic_person(
                bg,
                center_x=w // 2,
                center_y=h // 2,
                tilt_deg=0.0,
                noise_rng=rng,
                noise_sigma=12.0,
                brightness_scale=flicker,
            )
            writer.write(frame)
    finally:
        writer.release()

    return video_file


# =====================================================================
# 2. CÁC HÀM ĐO CHỈ SỐ THỰC NGHIỆM (IoU, ΔM_t, FPS & THỜI GIAN MODULE)
# =====================================================================

def compute_iou(pred_mask: np.ndarray, gt_mask_u8: np.ndarray, threshold: float = 0.5) -> float:
    """
    Tính chỉ số giao trên hợp IoU (Intersection over Union) giữa mặt nạ dự đoán và mặt nạ chuẩn:
        IoU = |M_pred ∩ M_gt| / |M_pred ∪ M_gt|
    """
    pred_bin = pred_mask >= threshold
    gt_bin = gt_mask_u8 >= 128

    intersection = int(np.logical_and(pred_bin, gt_bin).sum())
    union = int(np.logical_or(pred_bin, gt_bin).sum())
    if union == 0:
        return 1.0
    return intersection / float(union)


def compute_mask_jitter(masks: list[np.ndarray]) -> float:
    """
    Tính độ dao động biên liên khung hình trung bình:
        ΔM_t = mean(|M_t - M_(t-1)|)
    Giá trị càng nhỏ nghĩa là biên mặt nạ càng ổn định, ít nhấp nháy giữa các khung hình.
    """
    if len(masks) < 2:
        return 0.0
    diffs = [
        float(np.mean(np.abs(masks[i].astype(np.float32) - masks[i - 1].astype(np.float32))))
        for i in range(1, len(masks))
    ]
    return sum(diffs) / len(diffs)


def load_ground_truth_masks(gt_dir: Path, total_frames: int) -> dict[int, np.ndarray]:
    """
    Đọc tập mặt nạ chuẩn (.png) từ thư mục gt_dir.
    - Nếu tên file chứa số khung hình (ví dụ frame_0010.png hoặc 10.png), gắn đúng chỉ số đó.
    - Nếu không có số rõ ràng, phân bổ đều theo thứ tự tên tệp.
    """
    png_files = sorted(gt_dir.glob("*.png"))
    if not png_files:
        return {}

    gt_map: dict[int, np.ndarray] = {}
    fallback_files: list[Path] = []

    for path in png_files:
        match = re.search(r"(\d+)", path.stem)
        if match:
            idx = int(match.group(1))
            # Chỉ nạp mặt nạ đánh số nằm trong phạm vi khung hình đã đọc;
            # KHÔNG đẩy mặt nạ đánh số vượt phạm vi sang fallback (tránh gán nhầm vào frame 0).
            if 0 <= idx < total_frames:
                mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    gt_map[idx] = mask
            continue
        fallback_files.append(path)

    if not gt_map and fallback_files:
        indices = np.linspace(0, max(0, total_frames - 1), len(fallback_files))
        for idx_f, path in zip(indices, fallback_files):
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                gt_map[int(round(idx_f))] = mask

    return gt_map


def get_max_gt_frame_index(gt_dir: Path | None) -> int | None:
    """Tìm chỉ số khung hình lớn nhất trong tên tệp mặt nạ chuẩn (.png) có đánh số."""
    if gt_dir is None or not gt_dir.exists():
        return None
    indices: list[int] = []
    for path in gt_dir.glob("*.png"):
        match = re.search(r"(\d+)", path.stem)
        if match:
            indices.append(int(match.group(1)))
    return max(indices) if indices else None


def read_video_frames(
    video_path: Path,
    max_frames: int,
    size: tuple[int, int],
    loop_video: bool = False,
) -> list[np.ndarray]:
    """Đọc tối đa max_frames khung hình từ tệp video ở kích thước size (mặc định KHÔNG lặp vòng)."""
    frames: list[np.ndarray] = []
    source = VideoSource(source=video_path, size=size, mirror=False, enable_clahe=False, loop_video=loop_video)
    if not source.open():
        raise FileNotFoundError(f"Không mở được video kiểm thử: {video_path}")
    try:
        for _ in range(max_frames):
            ok, frame = source.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    finally:
        source.release()
    return frames


def evaluate_tc01_iou(
    frames: list[np.ndarray],
    gt_masks: dict[int, np.ndarray],
) -> list[dict]:
    """
    TC-01: So sánh độ chính xác tách vùng người (IoU) giữa nhánh Cổ điển và MediaPipe
    trên cùng tập khung hình có mặt nạ chuẩn Ground Truth.
    """
    results = []
    if not gt_masks:
        return results

    for method in ("classical", "mediapipe"):
        segmenter = MaskSegmenter(infer_width=320)
        raw_ious: list[float] = []
        refined_ious: list[float] = []
        try:
            for idx, frame in enumerate(frames):
                raw_mask, refined_mask, _ = segmenter.segment(
                    frame,
                    roi="person",
                    method=method,
                    refine=True,
                    ema_alpha=0.6,
                    source_id=f"tc01_{method}",
                )
                if idx in gt_masks:
                    gt = gt_masks[idx]
                    h, w = frame.shape[:2]
                    if gt.shape[:2] != (h, w):
                        gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
                    raw_ious.append(compute_iou(raw_mask, gt))
                    refined_ious.append(compute_iou(refined_mask, gt))
        finally:
            segmenter.close()

        results.append(
            {
                "method": "Cổ điển (MOG2 + HSV/YCrCb)" if method == "classical" else "MediaPipe (Selfie Seg)",
                "method_code": method,
                "num_gt": len(raw_ious),
                "iou_raw": sum(raw_ious) / max(1, len(raw_ious)),
                "iou_refined": sum(refined_ious) / max(1, len(refined_ious)),
            }
        )
    return results


def evaluate_tc02_stability(
    frames: list[np.ndarray],
    warmup: int = 5,
    ema_alpha: float = 0.6,
) -> list[dict]:
    """
    TC-02: Đo độ dao động biên liên khung hình ΔM_t = mean(|M_t - M_(t-1)|)
    trên chuỗi chủ thể đứng yên khi Tắt tinh chỉnh (refine=False) so với khi Bật (refine=True).
    """
    results = []
    start_idx = min(warmup, max(0, len(frames) - 3))
    alpha = float(np.clip(ema_alpha, 0.05, 1.0))

    for method in ("classical", "mediapipe"):
        masks_off: list[np.ndarray] = []
        masks_on: list[np.ndarray] = []

        # Lượt 1: Tắt chuỗi tinh chỉnh (chỉ lấy mặt nạ thô)
        seg_off = MaskSegmenter(infer_width=320)
        try:
            for i, frame in enumerate(frames):
                raw_m, _, _ = seg_off.segment(
                    frame, roi="background", method=method, refine=False, source_id=f"tc02_off_{method}"
                )
                if i >= start_idx:
                    masks_off.append(raw_m)
        finally:
            seg_off.close()

        # Lượt 2: Bật đầy đủ chuỗi tinh chỉnh (Opening -> Closing -> Gaussian -> EMA)
        seg_on = MaskSegmenter(infer_width=320)
        try:
            for i, frame in enumerate(frames):
                _, ref_m, _ = seg_on.segment(
                    frame,
                    roi="background",
                    method=method,
                    refine=True,
                    ema_alpha=alpha,
                    source_id=f"tc02_on_{method}",
                )
                if i >= start_idx:
                    masks_on.append(ref_m)
        finally:
            seg_on.close()

        delta_off = compute_mask_jitter(masks_off)
        delta_on = compute_mask_jitter(masks_on)
        reduction_pct = ((delta_off - delta_on) / delta_off * 100.0) if delta_off > 1e-9 else 0.0

        results.append(
            {
                "method": "Cổ điển" if method == "classical" else "MediaPipe",
                "method_code": method,
                "ema_alpha": alpha,
                "delta_off": delta_off,
                "delta_on": delta_on,
                "reduction_pct": reduction_pct,
            }
        )
    return results


def evaluate_tc05_table42(
    video_path: Path,
    num_frames: int = 45,
    ema_alpha: float = 0.6,
) -> list[dict]:
    """
    TC-05: Đo FPS trung bình và thời gian từng module (ms/khung hình) cho đúng 5 nhóm cấu hình
    trong Bảng 4.2 của đề cương ở 640x480 (>= 25 FPS) và 1280x720 (>= 18 FPS).
    """
    # Nạp sẵn ảnh nền và nhãn dán mẫu để đo các hiệu ứng phủ ảnh
    bg_path = ASSETS_DIR / "bg_office.jpg"
    bg_img = cv2.imread(str(bg_path), cv2.IMREAD_COLOR) if bg_path.exists() else None
    sticker_path = ASSETS_DIR / "glasses.png"
    sticker_img = cv2.imread(str(sticker_path), cv2.IMREAD_UNCHANGED) if sticker_path.exists() else None
    sticker_scale, sticker_offset_y = get_sticker_preset(sticker_path)

    # Danh sách đúng 5 cấu hình theo Bảng 4.2 (tách rõ Tắt / Bật cho 2 dòng đầu để có đủ số liệu)
    configs = [
        ("Xóa phông nền", "640x480", "classical", "background", "bg_blur", False, 25.0),
        ("Xóa phông nền", "640x480", "classical", "background", "bg_blur", True, 25.0),
        ("Xóa phông nền", "640x480", "mediapipe", "background", "bg_blur", False, 25.0),
        ("Xóa phông nền", "640x480", "mediapipe", "background", "bg_blur", True, 25.0),
        ("Xóa phông nền", "1280x720", "mediapipe", "background", "bg_blur", True, 18.0),
        ("Hiệu ứng vùng người (Sketch)", "640x480", "mediapipe", "person", "person_sketch", True, 25.0),
        ("Gắn nhãn dán mặt (Affine 2D)", "640x480", "mediapipe", "face", "face_sticker", True, 25.0),
    ]

    rows = []
    for label, res_key, method, roi, effect_name, refine, target_fps in configs:
        size = RESOLUTIONS[res_key]
        source = VideoSource(source=video_path, size=size, mirror=False, enable_clahe=False, loop_video=True)
        segmenter = MaskSegmenter(infer_width=320)
        fps_counter = FPSCounter(window_size=num_frames)
        masks_for_jitter: list[np.ndarray] = []

        if not source.open():
            raise FileNotFoundError(f"Không mở được video: {video_path}")

        try:
            # Chạy 3 khung hình khởi động (warm-up) để tải mô hình trước khi tính thời gian thực
            for _ in range(3):
                ok, warm_frame = source.read()
                if ok and warm_frame is not None:
                    _, warm_mask, warm_fp = segmenter.segment(
                        warm_frame,
                        roi=roi,
                        method=method,
                        refine=refine,
                        ema_alpha=ema_alpha,
                        source_id="warmup",
                    )
                    apply_effect(
                        warm_frame,
                        warm_mask,
                        effect_name,
                        intensity=0.7,
                        face_points=warm_fp,
                        bg_image=bg_img,
                        sticker_image=sticker_img,
                        sticker_scale=sticker_scale,
                        sticker_offset_y=sticker_offset_y,
                    )

            # Đo thực tế trên num_frames khung hình liên tiếp
            for _ in range(num_frames):
                fps_counter.start_frame()

                t0 = time.perf_counter()
                ok, frame = source.read()
                if not ok or frame is None:
                    break
                t1 = time.perf_counter()

                raw_mask, refined_mask, face_points = segmenter.segment(
                    frame,
                    roi=roi,
                    method=method,
                    refine=refine,
                    ema_alpha=ema_alpha,
                    source_id=f"{res_key}_{method}_{roi}_{refine}",
                )
                active_mask = refined_mask if refine else raw_mask
                masks_for_jitter.append(active_mask)
                t2 = time.perf_counter()

                _ = apply_effect(
                    frame,
                    active_mask,
                    effect_name,
                    intensity=0.7,
                    face_points=face_points,
                    bg_image=bg_img,
                    sticker_image=sticker_img,
                    sticker_scale=sticker_scale,
                    sticker_offset_y=sticker_offset_y,
                )
                t3 = time.perf_counter()

                fps_counter.end_frame(
                    {
                        "capture_ms": (t1 - t0) * 1000.0,
                        "segment_ms": (t2 - t1) * 1000.0,
                        "effect_ms": (t3 - t2) * 1000.0,
                        "total_ms": (t3 - t0) * 1000.0,
                    }
                )
        finally:
            source.release()
            segmenter.close()

        avg_fps = fps_counter.get_fps()
        step_avgs = fps_counter.get_step_averages()
        jitter = compute_mask_jitter(masks_for_jitter)
        passed = avg_fps >= target_fps

        note = (
            f"α={ema_alpha:.2f}, ΔM_t={jitter:.4f}; biên mượt & ổn định"
            if refine
            else f"ΔM_t={jitter:.4f}; biên thô dễ rung hơn"
        )
        rows.append(
            {
                "config": label,
                "resolution": res_key.replace("x", "×"),
                "method": "Cổ điển" if method == "classical" else "MediaPipe",
                "method_code": method,
                "refine": "Bật" if refine else "Tắt",
                "ema_alpha": ema_alpha if refine else None,
                "fps": avg_fps,
                "target_fps": target_fps,
                "passed": passed,
                "capture_ms": step_avgs.get("capture_ms", 0.0),
                "segment_ms": step_avgs.get("segment_ms", 0.0),
                "effect_ms": step_avgs.get("effect_ms", 0.0),
                "total_ms": step_avgs.get("total_ms", 0.0),
                "delta_m": jitter,
                "note": note,
            }
        )

    return rows


# =====================================================================
# 3. IN KẾT QUẢ RA TERMINAL & LƯU FILE CSV / MARKDOWN
# =====================================================================

def print_and_save_reports(
    tc01_rows: list[dict],
    tc02_rows: list[dict],
    tc05_rows: list[dict],
    output_dir: Path,
    video_path: Path,
    tc02_video_path: Path | None = None,
    ema_alpha: float = 0.6,
    hw_info: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    """In bảng kết quả gọn đẹp ra terminal và xuất 2 file benchmark_results.csv, .md."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "benchmark_results.csv"
    md_path = output_dir / "benchmark_results.md"
    hw = hw_info if hw_info is not None else collect_hardware_info()
    tc02_src = tc02_video_path if tc02_video_path is not None else video_path
    tc02_by_method = {r.get("method_code", ""): r for r in tc02_rows}

    print("\n" + "=" * 92)
    print("KẾT QUẢ THỰC NGHIỆM HỆ THỐNG XỬ LÝ ẢNH SỐ (PHẦN 4 — BẢNG 4.1 & 4.2)")
    print(f"Nguồn video TC-01 / TC-05: {video_path}")
    print(f"Nguồn video TC-02 (đứng yên): {tc02_src} (EMA α={ema_alpha:.2f})")
    print(f"Cấu hình máy: CPU={hw['cpu']} | RAM={hw['ram']} | OS={hw['os']}")
    print(f"Môi trường:   Python {hw['python']} | OpenCV {hw['opencv']} | MediaPipe {hw['mediapipe']}")
    print("=" * 92)

    # --- Bảng 1: TC-01 IoU ---
    print("\n[TC-01] SO SÁNH ĐỘ CHÍNH XÁC TÁCH VÙNG NGƯỜI (IoU = |M_pred ∩ M_gt| / |M_pred ∪ M_gt|)")
    if tc01_rows:
        print(f"{'Phương pháp tách vùng':<30} | {'Số khung GT':>11} | {'IoU (Thô)':>10} | {'IoU (Tinh chỉnh)':>16}")
        print("-" * 78)
        for r in tc01_rows:
            print(
                f"{r['method']:<30} | {r['num_gt']:>11d} | {r['iou_raw']:>10.4f} | {r['iou_refined']:>16.4f}"
            )
    else:
        print("  (Bỏ qua TC-01 vì chưa cung cấp thư mục mặt nạ chuẩn --gt-dir)")

    # --- Bảng 2: TC-02 Ổn định biên ΔM_t ---
    print(f"\n[TC-02] ĐỘ DAO ĐỘNG BIÊN LIÊN KHUNG HÌNH ΔM_t = mean(|M_t - M_(t-1)|) — CHUỖI ĐỨNG YÊN")
    print(f"{'Phương pháp':<16} | {'EMA α':>6} | {'ΔM_t (Tắt)':>12} | {'ΔM_t (Bật)':>12} | {'Mức giảm dao động':>18}")
    print("-" * 77)
    for r in tc02_rows:
        r_alpha = float(r.get("ema_alpha", ema_alpha))
        print(
            f"{r['method']:<16} | {r_alpha:>6.2f} | {r['delta_off']:>12.5f} | {r['delta_on']:>12.5f} | {r['reduction_pct']:>16.1f}%"
        )

    # --- Bảng 3: TC-05 Bảng 4.2 FPS & Thời gian từng module ---
    print("\n[TC-05 / BẢNG 4.2] HIỆU NĂNG CPU (FPS TRUNG BÌNH & THỜI GIAN TỪNG MODULE)")
    header = (
        f"{'Cấu hình thử nghiệm':<30} | {'Độ p.giải':<9} | {'Tách vùng':<9} | {'Tinh chỉnh':<10} | "
        f"{'FPS TB':>7} | {'Thu(ms)':>7} | {'Tách(ms)':>8} | {'H.ứng(ms)':>9} | {'Chỉ tiêu':<8}"
    )
    print(header)
    print("-" * len(header))
    for r in tc05_rows:
        status = "ĐẠT" if r["passed"] else "CHƯA ĐẠT"
        print(
            f"{r['config']:<30} | {r['resolution']:<9} | {r['method']:<9} | {r['refine']:<10} | "
            f"{r['fps']:>7.1f} | {r['capture_ms']:>7.2f} | {r['segment_ms']:>8.2f} | "
            f"{r['effect_ms']:>9.2f} | {status:<8}"
        )

    # Lưu CSV (utf-8-sig để mở trực tiếp trên Excel không lỗi dấu tiếng Việt)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "config",
            "resolution",
            "method",
            "refine",
            "ema_alpha",
            "fps",
            "target_fps",
            "passed",
            "capture_ms",
            "segment_ms",
            "effect_ms",
            "total_ms",
            "delta_m",
            "tc02_delta_off",
            "tc02_delta_on",
            "tc02_reduction_pct",
            "note",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in tc05_rows:
            mcode = r.get("method_code", "classical" if r["method"] == "Cổ điển" else "mediapipe")
            tc02_ref = tc02_by_method.get(mcode, {})
            alpha_val = r.get("ema_alpha")
            writer.writerow(
                {
                    "config": r["config"],
                    "resolution": r["resolution"],
                    "method": r["method"],
                    "refine": r["refine"],
                    "ema_alpha": f"{alpha_val:.2f}" if alpha_val is not None else "",
                    "fps": f"{r['fps']:.2f}",
                    "target_fps": r["target_fps"],
                    "passed": r["passed"],
                    "capture_ms": f"{r['capture_ms']:.2f}",
                    "segment_ms": f"{r['segment_ms']:.2f}",
                    "effect_ms": f"{r['effect_ms']:.2f}",
                    "total_ms": f"{r['total_ms']:.2f}",
                    "delta_m": f"{r['delta_m']:.5f}",
                    "tc02_delta_off": f"{tc02_ref['delta_off']:.5f}" if "delta_off" in tc02_ref else "",
                    "tc02_delta_on": f"{tc02_ref['delta_on']:.5f}" if "delta_on" in tc02_ref else "",
                    "tc02_reduction_pct": f"{tc02_ref['reduction_pct']:.1f}%" if "reduction_pct" in tc02_ref else "",
                    "note": r["note"],
                }
            )

    # Lưu Markdown gọn đẹp để sinh viên chép trực tiếp vào báo cáo
    md_lines = [
        "# Kết quả thực nghiệm đánh giá hệ thống (Phần 4)",
        "",
        "## Cấu hình môi trường & dữ liệu thử nghiệm",
        "",
        f"- **CPU:** `{hw['cpu']}`",
        f"- **RAM:** `{hw['ram']}`",
        f"- **Hệ điều hành:** `{hw['os']}`",
        f"- **Môi trường phần mềm:** Python `{hw['python']}`, OpenCV `{hw['opencv']}`, MediaPipe `{hw['mediapipe']}`",
        f"- **Nguồn video TC-01 / TC-05:** `{video_path.name}`",
        f"- **Nguồn video TC-02 (chủ thể đứng yên):** `{tc02_src.name}` (tham số EMA $\\alpha = {ema_alpha:.2f}$)",
        "",
        "## 1. Đối chứng độ chính xác tách vùng người — IoU (TC-01)",
        "",
    ]
    if tc01_rows:
        md_lines.extend(
            [
                "| Phương pháp tách vùng | Số khung GT | IoU (Mặt nạ thô) | IoU (Sau tinh chỉnh) |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for r in tc01_rows:
            md_lines.append(
                f"| {r['method']} | {r['num_gt']} | {r['iou_raw']:.4f} | {r['iou_refined']:.4f} |"
            )
    else:
        md_lines.append("_Chưa chạy TC-01 do chưa cung cấp thư mục Ground Truth (`--gt-dir`)._")

    md_lines.extend(
        [
            "",
            "## 2. Đánh giá ổn định biên liên khung hình trên chủ thể đứng yên — ΔM_t (TC-02)",
            "",
            "| Phương pháp | Tham số EMA (α) | ΔM_t (Tắt tinh chỉnh) | ΔM_t (Bật tinh chỉnh) | Mức giảm dao động |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in tc02_rows:
        r_alpha = float(r.get("ema_alpha", ema_alpha))
        md_lines.append(
            f"| {r['method']} | {r_alpha:.2f} | {r['delta_off']:.5f} | {r['delta_on']:.5f} | {r['reduction_pct']:.1f}% |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Hiệu năng CPU và thời gian từng module — Bảng 4.2 (TC-05)",
            "",
            "| Cấu hình thử nghiệm | Độ phân giải | Tách vùng | Tinh chỉnh | FPS TB | Thu (ms) | Tách (ms) | Hiệu ứng (ms) | Đạt chỉ tiêu | Nhận xét biên / ổn định |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for r in tc05_rows:
        status = f"Đạt (≥{int(r['target_fps'])})" if r["passed"] else f"Chưa đạt (<{int(r['target_fps'])})"
        md_lines.append(
            f"| {r['config']} | {r['resolution']} | {r['method']} | {r['refine']} | "
            f"{r['fps']:.1f} | {r['capture_ms']:.2f} | {r['segment_ms']:.2f} | "
            f"{r['effect_ms']:.2f} | {status} | {r['note']} |"
        )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\nĐã lưu bảng kết quả:")
    print(f"  - CSV:      {csv_path}")
    print(f"  - Markdown: {md_path}")
    return csv_path, md_path


# =====================================================================
# 4. ĐIỂM VÀO CHƯƠNG TRÌNH (CLI)
# =====================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Script thực nghiệm đánh giá IoU, ΔM_t (đứng yên) và FPS CPU (Phần 4 — Bảng 4.1 & 4.2)."
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Đường dẫn tệp video thử nghiệm cho TC-01 & TC-05 (.mp4/.avi). Mặc định tự tạo assets/sample_test.mp4.",
    )
    parser.add_argument(
        "--tc02-video",
        type=str,
        default=None,
        help="Đường dẫn clip chủ thể ĐỨNG YÊN dành riêng cho TC-02. Mặc định tự tạo assets/sample_tc02_stationary.mp4.",
    )
    parser.add_argument(
        "--gt-dir",
        type=str,
        default=None,
        help="Thư mục chứa mặt nạ chuẩn Ground Truth (.png) ứng với video.",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.6,
        help="Hệ số làm mượt EMA α trong (0.05, 1.0] dùng cho TC-02 & TC-05 (mặc định: 0.6).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=45,
        help="Số khung hình đo cho mỗi cấu hình (mặc định: 45).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Thư mục lưu file CSV và Markdown kết quả (mặc định: outputs/).",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Tạo lại các video mẫu và mặt nạ chuẩn mẫu.",
    )
    parser.add_argument(
        "--save-evidence",
        action="store_true",
        help="Tự động xuất thêm bộ ảnh đối chứng 2x2 cho TC-01..TC-04 vào outputs/evidence/.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    ema_alpha = float(np.clip(args.ema_alpha, 0.05, 1.0))

    # 1) Nguồn video cho TC-01 & TC-05
    if args.video is None:
        video_path = DEFAULT_VIDEO_PATH
        gt_dir = Path(args.gt_dir) if args.gt_dir else (output_dir / "sample_gt")
        need_gen = args.regenerate or (not video_path.exists()) or (
            args.gt_dir is None and not any(gt_dir.glob("*.png"))
        )
        if need_gen:
            print(f"Đang tạo video mẫu ({video_path.name}) và 20 mặt nạ chuẩn Ground Truth...")
            create_sample_video(
                video_path=video_path,
                gt_dir=gt_dir if args.gt_dir is None else None,
                num_frames=max(50, args.frames),
            )
    else:
        video_path = Path(args.video)
        if not video_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp video: {video_path}")
        gt_dir = Path(args.gt_dir) if args.gt_dir else None

    # 2) Nguồn video ĐỨNG YÊN cho TC-02 (tách riêng độc lập với --video để luôn đo đúng chủ thể đứng yên)
    if args.tc02_video is not None:
        tc02_video_path = Path(args.tc02_video)
        if not tc02_video_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp video TC-02: {tc02_video_path}")
    else:
        tc02_video_path = DEFAULT_TC02_VIDEO_PATH
        if args.regenerate or not tc02_video_path.exists():
            print(f"Đang tạo video đứng yên cho TC-02 ({tc02_video_path.name})...")
            create_stationary_tc02_video(
                video_path=tc02_video_path,
                num_frames=max(50, args.frames),
            )

    # Đọc đủ số khung hình tới chỉ số mặt nạ GT lớn nhất (tối thiểu 50) và KHÔNG lặp vòng
    # để chỉ số GT luôn khớp đúng khung hình thật của clip.
    max_gt_idx = get_max_gt_frame_index(gt_dir)
    eval_frames = max(50, args.frames, (max_gt_idx + 1) if max_gt_idx is not None else 0)
    frames_480p = read_video_frames(video_path, max_frames=eval_frames, size=(640, 480), loop_video=False)
    tc02_limit = max(50, args.frames)
    tc02_frames = (
        frames_480p[:tc02_limit]
        if tc02_video_path == video_path
        else read_video_frames(tc02_video_path, max_frames=tc02_limit, size=(640, 480), loop_video=False)
    )
    gt_masks = load_ground_truth_masks(gt_dir, len(frames_480p)) if (gt_dir and gt_dir.exists()) else {}

    print("Đang chạy TC-01 (đo IoU Cổ điển vs MediaPipe)...")
    tc01_rows = evaluate_tc01_iou(frames_480p, gt_masks)

    print(f"Đang chạy TC-02 (đo độ dao động biên ΔM_t trên chuỗi đứng yên, α={ema_alpha:.2f})...")
    tc02_rows = evaluate_tc02_stability(tc02_frames, ema_alpha=ema_alpha)

    print("Đang chạy TC-05 (đo FPS & thời gian từng module cho Bảng 4.2)...")
    tc05_rows = evaluate_tc05_table42(video_path, num_frames=args.frames, ema_alpha=ema_alpha)

    print_and_save_reports(
        tc01_rows,
        tc02_rows,
        tc05_rows,
        output_dir,
        video_path,
        tc02_video_path=tc02_video_path,
        ema_alpha=ema_alpha,
    )

    if args.save_evidence:
        from generate_evidence import generate_all_evidence

        print("\nĐang tạo bộ ảnh minh chứng đối chứng 2×2 (TC-01..TC-04)...")
        generate_all_evidence(
            output_dir=output_dir / "evidence",
            tc01_video=video_path,
            gt_dir=gt_dir,
            tc02_video=tc02_video_path,
            ema_alpha=ema_alpha,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
