"""
Module 3: Xử lý hiệu ứng và phủ ảnh theo từng vùng ROI (Effects & Overlay).

Cài đặt đầy đủ 3 nhóm hiệu ứng theo Bảng 3.1 của đề cương + tham số cường độ intensity [0, 1]:
1. Vùng Khuôn mặt (face):
   - face_blur:    Làm mờ che mặt (Gaussian Blur)
   - face_mosaic:  Khảm che mặt (giảm mẫu + phóng INTER_NEAREST)
   - face_smooth:  Làm mịn da giữ biên (Bilateral Filter)
   - face_sticker: Gắn nhãn dán PNG có kênh alpha bằng biến đổi Affine 2D
2. Vùng Người (person):
   - person_gray:   Chuyển tông trắng đen nổi bật chủ thể
   - person_clahe:  Tăng tương phản cục bộ bằng CLAHE (kênh L trong LAB)
   - person_sketch: Tranh vẽ nét bằng toán tử phát hiện biên Sobel & Canny
   - person_glow:   Viền sáng bao quanh người dựa trên biên mặt nạ (Canny)
3. Vùng Hậu cảnh (background):
   - bg_blur:    Xóa phông làm mờ nền (Gaussian Blur)
   - bg_replace: Thay phông nền bằng ảnh tĩnh tùy chọn
   - bg_cartoon: Chuyển nền sang phong cách hoạt hình (Bilateral + nét biên)
"""

import math
from pathlib import Path
import cv2
import numpy as np

from .compositor import blend_with_mask, decontaminate_foreground


# Danh sách hiệu ứng theo đúng 3 vùng ROI trong Bảng 3.1
EFFECTS_BY_ROI = {
    "face": ["face_blur", "face_mosaic", "face_smooth", "face_sticker"],
    "person": ["person_gray", "person_clahe", "person_sketch", "person_glow"],
    "background": ["bg_blur", "bg_replace", "bg_cartoon"],
}

# Tên hiển thị tiếng Việt gọn gàng cho giao diện CustomTkinter
EFFECT_LABELS = {
    "face_blur": "Làm mờ che mặt (Gaussian)",
    "face_mosaic": "Khảm ô vuông che mặt (Mosaic)",
    "face_smooth": "Làm mịn da giữ biên (Bilateral)",
    "face_sticker": "Gắn nhãn dán / Kính (Affine 2D)",
    "person_gray": "Trắng đen nổi bật chủ thể",
    "person_clahe": "Tăng tương phản cục bộ (CLAHE)",
    "person_sketch": "Tranh vẽ nét chì (Sobel/Canny)",
    "person_glow": "Viền sáng quanh người (Glow)",
    "bg_blur": "Xóa phông làm mờ nền (Gaussian)",
    "bg_replace": "Thay phông nền ảnh tĩnh",
    "bg_cartoon": "Nền phong cách hoạt hình (Cartoon)",
}

# Cấu hình vị trí mặc định cho các nhãn dán có sẵn trong thư mục assets/
# (scale_factor: tỷ lệ chiều rộng nhãn dán so với khoảng cách 2 mắt,
#  offset_y_ratio: độ lệch theo trục dọc khuôn mặt; âm = dịch lên trán, dương = dịch xuống miệng)
STICKER_PRESETS = {
    "glasses.png": (2.3, 0.0),
    "cat_ears.png": (2.5, -1.15),
}


def _to_odd(value: int, minimum: int = 3) -> int:
    """Đảm bảo kích thước nhân lọc (kernel size) luôn là số nguyên lẻ >= minimum."""
    k = max(minimum, int(value))
    return k if k % 2 == 1 else k + 1


def _resize_cover(image_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """
    Co giãn ảnh nền vừa khít khung hình (target_w, target_h) theo kiểu center-crop
    để ảnh nền không bị kéo dãn méo tỷ lệ.
    """
    src_h, src_w = image_bgr.shape[:2]
    scale = max(target_w / src_w, target_h / src_h)
    new_w = max(target_w, int(round(src_w * scale)))
    new_h = max(target_h, int(round(src_h * scale)))

    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    start_x = (new_w - target_w) // 2
    start_y = (new_h - target_h) // 2
    return resized[start_y : start_y + target_h, start_x : start_x + target_w]


def _make_default_background(width: int, height: int) -> np.ndarray:
    """Tạo ảnh nền gradient xanh dịu dự phòng nếu người dùng chưa nạp ảnh nền."""
    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, np.newaxis]
    x_grad = np.linspace(0.0, 1.0, width, dtype=np.float32)[np.newaxis, :]
    b = (175 + 55 * (1.0 - y_grad) + 15 * x_grad).clip(0, 255)
    g = (130 + 60 * (1.0 - y_grad) + 20 * (1.0 - x_grad)).clip(0, 255)
    r = (65 + 45 * y_grad + 25 * x_grad).clip(0, 255)
    return np.dstack((b, g, r)).astype(np.uint8)


# =====================================================================
# NHÓM 1: HIỆU ỨNG VÙNG KHUÔN MẶT (ROI = "face")
# =====================================================================

def effect_face_blur(frame_bgr: np.ndarray, intensity: float = 0.7) -> np.ndarray:
    """Làm mờ che khuôn mặt bằng bộ lọc Gaussian (lọc thông thấp miền không gian)."""
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity <= 0.0:
        return frame_bgr.copy()

    # Nhân Gaussian lớn dần theo intensity để che kín chi tiết khuôn mặt
    h, w = frame_bgr.shape[:2]
    if w >= 960:
        # Tối ưu tốc độ cho 1280x720: làm mờ trên ảnh thu gọn 0.5x rồi phóng lại
        small = cv2.resize(frame_bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        k = _to_odd(9 + int(intensity * 26), minimum=5)
        blurred = cv2.GaussianBlur(small, (k, k), 0)
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)

    k = _to_odd(15 + int(intensity * 40), minimum=7)
    return cv2.GaussianBlur(frame_bgr, (k, k), 0)


def effect_face_mosaic(
    frame_bgr: np.ndarray,
    intensity: float = 0.7,
    face_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Tạo hiệu ứng khảm (ô vuông pixelate) che mặt:
    Giảm mẫu (downsample) xuống lưới thô rồi phóng to lại bằng nội suy lân cận gần nhất
    (cv2.INTER_NEAREST) để các ô vuông hiện rõ sắc nét.
    Khi có face_mask: tính trung bình có trọng số chỉ từ điểm ảnh trong mặt để tránh lem màu nền ở viền hàm.
    """
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity <= 0.0:
        return frame_bgr.copy()

    h, w = frame_bgr.shape[:2]
    # Kích thước mỗi ô khảm tăng theo cường độ và tỷ lệ với chiều rộng khung hình
    scale_base = max(1.0, w / 640.0)
    block_size = max(4, int((6 + intensity * 24) * scale_base))

    small_w = max(1, w // block_size)
    small_h = max(1, h // block_size)

    if face_mask is not None:
        m = face_mask.astype(np.float32, copy=False)
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        w_f = np.clip(m, 0.0, 1.0)
        weighted = frame_bgr.astype(np.float32) * w_f[:, :, np.newaxis]
        num = cv2.resize(weighted, (small_w, small_h), interpolation=cv2.INTER_AREA)
        den = cv2.resize(w_f, (small_w, small_h), interpolation=cv2.INTER_AREA)[:, :, np.newaxis]
        fallback = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        small = np.where(den > 1e-2, num / np.maximum(den, 1e-2), fallback)
        small_u8 = np.clip(small, 0, 255).astype(np.uint8)
        return cv2.resize(small_u8, (w, h), interpolation=cv2.INTER_NEAREST)

    # Bước 1: Giảm mẫu tạo giá trị trung bình từng khối ô
    small = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
    # Bước 2: Phóng to lại bằng INTER_NEAREST để giữ cạnh vuông rõ ràng
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def effect_face_smooth(frame_bgr: np.ndarray, intensity: float = 0.7) -> np.ndarray:
    """
    Làm mịn da nhẹ giữ biên bằng bộ lọc song phương (Bilateral Filter).

    Lý thuyết: Bộ lọc song phương nhân đồng thời hai trọng số Gaussian:
    - Trọng số theo khoảng cách không gian (sigmaSpace)
    - Trọng số theo độ chênh lệch cường độ màu (sigmaColor)
    Nhờ đó vùng da phẳng được làm mịn nhưng các biên sắc nét (mắt, chân mày, môi) được giữ lại.
    """
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity <= 0.0:
        return frame_bgr.copy()

    h, w = frame_bgr.shape[:2]
    sigma = 25.0 + intensity * 75.0

    # Thu gọn nhẹ khi xử lý ảnh lớn để đạt tốc độ thời gian thực trên CPU
    if w >= 640:
        small = cv2.resize(frame_bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        smooth_small = cv2.bilateralFilter(small, d=7, sigmaColor=sigma, sigmaSpace=sigma)
        smooth = cv2.resize(smooth_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        smooth = cv2.bilateralFilter(frame_bgr, d=7, sigmaColor=sigma, sigmaSpace=sigma)

    # Pha trộn với ảnh gốc theo intensity để da mịn tự nhiên, không bị giả
    alpha = 0.35 + 0.65 * intensity
    return cv2.addWeighted(smooth, alpha, frame_bgr, 1.0 - alpha, 0)


def apply_face_sticker(
    frame_bgr: np.ndarray,
    sticker_bgra: np.ndarray | None,
    face_points: dict | None,
    intensity: float = 0.7,
    scale_factor: float = 2.3,
    offset_y_ratio: float = 0.0,
) -> np.ndarray:
    """
    Gắn nhãn dán PNG có kênh trong suốt (alpha) bám theo khuôn mặt bằng biến đổi Affine 2D:
    - Co giãn kích thước nhãn dán tỷ lệ theo khoảng cách giữa hai mắt.
    - Xoay theo góc nghiêng đầu: theta = atan2(y_R - y_L, x_R - x_L).
    - Tịnh tiến đặt vào trung điểm 2 mắt (hoặc dịch lên trán / xuống mũi theo offset_y_ratio).
    - Trộn điểm ảnh theo kênh alpha (0..255) của tệp PNG.
    """
    if sticker_bgra is None or face_points is None:
        return frame_bgr.copy()

    left_eye = face_points.get("left_eye")
    right_eye = face_points.get("right_eye")
    if left_eye is None or right_eye is None:
        return frame_bgr.copy()

    # Đảm bảo left_eye luôn nằm bên trái trên khung hình (x_L <= x_R) để góc không bị ngược 180 độ
    x_l, y_l = float(left_eye[0]), float(left_eye[1])
    x_r, y_r = float(right_eye[0]), float(right_eye[1])
    if x_l > x_r:
        x_l, y_l, x_r, y_r = x_r, y_r, x_l, y_l

    dx = x_r - x_l
    dy = y_r - y_l
    eye_dist = math.hypot(dx, dy)
    if eye_dist < 5.0:
        return frame_bgr.copy()

    # Nếu ảnh nhãn dán chỉ có 3 kênh (BGR), bổ sung kênh alpha = 255 để không bị lỗi
    if sticker_bgra.ndim == 2:
        sticker = cv2.cvtColor(sticker_bgra, cv2.COLOR_GRAY2BGRA)
    elif sticker_bgra.shape[2] == 3:
        alpha_full = np.full(sticker_bgra.shape[:2] + (1,), 255, dtype=np.uint8)
        sticker = np.concatenate((sticker_bgra, alpha_full), axis=2)
    else:
        sticker = sticker_bgra

    # Bước 1: Tính kích thước nhãn dán theo khoảng cách 2 mắt (intensity chỉnh nhẹ kích cỡ 0.7x..1.3x)
    size_mult = 0.7 + 0.6 * float(np.clip(intensity, 0.0, 1.0))
    # Ước lượng nhẹ góc quay ngang (Yaw 2.5D) từ độ lệch mũi so với trung điểm 2 mắt
    yaw_scale_x = 1.0
    nose = face_points.get("nose")
    if nose is not None:
        nx, ny = float(nose[0]), float(nose[1])
        ux, uy = dx / eye_dist, dy / eye_dist
        proj_t = ((nx - x_l) * ux + (ny - y_l) * uy) / eye_dist
        yaw_asym = abs(proj_t - 0.5)
        if yaw_asym > 0.08:
            yaw_scale_x = float(np.clip(1.0 - 0.85 * (yaw_asym - 0.08), 0.68, 1.0))

    base_w = max(8, int(round(eye_dist * scale_factor * size_mult)))
    aspect = sticker.shape[0] / max(1, sticker.shape[1])
    target_h = max(8, int(round(base_w * aspect)))
    target_w = max(8, int(round(base_w * yaw_scale_x)))
    resized = cv2.resize(sticker, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Bước 2: Tính góc nghiêng đầu theta = atan2(y_R - y_L, x_R - x_L)
    # LƯU Ý QUAN TRỌNG VỀ DẤU GÓC XOAY:
    # - Trong hệ tọa độ ảnh, trục Y hướng XUỐNG nên khi đầu nghiêng sang phải (mắt phải thấp hơn),
    #   dy = y_R - y_L > 0 => theta > 0 (góc xoay CÙNG chiều kim đồng hồ trên màn hình).
    # - Hàm cv2.getRotationMatrix2D(center, angle, scale) lại quy ước angle > 0 là NGƯỢC chiều kim đồng hồ!
    # - Do đó cần truyền "-angle_deg" để nhãn dán xoay đúng cùng chiều nghiêng của đầu.
    theta_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(theta_rad)

    cx, cy = target_w / 2.0, target_h / 2.0
    rot_mat = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)

    # Mở rộng khung bao sau phép xoay Affine để không bị cắt mất hai đầu kính/tai
    cos_a = abs(rot_mat[0, 0])
    sin_a = abs(rot_mat[0, 1])
    bound_w = max(1, int(math.ceil(target_h * sin_a + target_w * cos_a)))
    bound_h = max(1, int(math.ceil(target_h * cos_a + target_w * sin_a)))
    rot_mat[0, 2] += (bound_w / 2.0) - cx
    rot_mat[1, 2] += (bound_h / 2.0) - cy

    rotated = cv2.warpAffine(
        resized,
        rot_mat,
        (bound_w, bound_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    # Bước 3: Tính tâm đặt nhãn dán (trung điểm 2 mắt + dịch dọc theo trục khuôn mặt)
    mid_x = (x_l + x_r) / 2.0
    mid_y = (y_l + y_r) / 2.0
    # Vector đơn vị dọc khuôn mặt hướng xuống dưới: (-sin(theta), cos(theta))
    down_x = -math.sin(theta_rad)
    down_y = math.cos(theta_rad)
    anchor_x = mid_x + down_x * (offset_y_ratio * eye_dist)
    anchor_y = mid_y + down_y * (offset_y_ratio * eye_dist)

    # Tọa độ góc trên-trái của nhãn dán trên khung hình gốc
    x1 = int(round(anchor_x - bound_w / 2.0))
    y1 = int(round(anchor_y - bound_h / 2.0))
    x2 = x1 + bound_w
    y2 = y1 + bound_h

    # Bước 4: Cắt phần nhãn dán nằm trong khung hình (tránh lỗi tràn biên khi mặt gần mép ảnh)
    frame_h, frame_w = frame_bgr.shape[:2]
    dst_x1 = max(0, x1)
    dst_y1 = max(0, y1)
    dst_x2 = min(frame_w, x2)
    dst_y2 = min(frame_h, y2)

    if dst_x1 >= dst_x2 or dst_y1 >= dst_y2:
        return frame_bgr.copy()

    src_x1 = dst_x1 - x1
    src_y1 = dst_y1 - y1
    src_x2 = src_x1 + (dst_x2 - dst_x1)
    src_y2 = src_y1 + (dst_y2 - dst_y1)

    sticker_crop = rotated[src_y1:src_y2, src_x1:src_x2]
    sticker_rgb = sticker_crop[:, :, :3].astype(np.float32)
    alpha = (sticker_crop[:, :, 3:4].astype(np.float32)) / 255.0

    # Bước 5: Trộn ảnh theo kênh trong suốt alpha của nhãn dán
    out = frame_bgr.copy()
    roi = out[dst_y1:dst_y2, dst_x1:dst_x2].astype(np.float32)
    blended = alpha * sticker_rgb + (1.0 - alpha) * roi
    out[dst_y1:dst_y2, dst_x1:dst_x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


# =====================================================================
# NHÓM 2: HIỆU ỨNG VÙNG NGƯỜI (ROI = "person")
# =====================================================================

def effect_person_gray(frame_bgr: np.ndarray, intensity: float = 1.0) -> np.ndarray:
    """Chuyển vùng người sang tông trắng đen (ảnh mức xám) để tạo hiệu ứng nổi bật chủ thể."""
    intensity = float(np.clip(intensity, 0.0, 1.0))
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if intensity >= 0.99:
        return gray_bgr
    return cv2.addWeighted(gray_bgr, intensity, frame_bgr, 1.0 - intensity, 0)


def effect_person_clahe(frame_bgr: np.ndarray, intensity: float = 0.7) -> np.ndarray:
    """Tăng tương phản cục bộ trên vùng người bằng CLAHE trên kênh độ sáng L (không gian LAB)."""
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity <= 0.0:
        return frame_bgr.copy()

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # Giới hạn cắt lược đồ xám (clipLimit) tăng theo intensity từ 1.5 đến 5.5
    clip_limit = 1.5 + intensity * 4.0
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)

    enhanced = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return enhanced


def effect_person_sketch(frame_bgr: np.ndarray, intensity: float = 0.7) -> np.ndarray:
    """
    Hiệu ứng tranh vẽ nét chì bằng phát hiện biên kết hợp toán tử Sobel và Canny:
    - Tính độ lớn gradient G = sqrt(Gx^2 + Gy^2) bằng mặt nạ đạo hàm Sobel.
    - Bổ sung nét mảnh sắc bằng thuật toán phát hiện biên Canny.
    - Đảo màu (255 - biên) để có nét bút đen trên nền giấy trắng.
    """
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity <= 0.0:
        return frame_bgr.copy()

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Bước 1: Tính đạo hàm bậc 1 theo phương X và Y bằng toán tử Sobel
    gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    sobel_u8 = np.clip(grad_mag * (0.6 + intensity * 1.4), 0, 255).astype(np.uint8)

    # Bước 2: Phát hiện nét biên mảnh bằng Canny
    low_t = int(max(20, 90 - intensity * 55))
    high_t = int(min(220, low_t * 2.5))
    canny_edges = cv2.Canny(gray_blur, low_t, high_t)

    # Bước 3: Hợp hai bản đồ biên và đảo trắng-đen tạo nền giấy trắng nét đen
    combined_edges = cv2.max(sobel_u8, canny_edges)
    sketch_gray = 255 - combined_edges
    sketch_bgr = cv2.cvtColor(sketch_gray, cv2.COLOR_GRAY2BGR)

    # Pha nhẹ với ảnh gốc khi intensity nhỏ hơn 1.0
    blend_alpha = 0.4 + 0.6 * intensity
    return cv2.addWeighted(sketch_bgr, blend_alpha, frame_bgr, 1.0 - blend_alpha, 0)


def effect_person_glow(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    intensity: float = 0.7,
    glow_color: tuple[int, int, int] = (255, 220, 70),
) -> np.ndarray:
    """
    Tạo viền sáng (neon glow) bao quanh người dựa trên đường biên mặt nạ (phát hiện bằng Canny):
    - Nhị phân hóa mặt nạ người -> chạy Canny lấy đường viền bao quanh chủ thể.
    - Nở đường viền (cv2.dilate) rồi làm nhòe tỏa sáng bằng lọc Gaussian.
    - Cộng ánh sáng màu lên ảnh gốc có giới hạn bão hòa [0, 255].
    """
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity <= 0.0:
        return frame_bgr.copy()

    h, w = frame_bgr.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    # Bước 1: Lấy đường biên của vùng người từ mặt nạ bằng Canny
    binary_u8 = ((mask >= 0.5).astype(np.uint8)) * 255
    edges = cv2.Canny(binary_u8, 50, 150)

    # Bước 2: Làm dày đường viền và tạo quầng sáng tỏa mềm chủ yếu RA NGOÀI biên người
    dilate_size = _to_odd(3 + int(intensity * 6), minimum=3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    thick_edges = cv2.dilate(edges, kernel, iterations=1)

    blur_size = _to_odd(13 + int(intensity * 24), minimum=9)
    glow_map = cv2.GaussianBlur(thick_edges.astype(np.float32) / 255.0, (blur_size, blur_size), 0)
    # Hạn chế ánh sáng tràn ngược vào trong cơ thể/khuôn mặt để giữ chủ thể sắc nét
    outward_weight = 1.0 - 0.75 * np.clip(mask.astype(np.float32, copy=False), 0.0, 1.0)
    glow_map = np.clip(glow_map * outward_weight * (1.5 + intensity * 2.2), 0.0, 1.0)

    # Bước 3: Phủ ánh sáng màu lên ảnh gốc bằng phép cộng có giới hạn [0, 255]
    color = np.array(glow_color, dtype=np.float32).reshape(1, 1, 3)
    glow_layer = glow_map[:, :, np.newaxis] * color
    out = frame_bgr.astype(np.float32) + glow_layer
    return np.clip(out, 0, 255).astype(np.uint8)


# =====================================================================
# NHÓM 3: HIỆU ỨNG VÙNG HẬU CẢNH (ROI = "background")
# =====================================================================

def effect_bg_blur(
    frame_bgr: np.ndarray,
    intensity: float = 0.7,
    bg_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Xóa phông làm mờ hậu cảnh bằng bộ lọc Gaussian chuẩn hóa theo mặt nạ nền
    (Normalized Background-Only Blur):
        I_blur = Gaussian(I * W_bg) / (Gaussian(W_bg) + eps)

    Nhờ loại bỏ trọng số điểm ảnh thuộc vùng người trước khi làm mờ, màu tóc/áo/tay
    không bị lem ra ngoài tạo quầng sáng giả (halo) quanh biên chủ thể.
    """
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity <= 0.0:
        return frame_bgr.copy()

    h, w = frame_bgr.shape[:2]
    sw, sh = (w // 2, h // 2) if w >= 640 else (w, h)
    small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA) if (sw, sh) != (w, h) else frame_bgr
    k = _to_odd(7 + int(intensity * 26), minimum=5)

    if bg_mask is not None:
        m = bg_mask.astype(np.float32, copy=False)
        if m.shape[:2] != (sh, sw):
            m = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA)
        # Bình phương trọng số nền để triệt tiêu màu chủ thể ở dải biên chuyển tiếp
        w_bg = np.clip(m, 0.0, 1.0) ** 2
        weighted_img = small.astype(np.float32) * w_bg[:, :, np.newaxis]
        num = cv2.GaussianBlur(weighted_img, (k, k), 0)
        den = cv2.GaussianBlur(w_bg, (k, k), 0)[:, :, np.newaxis]
        fallback = cv2.GaussianBlur(small, (k, k), 0).astype(np.float32)
        blurred_f32 = np.where(den > 1e-3, num / np.maximum(den, 1e-3), fallback)
        blurred = np.clip(blurred_f32, 0, 255).astype(np.uint8)
    else:
        blurred = cv2.GaussianBlur(small, (k, k), 0)

    if (sw, sh) != (w, h):
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
    return blurred


def effect_bg_replace(
    frame_bgr: np.ndarray,
    bg_image_bgr: np.ndarray | None,
    intensity: float = 1.0,
) -> np.ndarray:
    """
    Thay phông nền bằng ảnh tĩnh tùy chọn (tự co giãn center-crop khớp khung hình).
    Nếu chưa chọn ảnh nền, dùng nền gradient xanh dịu mặc định.
    """
    intensity = float(np.clip(intensity, 0.0, 1.0))
    h, w = frame_bgr.shape[:2]

    if bg_image_bgr is None:
        bg_fitted = _make_default_background(w, h)
    else:
        bg_fitted = _resize_cover(bg_image_bgr, w, h)

    if intensity >= 0.99:
        return bg_fitted
    return cv2.addWeighted(bg_fitted, intensity, frame_bgr, 1.0 - intensity, 0)


def effect_bg_cartoon(
    frame_bgr: np.ndarray,
    intensity: float = 0.7,
    bg_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Chuyển hậu cảnh sang phong cách hoạt hình / đơn giản hóa:
    1. Làm phẳng mảng màu nhưng vẫn giữ biên vật thể bằng bộ lọc song phương (Bilateral Filter).
    2. Tìm nét viền đen bằng lọc trung vị (Median) + phân ngưỡng thích nghi (Adaptive Threshold).
    3. Nếu có bg_mask: xóa nét viền giả dọc đường cắt sát chủ thể để không tạo viền đen bám vai/tóc.
    4. Kết hợp mảng màu phẳng với nét viền bằng phép AND từng bit (cv2.bitwise_and).
    """
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity <= 0.0:
        return frame_bgr.copy()

    h, w = frame_bgr.shape[:2]
    downscale = w >= 640
    work = cv2.resize(frame_bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA) if downscale else frame_bgr

    # Bước 1: Làm phẳng màu giữ biên bằng Bilateral Filter (chạy 2 lượt với đường kính nhỏ cho nhanh)
    sigma = 45.0 + intensity * 75.0
    color_flat = cv2.bilateralFilter(work, d=5, sigmaColor=sigma, sigmaSpace=sigma)
    color_flat = cv2.bilateralFilter(color_flat, d=5, sigmaColor=sigma, sigmaSpace=sigma)

    # Bước 2: Phát hiện nét viền hoạt hình từ ảnh mức xám
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    gray_med = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        gray_med,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        blockSize=9,
        C=int(4 + (1.0 - intensity) * 5),
    )

    # Khử nét viền đen giả chạy dọc sát đường bao chủ thể (tránh halo đen quanh tóc/áo)
    if bg_mask is not None:
        m = bg_mask.astype(np.float32, copy=False)
        if m.shape[:2] != work.shape[:2]:
            m = cv2.resize(m, (work.shape[1], work.shape[0]), interpolation=cv2.INTER_AREA)
        fg_u8 = (m < 0.65).astype(np.uint8) * 255
        seam_band = cv2.dilate(fg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        edges[seam_band > 0] = 255

    # Bước 3: Áp mặt nạ nét viền đen lên ảnh màu đã làm phẳng
    cartoon = cv2.bitwise_and(color_flat, color_flat, mask=edges)

    if downscale:
        cartoon = cv2.resize(cartoon, (w, h), interpolation=cv2.INTER_LINEAR)

    if intensity >= 0.99:
        return cartoon
    return cv2.addWeighted(cartoon, intensity, frame_bgr, 1.0 - intensity, 0)


# =====================================================================
# HÀM ĐIỀU PHỐI CHUNG CHO MODULE 3 + TRỘN ẢNH MODULE 4
# =====================================================================

def get_sticker_preset(sticker_path: str | Path | None) -> tuple[float, float]:
    """Lấy (scale_factor, offset_y_ratio) phù hợp theo tên tệp nhãn dán."""
    if sticker_path is None:
        return (2.3, 0.0)
    name = Path(sticker_path).name.lower()
    return STICKER_PRESETS.get(name, (2.3, 0.0))


def apply_effect(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    effect_name: str,
    intensity: float = 0.7,
    face_points: dict | None = None,
    bg_image: np.ndarray | None = None,
    sticker_image: np.ndarray | None = None,
    sticker_scale: float = 2.3,
    sticker_offset_y: float = 0.0,
) -> np.ndarray:
    """
    Áp hiệu ứng tương ứng theo effect_name và trộn vào ảnh gốc theo mặt nạ mềm mask.

    Tham số:
        frame_bgr: Ảnh gốc BGR (uint8).
        mask: Mặt nạ mềm float32 [0, 1] ứng với vùng ROI đã chọn.
        effect_name: Mã hiệu ứng trong EFFECTS_BY_ROI (ví dụ "bg_blur", "face_sticker", ...).
        intensity: Cường độ hiệu ứng từ 0.0 đến 1.0.
        face_points: Tọa độ mắt/mũi trả về từ Module 2 (dùng cho face_sticker).
        bg_image: Ảnh nền BGR cho chế độ bg_replace.
        sticker_image: Ảnh nhãn dán PNG có kênh alpha (BGRA) cho chế độ face_sticker.
    """
    if not effect_name or effect_name == "none":
        return frame_bgr.copy()

    # Hai hiệu ứng đặc biệt tự xử lý pha trộn (không cắt cụt theo mặt nạ ROI):
    # - face_sticker dùng kênh alpha riêng của ảnh PNG + biến đổi Affine 2D
    # - person_glow tỏa sáng nhẹ ra ngoài ranh giới người
    if effect_name == "face_sticker":
        return apply_face_sticker(
            frame_bgr,
            sticker_bgra=sticker_image,
            face_points=face_points,
            intensity=intensity,
            scale_factor=sticker_scale,
            offset_y_ratio=sticker_offset_y,
        )

    if effect_name == "person_glow":
        return effect_person_glow(frame_bgr, mask=mask, intensity=intensity)

    # Các hiệu ứng còn lại tạo lớp ảnh hiệu ứng rồi trộn qua mặt nạ mềm (Alpha Blending)
    if effect_name == "face_blur":
        effect_layer = effect_face_blur(frame_bgr, intensity)
    elif effect_name == "face_mosaic":
        effect_layer = effect_face_mosaic(frame_bgr, intensity, face_mask=mask)
    elif effect_name == "face_smooth":
        effect_layer = effect_face_smooth(frame_bgr, intensity)
    elif effect_name == "person_gray":
        effect_layer = effect_person_gray(frame_bgr, intensity)
    elif effect_name == "person_clahe":
        effect_layer = effect_person_clahe(frame_bgr, intensity)
    elif effect_name == "person_sketch":
        effect_layer = effect_person_sketch(frame_bgr, intensity)
    elif effect_name == "bg_blur":
        effect_layer = effect_bg_blur(frame_bgr, intensity, bg_mask=mask)
    elif effect_name == "bg_replace":
        effect_layer = effect_bg_replace(frame_bgr, bg_image, intensity)
        # Khử lem màu nền cũ (Color Decontamination) quanh tóc/vai trước khi trộn lên nền mới
        person_mask = 1.0 - np.clip(mask.astype(np.float32, copy=False), 0.0, 1.0)
        clean_fg = decontaminate_foreground(frame_bgr, person_mask)
        return blend_with_mask(effect_layer, clean_fg, mask)
    elif effect_name == "bg_cartoon":
        effect_layer = effect_bg_cartoon(frame_bgr, intensity, bg_mask=mask)
    else:
        raise ValueError(f"Hiệu ứng không hợp lệ: {effect_name}")

    return blend_with_mask(effect_layer, frame_bgr, mask)
