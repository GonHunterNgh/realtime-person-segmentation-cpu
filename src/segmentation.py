"""
Module 2: Tách vùng quan tâm (ROI) và chuỗi tinh chỉnh mặt nạ (Segmentation & Refinement).

Cấu trúc gồm 2 nhánh tách vùng để đối chứng trực tiếp theo đề cương:
1. Nhánh chính (mediapipe):
   - MediaPipe Tasks ImageSegmenter (selfie_segmenter.tflite) tách người khỏi nền
     (đảo mặt nạ 1 - mask khi ROI = "background").
   - MediaPipe Tasks FaceLandmarker (face_landmarker.task) lấy bao lồi vùng khuôn mặt
     và tọa độ hai mắt + mũi phục vụ gắn nhãn dán Affine 2D.
2. Nhánh đối chứng cổ điển (classical):
   - Trừ nền thích nghi MOG2 (cv2.createBackgroundSubtractorMOG2) tách vùng chuyển động.
   - Phân ngưỡng màu da kết hợp hai không gian màu HSV và YCrCb (tách sáng khỏi sắc độ).
   - Kết hợp Haar Cascade có sẵn của OpenCV định vị khuôn mặt và ước lượng vị trí mắt/mũi.

Chuỗi tinh chỉnh mặt nạ (bật/tắt được để đối chứng):
1. Hình thái học (Morphology): Phép Mở (Opening) khử nhiễu hạt ngoài -> Phép Đóng (Closing) lấp lỗ.
2. Làm mượt biên chuyển tiếp (Feathering): Lọc Gaussian giảm răng cưa ở tóc và vai.
3. Ổn định theo thời gian (EMA): M_t = alpha * M_curr + (1 - alpha) * M_(t-1).
"""

import math
from pathlib import Path
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np


METHODS = ("mediapipe", "classical")
MP_MODELS = ("selfie", "multiclass")
ROIS = ("face", "person", "background")

# Các điểm mốc chuẩn trên lưới khuôn mặt MediaPipe (468/478 điểm)
# Mắt A: góc ngoài 33 - góc trong 133; Mắt B: góc trong 362 - góc ngoài 263; Đầu mũi: 1
_EYE_A_INDICES = (33, 133)
_EYE_B_INDICES = (362, 263)
_NOSE_TIP_INDEX = 1

# Tập chỉ số các điểm bao quanh đường viền khuôn mặt (Face Oval)
_FACE_OVAL_INDICES = tuple(
    sorted(
        {
            idx
            for conn in mp_vision.FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL
            for idx in (conn.start, conn.end)
        }
    )
)


def _to_odd(value: int, minimum: int = 3) -> int:
    """Đảm bảo kích thước kernel luôn là số lẻ >= minimum."""
    k = max(minimum, int(value))
    return k if k % 2 == 1 else k + 1


def _empty_face_points() -> dict:
    """Trả về cấu trúc tọa độ khuôn mặt rỗng khi chưa phát hiện được mặt."""
    return {
        "left_eye": None,
        "right_eye": None,
        "nose": None,
        "face_box": None,
        "detected": False,
    }


# =====================================================================
# CÁC HÀM XỬ LÝ ẢNH CƠ BẢN (NHÁNH CỔ ĐIỂN & CHUỖI TINH CHỈNH MẶT NẠ)
# =====================================================================

def detect_skin_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Phân vùng màu da cổ điển bằng giao (AND) của hai không gian màu HSV và YCrCb.

    Lý thuyết:
    - Trong BGR, độ sáng dính chặt với màu nên rất nhạy khi đèn thay đổi.
    - Không gian HSV tách sắc độ (H, S) khỏi độ sáng (V); YCrCb tách độ chói (Y)
      khỏi sắc độ đỏ/lam (Cr, Cb). Kết hợp cả hai giúp giảm nhận nhầm đồ vật màu vàng/nâu.
    Trả về mặt nạ float32 trong [0.0, 1.0].
    """
    # Không gian màu HSV: dải màu da nằm quanh vùng đỏ-cam (H nhỏ hoặc gần 180)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hsv_low = cv2.inRange(hsv, np.array([0, 30, 50], dtype=np.uint8), np.array([25, 255, 255], dtype=np.uint8))
    hsv_high = cv2.inRange(hsv, np.array([165, 30, 50], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
    mask_hsv = cv2.bitwise_or(hsv_low, hsv_high)

    # Không gian màu YCrCb: khoảng sắc độ da tiêu chuẩn (Cr: 133..173, Cb: 77..127)
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    mask_ycrcb = cv2.inRange(
        ycrcb,
        np.array([0, 133, 77], dtype=np.uint8),
        np.array([255, 173, 127], dtype=np.uint8),
    )

    # Giao hai mặt nạ để giữ lại vùng da tin cậy hơn
    skin_u8 = cv2.bitwise_and(mask_hsv, mask_ycrcb)
    return skin_u8.astype(np.float32) / 255.0


def hysteresis_threshold_mask(
    mask: np.ndarray,
    high_threshold: float = 0.55,
    low_threshold: float = 0.25,
) -> np.ndarray:
    """
    Phân ngưỡng trễ 2 mức (Hysteresis Thresholding) tương tự tư tưởng Canny:
    - Vùng chắc chắn là chủ thể: mask >= high_threshold.
    - Vùng biên yếu (tóc, ngón tay, vật cầm sát tay): mask >= low_threshold.
    Chỉ giữ lại các thành phần liên thông của vùng yếu có chạm vào vùng lõi chắc chắn,
    giúp giữ chi tiết tay/đồ vật cầm sát người mà vẫn loại nhiễu rời ngoài nền.
    """
    m = np.clip(mask.astype(np.float32, copy=False), 0.0, 1.0)
    low_u8 = (m >= low_threshold).astype(np.uint8)
    high_bool = m >= high_threshold
    if not np.any(high_bool):
        return (m >= high_threshold).astype(np.float32)

    num_labels, labels = cv2.connectedComponents(low_u8, connectivity=8)
    if num_labels <= 1:
        return high_bool.astype(np.float32)

    valid_labels = np.unique(labels[high_bool])
    valid_labels = valid_labels[valid_labels > 0]
    if valid_labels.size == 0:
        return high_bool.astype(np.float32)

    keep = np.isin(labels, valid_labels)
    return keep.astype(np.float32)


def refine_morphology(
    mask: np.ndarray,
    open_size: int = 5,
    close_size: int = 9,
    threshold: float = 0.5,
    low_threshold: float | None = None,
) -> np.ndarray:
    """
    Bước 1 chuỗi tinh chỉnh: Lọc hình thái học (Morphological Opening -> Closing).

    - Nếu truyền low_threshold < threshold, dùng phân ngưỡng trễ 2 mức để giữ
      chi tiết mảnh liên thông với chủ thể trước khi lọc hình thái học.
    - Phép Mở (Opening = Co rồi Giãn, M o B): loại bỏ các đốm nhiễu rời bên ngoài đối tượng.
    - Phép Đóng (Closing = Giãn rồi Co, M • B): lấp kín các lỗ khuyết nhỏ bên trong đối tượng.
    """
    if low_threshold is not None and low_threshold < threshold:
        hyst = hysteresis_threshold_mask(mask, high_threshold=threshold, low_threshold=low_threshold)
        binary = (hyst > 0.5).astype(np.uint8) * 255
    else:
        binary = ((mask >= threshold).astype(np.uint8)) * 255

    k_open = _to_odd(open_size, minimum=3)
    k_close = _to_odd(close_size, minimum=3)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))

    # Phép Mở xóa nhiễu hạt ngoài -> Phép Đóng lấp lỗ bên trong
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close)
    return closed.astype(np.float32) / 255.0


def feather_mask(mask: np.ndarray, blur_size: int = 11) -> np.ndarray:
    """
    Bước 2 chuỗi tinh chỉnh: Làm mượt biên chuyển tiếp (Gaussian Feathering).
    Chuyển đường cắt cứng (0/1) sang vùng chuyển tiếp mềm để giảm răng cưa ở tóc và vai.
    """
    k = _to_odd(blur_size, minimum=3)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (k, k), 0)
    return np.clip(soft, 0.0, 1.0)


class OneEuroFilter:
    """
    Bộ lọc thích nghi One-Euro (Casiez et al., 2012) làm mượt tọa độ điểm mốc khuôn mặt
    theo thời gian: đứng yên thì lọc mạnh để kính/nhãn dán không rung, khi quay đầu nhanh
    thì tự mở băng thông bám tức thì không trễ.
    """

    def __init__(self, min_cutoff: float = 1.8, beta: float = 0.015, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, x: float, t: float | None = None) -> float:
        now = time.perf_counter() if t is None else float(t)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = float(x)
            self._dx_prev = 0.0
            self._t_prev = now
            return float(x)

        dt = max(now - self._t_prev, 1e-3)
        dx = (float(x) - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * float(x) + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = now
        return x_hat


def guided_filter_mask(
    guide_bgr: np.ndarray,
    mask: np.ndarray,
    radius: int = 2,
    eps: float = 1.5e-2,
    target_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """
    Color Fast Guided Filter 3 kênh BGR (He, Sun & Tang, 2013):
    làm mượt mặt nạ bám sát biên thật theo cả độ sáng lẫn màu sắc (phân biệt tốt
    ngay cả khi áo và nền có cùng độ sáng xám nhưng khác màu) bằng lọc hộp O(N).

    Khi truyền target_bgr (ví dụ ảnh 0.5x của 720p), hệ số tuyến tính (a_r, a_g, a_b, b)
    được nội suy lên kích thước target_bgr giúp mép tóc/vai sắc nét hơn với chi phí ~1.5 ms CPU.
    """
    p = np.clip(mask.astype(np.float32, copy=False), 0.0, 1.0)
    if guide_bgr.ndim == 2:
        g_img = cv2.cvtColor(guide_bgr, cv2.COLOR_GRAY2BGR)
    else:
        g_img = guide_bgr
    if g_img.shape[:2] != p.shape[:2]:
        g_img = cv2.resize(g_img, (p.shape[1], p.shape[0]), interpolation=cv2.INTER_AREA)
    # Khử nhiễu cảm biến nhẹ 3x3 để Guided Filter không khuếch đại nhiễu hạt webcam
    g_f = cv2.GaussianBlur(g_img, (3, 3), 0).astype(np.float32) / 255.0
    ib, ig, ir = g_f[:, :, 0], g_f[:, :, 1], g_f[:, :, 2]

    win = (2 * max(1, int(radius)) + 1, 2 * max(1, int(radius)) + 1)
    mb = cv2.boxFilter(ib, cv2.CV_32F, win)
    mg = cv2.boxFilter(ig, cv2.CV_32F, win)
    mr = cv2.boxFilter(ir, cv2.CV_32F, win)
    mp_ = cv2.boxFilter(p, cv2.CV_32F, win)

    # Ma trận hiệp phương sai đối xứng 3x3: Sigma + eps*I
    e = float(eps)
    v_bb = cv2.boxFilter(ib * ib, cv2.CV_32F, win) - mb * mb + e
    v_bg = cv2.boxFilter(ib * ig, cv2.CV_32F, win) - mb * mg
    v_br = cv2.boxFilter(ib * ir, cv2.CV_32F, win) - mb * mr
    v_gg = cv2.boxFilter(ig * ig, cv2.CV_32F, win) - mg * mg + e
    v_gr = cv2.boxFilter(ig * ir, cv2.CV_32F, win) - mg * mr
    v_rr = cv2.boxFilter(ir * ir, cv2.CV_32F, win) - mr * mr + e

    cov_bp = cv2.boxFilter(ib * p, cv2.CV_32F, win) - mb * mp_
    cov_gp = cv2.boxFilter(ig * p, cv2.CV_32F, win) - mg * mp_
    cov_rp = cv2.boxFilter(ir * p, cv2.CV_32F, win) - mr * mp_

    # Nghịch đảo đóng ma trận đối xứng 3x3 (định thức + ma trận phụ hợp)
    inv_bb = v_gg * v_rr - v_gr * v_gr
    inv_bg = v_gr * v_br - v_bg * v_rr
    inv_br = v_bg * v_gr - v_gg * v_br
    inv_gg = v_bb * v_rr - v_br * v_br
    inv_gr = v_br * v_bg - v_bb * v_gr
    inv_rr = v_bb * v_gg - v_bg * v_bg
    det = np.maximum(v_bb * inv_bb + v_bg * inv_bg + v_br * inv_br, 1e-12)

    a_b = (inv_bb * cov_bp + inv_bg * cov_gp + inv_br * cov_rp) / det
    a_g = (inv_bg * cov_bp + inv_gg * cov_gp + inv_gr * cov_rp) / det
    a_r = (inv_br * cov_bp + inv_gr * cov_gp + inv_rr * cov_rp) / det
    b_term = mp_ - a_b * mb - a_g * mg - a_r * mr

    mean_ab = cv2.boxFilter(a_b, cv2.CV_32F, win)
    mean_ag = cv2.boxFilter(a_g, cv2.CV_32F, win)
    mean_ar = cv2.boxFilter(a_r, cv2.CV_32F, win)
    mean_b = cv2.boxFilter(b_term, cv2.CV_32F, win)

    if target_bgr is not None and target_bgr.shape[:2] != p.shape[:2]:
        th, tw = target_bgr.shape[:2]
        t_img = cv2.cvtColor(target_bgr, cv2.COLOR_GRAY2BGR) if target_bgr.ndim == 2 else target_bgr
        t_f = cv2.GaussianBlur(t_img, (3, 3), 0).astype(np.float32) / 255.0
        mean_ab = cv2.resize(mean_ab, (tw, th), interpolation=cv2.INTER_LINEAR)
        mean_ag = cv2.resize(mean_ag, (tw, th), interpolation=cv2.INTER_LINEAR)
        mean_ar = cv2.resize(mean_ar, (tw, th), interpolation=cv2.INTER_LINEAR)
        mean_b = cv2.resize(mean_b, (tw, th), interpolation=cv2.INTER_LINEAR)
        q = mean_ab * t_f[:, :, 0] + mean_ag * t_f[:, :, 1] + mean_ar * t_f[:, :, 2] + mean_b
    else:
        q = mean_ab * ib + mean_ag * ig + mean_ar * ir + mean_b

    return np.clip(q, 0.0, 1.0).astype(np.float32)


def rescue_connected_objects(
    small_bgr: np.ndarray,
    subject_mask: np.ndarray,
    bg_ref_lab: np.ndarray,
    bg_ref_valid: np.ndarray,
    diff_threshold: float = 26.0,
) -> np.ndarray:
    """
    Khôi phục vật cầm trên tay (chuột máy tính, điện thoại, ly nước...) bằng
    trừ nền tĩnh có cổng (Foreground-Gated Background Model) + liên thông chạm chủ thể:
    - Tính sai khác màu trong không gian LAB (ưu tiên sắc độ a,b hơn độ sáng L để bỏ qua bóng đổ nhẹ).
    - Nếu quá 22% nền tĩnh đổi đột ngột (rung camera/đổi đèn phòng) thì tự bỏ qua an toàn.
    - Chỉ giữ các mảng sai khác liên thông trực tiếp với vùng tay/cơ thể người (diện tích hợp lý).
    """
    sh, sw = small_bgr.shape[:2]
    if bg_ref_lab.shape[:2] != (sh, sw) or bg_ref_valid.shape[:2] != (sh, sw):
        return subject_mask
    valid_count = int(bg_ref_valid.sum())
    if valid_count < int(0.10 * sh * sw):
        return subject_mask

    curr_lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dl = np.abs(curr_lab[:, :, 0] - bg_ref_lab[:, :, 0])
    da = curr_lab[:, :, 1] - bg_ref_lab[:, :, 1]
    db = curr_lab[:, :, 2] - bg_ref_lab[:, :, 2]
    dc = np.sqrt(da * da + db * db)
    color_diff = 0.55 * dl + 1.25 * dc

    changed = (color_diff > float(diff_threshold)) & bg_ref_valid & (subject_mask < 0.5)
    # Chống nhận nhầm khi camera bị rung hoặc bật/tắt đèn làm đổi cả phòng
    if int(changed.sum()) > int(0.22 * valid_count):
        return subject_mask

    changed_u8 = changed.astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    changed_clean = cv2.morphologyEx(changed_u8, cv2.MORPH_OPEN, k3)
    if not np.any(changed_clean):
        return subject_mask

    # Mở rộng vùng chủ thể 5x5 để kiểm tra các vật thể cầm chạm sát bàn tay/cơ thể
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    touch_zone = cv2.dilate((subject_mask >= 0.5).astype(np.uint8), k5) > 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(changed_clean, connectivity=8)
    if num_labels <= 1:
        return subject_mask

    max_obj_area = int(0.14 * sh * sw)
    min_obj_area = 18
    rescued = np.zeros((sh, sw), dtype=np.float32)
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if min_obj_area <= area <= max_obj_area:
            comp = labels == lbl
            if np.any(comp & touch_zone):
                rescued[comp] = 1.0

    if not np.any(rescued):
        return subject_mask
    # Lấp khe hở nhỏ nối giữa tay và vật cầm tay
    merged = np.maximum(subject_mask, rescued)
    merged_u8 = (merged >= 0.5).astype(np.uint8) * 255
    merged_closed = cv2.morphologyEx(merged_u8, cv2.MORPH_CLOSE, k5)
    return merged_closed.astype(np.float32) / 255.0


def smooth_mask_ema(
    current_mask: np.ndarray,
    prev_mask: np.ndarray | None,
    alpha: float = 0.6,
    adaptive: bool = False,
) -> np.ndarray:
    """
    Bước 3 chuỗi tinh chỉnh: Ổn định mặt nạ theo thời gian bằng bộ lọc EMA
    (Exponential Moving Average):
        M_t = alpha * M_curr + (1 - alpha) * M_(t-1)

    Khi adaptive=True (Motion-Adaptive EMA):
    - Vùng tĩnh/rung biên nhẹ (|M_curr - M_prev| <= 0.20): giữ nguyên hệ số alpha để chống rung mạnh.
    - Vùng chuyển động nhanh như giơ tay/đồ vật (|M_curr - M_prev| > 0.20): tự tăng hệ số alpha cục bộ
      lên tới min(0.95, alpha + 0.35) giúp bám chuyển động tức thì, giảm bóng ma.
    """
    curr = np.clip(current_mask.astype(np.float32, copy=False), 0.0, 1.0)
    if prev_mask is None or prev_mask.shape != curr.shape:
        return curr.copy()

    a = float(np.clip(alpha, 0.05, 1.0))
    prev_f32 = prev_mask.astype(np.float32, copy=False)
    if not adaptive or a >= 0.95:
        smoothed = cv2.addWeighted(curr, a, prev_f32, 1.0 - a, 0.0)
        return np.clip(smoothed, 0.0, 1.0)

    diff = np.abs(curr - prev_f32)
    motion = np.clip((diff - 0.20) / 0.45, 0.0, 1.0)
    a_max = min(0.95, a + 0.35)
    alpha_map = a + (a_max - a) * motion
    smoothed = alpha_map * curr + (1.0 - alpha_map) * prev_f32
    return np.clip(smoothed, 0.0, 1.0).astype(np.float32)


# =====================================================================
# LỚP QUẢN LÝ TRẠNG THÁI TÁCH VÙNG (MEDIAPIPE + CỔ ĐIỂN + EMA)
# =====================================================================

class MaskSegmenter:
    """
    Thực hiện tách vùng ROI (face / person / background) bằng MediaPipe hoặc Cổ điển,
    kèm chuỗi tinh chỉnh mặt nạ (Opening -> Closing -> Gaussian -> EMA).
    """

    def __init__(
        self,
        infer_width: int = 320,
        model_dir: str | Path | None = None,
        mp_model: str = "selfie",
    ):
        # Suy luận mặt nạ trên khung hình thu gọn (mặc định rộng 320px) để đạt >= 18 FPS ở 720p
        self.infer_width = max(160, int(infer_width))
        if mp_model not in MP_MODELS:
            raise ValueError(f"Mô hình MediaPipe không hợp lệ: {mp_model}. Chỉ hỗ trợ {MP_MODELS}")
        self.mp_model = mp_model

        # Đường dẫn mặc định tới thư mục assets/models chứa tệp mô hình MediaPipe Tasks
        default_model_dir = Path(__file__).resolve().parent.parent / "assets" / "models"
        self.model_dir = Path(model_dir) if model_dir is not None else default_model_dir

        # Khởi tạo lười (lazy-load) cho các mô hình MediaPipe để khởi động nhanh
        self._mp_segmenter = None
        self._mp_selfie_idx: int = 0
        self._mp_multiclass_segmenter = None
        self._mp_multiclass_bg_idx: int = 0
        self._mp_multiclass_hair_idx: int = 1
        self._mp_face_landmarker = None

        # Công cụ cho nhánh cổ điển: trừ nền thích nghi MOG2 và Haar Cascade (nếu OpenCV 4.x hỗ trợ)
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=36,
            detectShadows=False,
        )
        self._face_cascade = None
        if hasattr(cv2, "CascadeClassifier"):
            haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(haar_path)
            if not cascade.empty():
                self._face_cascade = cascade

        # Bộ nhớ mặt nạ khung hình trước cho bộ lọc EMA và khóa kiểm tra đổi trạng thái
        self.prev_mask: np.ndarray | None = None
        self._state_key: tuple | None = None

        # Mô hình nền tĩnh có cổng (chỉ cập nhật ngoài vùng người) phục vụ giữ vật cầm tay
        self._bg_ref_lab: np.ndarray | None = None
        self._bg_ref_valid: np.ndarray | None = None
        self._bg_ref_frames: int = 0

        # Bộ lọc One-Euro chống rung tọa độ 2 mắt và mũi cho nhãn dán khuôn mặt
        self._lm_filters: dict[str, OneEuroFilter] = {
            "lx": OneEuroFilter(min_cutoff=1.8, beta=0.015),
            "ly": OneEuroFilter(min_cutoff=1.8, beta=0.015),
            "rx": OneEuroFilter(min_cutoff=1.8, beta=0.015),
            "ry": OneEuroFilter(min_cutoff=1.8, beta=0.015),
            "nx": OneEuroFilter(min_cutoff=1.8, beta=0.015),
            "ny": OneEuroFilter(min_cutoff=1.8, beta=0.015),
        }

    def _get_mp_segmenter(self):
        """Khởi tạo MediaPipe ImageSegmenter (selfie_segmenter.tflite) khi cần dùng."""
        if self._mp_segmenter is None:
            model_path = self.model_dir / "selfie_segmenter.tflite"
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy mô hình MediaPipe tại: {model_path}"
                )
            options = mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                output_confidence_masks=True,
                output_category_mask=False,
            )
            self._mp_segmenter = mp_vision.ImageSegmenter.create_from_options(options)

            # Xác định đúng chỉ số kênh "selfie" (người) trong danh sách nhãn mô hình
            labels = [lb.lower() for lb in getattr(self._mp_segmenter, "labels", [])]
            if "selfie" in labels:
                self._mp_selfie_idx = labels.index("selfie")
            elif len(labels) > 1:
                self._mp_selfie_idx = 1
            else:
                self._mp_selfie_idx = 0
        return self._mp_segmenter

    def has_multiclass_model(self) -> bool:
        """Kiểm tra tệp mô hình selfie_multiclass_256x256.tflite có sẵn trong assets/models/ không."""
        return (self.model_dir / "selfie_multiclass_256x256.tflite").exists()

    def _get_mp_multiclass_segmenter(self):
        """
        Khởi tạo MediaPipe Selfie Multiclass Segmenter (6 lớp: background, hair,
        body-skin, face-skin, clothes, others). Tự dự phòng về selfie_segmenter nếu thiếu tệp.
        """
        if self._mp_multiclass_segmenter is None:
            model_path = self.model_dir / "selfie_multiclass_256x256.tflite"
            if not model_path.exists():
                return None
            options = mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                output_confidence_masks=True,
                output_category_mask=False,
            )
            self._mp_multiclass_segmenter = mp_vision.ImageSegmenter.create_from_options(options)
            labels = [lb.lower() for lb in getattr(self._mp_multiclass_segmenter, "labels", [])]
            self._mp_multiclass_bg_idx = labels.index("background") if "background" in labels else 0
            self._mp_multiclass_hair_idx = labels.index("hair") if "hair" in labels else 1
        return self._mp_multiclass_segmenter

    def _get_mp_face_landmarker(self):
        """Khởi tạo MediaPipe FaceLandmarker (face_landmarker.task) khi cần tách mặt."""
        if self._mp_face_landmarker is None:
            model_path = self.model_dir / "face_landmarker.task"
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy mô hình FaceLandmarker tại: {model_path}"
                )
            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.4,
                min_face_presence_confidence=0.4,
            )
            self._mp_face_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        return self._mp_face_landmarker

    def _reset_bg_reference(self) -> None:
        """Đặt lại mô hình nền tĩnh dùng cho khôi phục vật cầm tay."""
        self._bg_ref_lab = None
        self._bg_ref_valid = None
        self._bg_ref_frames = 0

    def _reset_landmark_filters(self) -> None:
        """Đặt lại bộ lọc One-Euro của các điểm mốc khuôn mặt."""
        for flt in self._lm_filters.values():
            flt.reset()

    def _update_bg_reference(self, small_bgr: np.ndarray, subject_prob: np.ndarray) -> None:
        """
        Cập nhật mô hình nền tĩnh theo cơ chế có cổng (Foreground-Gated):
        CHỈ học màu nền tại các điểm ảnh chắc chắn không phải người (subject_prob < 0.15)
        để người ngồi yên lâu không bị hòa tan vào nền như MOG2 truyền thống.
        """
        sh, sw = small_bgr.shape[:2]
        curr_lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_only = subject_prob < 0.15

        if self._bg_ref_lab is None or self._bg_ref_lab.shape[:2] != (sh, sw):
            self._bg_ref_lab = curr_lab.copy()
            self._bg_ref_valid = bg_only.copy()
            self._bg_ref_frames = 1
            return

        assert self._bg_ref_valid is not None
        first_seen = bg_only & (~self._bg_ref_valid)
        if np.any(first_seen):
            self._bg_ref_lab[first_seen] = curr_lab[first_seen]
            self._bg_ref_valid[first_seen] = True

        update_mask = bg_only & self._bg_ref_valid
        if np.any(update_mask):
            lr = 0.04
            self._bg_ref_lab[update_mask] = (
                (1.0 - lr) * self._bg_ref_lab[update_mask] + lr * curr_lab[update_mask]
            )
        self._bg_ref_frames += 1

    def _smooth_face_points(self, face_points: dict, enabled: bool) -> dict:
        """Làm mượt tọa độ mắt & mũi bằng One-Euro Filter để nhãn dán không rung khi ngồi yên."""
        if not enabled or not face_points.get("detected"):
            self._reset_landmark_filters()
            return face_points

        left_eye = face_points.get("left_eye")
        right_eye = face_points.get("right_eye")
        nose = face_points.get("nose")
        if left_eye is None or right_eye is None or nose is None:
            self._reset_landmark_filters()
            return face_points

        now = time.perf_counter()
        out = dict(face_points)
        out["left_eye"] = (
            int(round(self._lm_filters["lx"].filter(left_eye[0], now))),
            int(round(self._lm_filters["ly"].filter(left_eye[1], now))),
        )
        out["right_eye"] = (
            int(round(self._lm_filters["rx"].filter(right_eye[0], now))),
            int(round(self._lm_filters["ry"].filter(right_eye[1], now))),
        )
        out["nose"] = (
            int(round(self._lm_filters["nx"].filter(nose[0], now))),
            int(round(self._lm_filters["ny"].filter(nose[1], now))),
        )
        return out

    def reset(self) -> None:
        """Đặt lại trạng thái EMA, bộ trừ nền MOG2, nền tĩnh và bộ lọc landmark."""
        self.prev_mask = None
        self._state_key = None
        self._reset_bg_reference()
        self._reset_landmark_filters()
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=36,
            detectShadows=False,
        )

    def _downscale_for_infer(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        """Thu gọn khung hình về chiều rộng infer_width để suy luận nhanh trên CPU."""
        h, w = frame_bgr.shape[:2]
        if w <= self.infer_width:
            return frame_bgr, 1.0
        scale = self.infer_width / float(w)
        small_w = self.infer_width
        small_h = max(1, int(round(h * scale)))
        small = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        return small, scale

    # -----------------------------------------------------------------
    # NHÁNH 1: MEDIAPIPE (SELFIE SEGMENTATION + FACE LANDMARKER)
    # -----------------------------------------------------------------

    def _segment_person_mediapipe(
        self,
        small_bgr: np.ndarray,
        mp_model: str = "selfie",
    ) -> np.ndarray:
        """
        Tách mặt nạ vùng người (float32 [0, 1]) bằng MediaPipe ImageSegmenter:
        - mp_model="multiclass": dùng selfie_multiclass_256x256.tflite (6 lớp gồm tóc, da, quần áo
          và phụ kiện/vật cầm sát người 'others' -> 1 - P(background)), chính xác biên cao hơn.
        - mp_model="selfie": dùng selfie_segmenter.tflite (244 KB, ~1 ms/khung).
        """
        rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if mp_model == "multiclass":
            mc_seg = self._get_mp_multiclass_segmenter()
            if mc_seg is not None:
                result = mc_seg.segment(mp_image)
                if not result.confidence_masks:
                    return np.zeros(small_bgr.shape[:2], dtype=np.float32)
                bg_idx = min(self._mp_multiclass_bg_idx, len(result.confidence_masks) - 1)
                bg_prob = result.confidence_masks[bg_idx].numpy_view()
                if bg_prob.ndim == 3:
                    bg_prob = bg_prob[:, :, 0]
                bg_prob = bg_prob.astype(np.float32)

                # So sánh xác suất lớp chủ thể mạnh nhất (tóc/da/áo/phụ kiện) với nền:
                # P_fg = max(P_c) / (max(P_c) + P_bg)
                # -> đảm bảo P_fg >= 0.5 khi và chỉ khi argmax != background, loại bỏ
                # lỗi cộng dồn đuôi softmax gây đốm giả trên bóng tường.
                fg_max = np.zeros_like(bg_prob, dtype=np.float32)
                for idx_c, cmask in enumerate(result.confidence_masks):
                    if idx_c == bg_idx:
                        continue
                    arr = cmask.numpy_view()
                    if arr.ndim == 3:
                        arr = arr[:, :, 0]
                    fg_max = np.maximum(fg_max, arr.astype(np.float32, copy=False))
                fg_prob = fg_max / (fg_max + bg_prob + 1e-6)
                return np.clip(fg_prob, 0.0, 1.0)

        segmenter = self._get_mp_segmenter()
        result = segmenter.segment(mp_image)
        if not result.confidence_masks:
            return np.zeros(small_bgr.shape[:2], dtype=np.float32)

        idx = min(self._mp_selfie_idx, len(result.confidence_masks) - 1)
        mask = result.confidence_masks[idx].numpy_view()
        # Một số phiên bản trả về shape (H, W, 1), ép về 2 chiều (H, W)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        return np.clip(mask.astype(np.float32), 0.0, 1.0)

    def _segment_face_mediapipe(
        self,
        small_bgr: np.ndarray,
        orig_w: int,
        orig_h: int,
        mp_model: str = "selfie",
    ) -> tuple[np.ndarray, dict]:
        """
        Tách vùng khuôn mặt (bao lồi từ các điểm mốc viền mặt) và lấy tọa độ
        hai mắt + mũi trên hệ tọa độ khung hình gốc (orig_w, orig_h).
        Khi dùng mp_model="multiclass": trừ bỏ tóc mái/hậu cảnh che trán để hiệu ứng
        mặt (nhất là làm mịn da) không làm mờ lây sang tóc.
        """
        sh, sw = small_bgr.shape[:2]
        mask_small = np.zeros((sh, sw), dtype=np.float32)
        face_points = _empty_face_points()

        landmarker = self._get_mp_face_landmarker()
        rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        if not result.face_landmarks:
            return mask_small, face_points

        landmarks = result.face_landmarks[0]

        # Tạo mặt nạ vùng mặt bằng đa giác bao lồi (Convex Hull) trên viền khuôn mặt
        oval_pts = np.array(
            [[int(landmarks[i].x * sw), int(landmarks[i].y * sh)] for i in _FACE_OVAL_INDICES],
            dtype=np.int32,
        )
        hull = cv2.convexHull(oval_pts)
        cv2.fillConvexPoly(mask_small, hull, 1.0)

        # Khi có mô hình đa lớp: loại trừ phần tóc mái che trán và khe nền sát mép bao lồi
        if mp_model == "multiclass":
            mc_seg = self._get_mp_multiclass_segmenter()
            if mc_seg is not None:
                mc_res = mc_seg.segment(mp_image)
                if mc_res.confidence_masks and len(mc_res.confidence_masks) > max(
                    self._mp_multiclass_bg_idx, self._mp_multiclass_hair_idx
                ):
                    bg_p = mc_res.confidence_masks[self._mp_multiclass_bg_idx].numpy_view()
                    hair_p = mc_res.confidence_masks[self._mp_multiclass_hair_idx].numpy_view()
                    if bg_p.ndim == 3:
                        bg_p = bg_p[:, :, 0]
                    if hair_p.ndim == 3:
                        hair_p = hair_p[:, :, 0]
                    occluded = (hair_p > 0.55) | (bg_p > 0.65)
                    # Chỉ cắt tóc/nền nếu vẫn giữ được phần lớn vùng mặt (tránh mất mặt trên ảnh tổng hợp)
                    carved = np.where(occluded, 0.0, mask_small).astype(np.float32)
                    if float(carved.sum()) > 0.35 * float(mask_small.sum()):
                        mask_small = carved

        # Tính tâm 2 mắt và đầu mũi theo kích thước ảnh gốc (orig_w, orig_h)
        eye_a = (
            int(round(((landmarks[_EYE_A_INDICES[0]].x + landmarks[_EYE_A_INDICES[1]].x) * 0.5) * orig_w)),
            int(round(((landmarks[_EYE_A_INDICES[0]].y + landmarks[_EYE_A_INDICES[1]].y) * 0.5) * orig_h)),
        )
        eye_b = (
            int(round(((landmarks[_EYE_B_INDICES[0]].x + landmarks[_EYE_B_INDICES[1]].x) * 0.5) * orig_w)),
            int(round(((landmarks[_EYE_B_INDICES[0]].y + landmarks[_EYE_B_INDICES[1]].y) * 0.5) * orig_h)),
        )
        # Sắp xếp sao cho left_eye luôn nằm bên trái trên khung hình (x_L <= x_R)
        left_eye, right_eye = (eye_a, eye_b) if eye_a[0] <= eye_b[0] else (eye_b, eye_a)

        nose = (
            int(round(landmarks[_NOSE_TIP_INDEX].x * orig_w)),
            int(round(landmarks[_NOSE_TIP_INDEX].y * orig_h)),
        )

        xs = [int(landmarks[i].x * orig_w) for i in _FACE_OVAL_INDICES]
        ys = [int(landmarks[i].y * orig_h) for i in _FACE_OVAL_INDICES]
        x_min, x_max = max(0, min(xs)), min(orig_w - 1, max(xs))
        y_min, y_max = max(0, min(ys)), min(orig_h - 1, max(ys))

        face_points = {
            "left_eye": left_eye,
            "right_eye": right_eye,
            "nose": nose,
            "face_box": (x_min, y_min, max(1, x_max - x_min), max(1, y_max - y_min)),
            "detected": True,
        }
        return mask_small, face_points

    # -----------------------------------------------------------------
    # NHÁNH 2: CỔ ĐIỂN ĐỐI CHỨNG (MOG2 + MÀU DA HSV/YCrCb + HAAR)
    # -----------------------------------------------------------------

    def _segment_person_classical(self, small_bgr: np.ndarray) -> np.ndarray:
        """
        Tách người bằng phương pháp cổ điển:
        - Trừ nền thích nghi MOG2 phát hiện vùng chủ thể khác với nền tĩnh.
        - Kết hợp (hợp) với phân ngưỡng màu da HSV ∩ YCrCb để giữ vùng mặt/tay khi đứng yên.
        """
        # Bước 1: Trừ nền thích nghi MOG2
        fg_u8 = self._bg_subtractor.apply(small_bgr)
        mog2_mask = (fg_u8 > 127).astype(np.float32)

        # Bước 2: Phân ngưỡng màu da trên không gian HSV và YCrCb
        skin_mask = detect_skin_mask(small_bgr)

        # Hợp hai mặt nạ: vừa bắt chuyển động cơ thể vừa giữ vùng da mặt/tay
        return np.maximum(mog2_mask, skin_mask)

    def _segment_face_classical(
        self,
        small_bgr: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
    ) -> tuple[np.ndarray, dict]:
        """
        Tách mặt cổ điển: Haar Cascade định vị khung mặt kết hợp màu da HSV/YCrCb.
        Nếu Haar không bắt được mặt, dự phòng lấy vùng liên thông màu da lớn nhất.
        """
        sh, sw = small_bgr.shape[:2]
        mask_small = np.zeros((sh, sw), dtype=np.float32)
        face_points = _empty_face_points()

        skin_mask = detect_skin_mask(small_bgr)
        faces = ()
        if self._face_cascade is not None:
            gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = self._face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(24, 24),
            )

        box = None
        if len(faces) > 0:
            # Chọn khuôn mặt có diện tích lớn nhất trong khung hình
            x, y, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            box = (int(x), int(y), int(fw), int(fh))

            # Vẽ hình elip bao khuôn mặt và tăng cường cùng vùng da bên trong
            ellipse_mask = np.zeros((sh, sw), dtype=np.float32)
            center = (int(x + fw * 0.5), int(y + fh * 0.5))
            axes = (max(1, int(fw * 0.48)), max(1, int(fh * 0.55)))
            cv2.ellipse(ellipse_mask, center, axes, 0, 0, 360, 1.0, -1)

            # Giữ phần giao màu da hoặc hình elip khuôn mặt để che mặt ổn định
            skin_in_box = ellipse_mask * skin_mask
            mask_small = skin_in_box if float(skin_in_box.sum()) > 0.25 * float(ellipse_mask.sum()) else ellipse_mask
        else:
            # Nhánh thuần màu da HSV ∩ YCrCb: làm sạch nhẹ rồi tìm vùng liên thông lớn nhất
            skin_u8 = (skin_mask > 0.5).astype(np.uint8) * 255
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            skin_clean = cv2.morphologyEx(skin_u8, cv2.MORPH_OPEN, k3)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skin_clean, connectivity=8)
            min_area = int(sw * sh * 0.015)
            best_idx = -1
            best_area = 0
            for idx in range(1, num_labels):
                area = int(stats[idx, cv2.CC_STAT_AREA])
                if area >= min_area and area > best_area:
                    best_area = area
                    best_idx = idx
            if best_idx > 0:
                mask_small = (labels == best_idx).astype(np.float32)
                x = int(stats[best_idx, cv2.CC_STAT_LEFT])
                y = int(stats[best_idx, cv2.CC_STAT_TOP])
                fw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
                fh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
                box = (x, y, fw, fh)

        if box is not None:
            # Quy đổi khung mặt từ ảnh thu gọn về hệ tọa độ khung hình gốc
            inv = 1.0 / scale
            ox = int(round(box[0] * inv))
            oy = int(round(box[1] * inv))
            ow = max(1, int(round(box[2] * inv)))
            oh = max(1, int(round(box[3] * inv)))

            # Ước lượng gần đúng vị trí 2 mắt và mũi theo tỷ lệ nhân trắc học khuôn mặt
            face_points = {
                "left_eye": (int(ox + ow * 0.30), int(oy + oh * 0.38)),
                "right_eye": (int(ox + ow * 0.70), int(oy + oh * 0.38)),
                "nose": (int(ox + ow * 0.50), int(oy + oh * 0.58)),
                "face_box": (
                    max(0, ox),
                    max(0, oy),
                    min(orig_w - max(0, ox), ow),
                    min(orig_h - max(0, oy), oh),
                ),
                "detected": True,
            }

        return mask_small, face_points

    # -----------------------------------------------------------------
    # HÀM CHÍNH MODULE 2
    # -----------------------------------------------------------------

    def segment(
        self,
        frame_bgr: np.ndarray,
        roi: str = "background",
        method: str = "mediapipe",
        refine: bool = True,
        ema_alpha: float = 0.6,
        open_size: int = 5,
        close_size: int = 9,
        blur_size: int = 11,
        source_id: str = "",
        mp_model: str | None = None,
        rescue_objects: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        Tách mặt nạ cho vùng ROI và chạy chuỗi tinh chỉnh (nếu refine=True).

        Chuỗi tinh chỉnh đã sửa lỗi đảo hình thái học cho ROI hậu cảnh:
        - Luôn lọc hình thái học (Hysteresis -> Opening -> Closing) và Fast Guided Filter
          trên mặt nạ chủ thể (người/mặt) để không ăn mòn tay/tóc/đồ vật cầm trên tay.
        - Chỉ đảo (1 - mask) sau cùng khi ROI là "background".
        - Cuối cùng áp dụng Motion-Adaptive EMA để vừa chống rung biên tĩnh vừa bám kịp cử động tay.

        Trả về bộ ba (raw_mask, refined_mask, face_points):
            - raw_mask:     Mặt nạ thô float32 [0, 1], kích thước (H, W).
            - refined_mask: Mặt nạ sau tinh chỉnh, kích thước (H, W), float32 [0, 1].
            - face_points:  Từ điển tọa độ {left_eye, right_eye, nose, face_box, detected}.
        """
        if roi not in ROIS:
            raise ValueError(f"ROI không hợp lệ: {roi}. Chỉ hỗ trợ {ROIS}")
        if method not in METHODS:
            raise ValueError(f"Phương pháp tách vùng không hợp lệ: {method}. Chỉ hỗ trợ {METHODS}")

        active_mp_model = self.mp_model if mp_model is None else mp_model
        if active_mp_model not in MP_MODELS:
            raise ValueError(
                f"Mô hình MediaPipe không hợp lệ: {active_mp_model}. Chỉ hỗ trợ {MP_MODELS}"
            )

        h, w = frame_bgr.shape[:2]

        # Tự động đặt lại trạng thái EMA khi đổi độ phân giải, nguồn, phương pháp, mô hình hoặc ROI
        current_key = (h, w, method, active_mp_model, roi, str(source_id))
        if current_key != self._state_key:
            self.prev_mask = None
            self._reset_landmark_filters()
            if self._state_key is not None and (
                self._state_key[0:2] != (h, w) or self._state_key[5] != str(source_id)
            ):
                # Đổi độ phân giải hoặc nguồn video -> làm mới mô hình nền MOG2 và nền tĩnh
                self._reset_bg_reference()
                self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                    history=300,
                    varThreshold=36,
                    detectShadows=False,
                )
            self._state_key = current_key

        # Bước 1: Thu gọn ảnh để suy luận mặt nạ nhanh trên CPU (đặc biệt ở 1280x720)
        small_bgr, scale = self._downscale_for_infer(frame_bgr)
        face_points = _empty_face_points()

        # Bước 2: Tạo mặt nạ chủ thể thô (luôn giữ ngữ nghĩa 1 = chủ thể trước khi tinh chỉnh)
        if method == "mediapipe":
            if roi == "face":
                subject_small, face_points = self._segment_face_mediapipe(
                    small_bgr, w, h, mp_model=active_mp_model
                )
            else:
                subject_small = self._segment_person_mediapipe(small_bgr, mp_model=active_mp_model)
        else:
            if roi == "face":
                subject_small, face_points = self._segment_face_classical(small_bgr, w, h, scale)
            else:
                subject_small = self._segment_person_classical(small_bgr)

        # Làm mượt điểm mốc khuôn mặt bằng One-Euro Filter khi bật tinh chỉnh
        if roi == "face":
            face_points = self._smooth_face_points(face_points, enabled=refine)

        # Mặt nạ thô đúng theo ROI yêu cầu (đảo 1 - subject khi ROI là background)
        raw_small = (1.0 - subject_small) if roi == "background" else subject_small

        # Nội suy tuyến tính mặt nạ thô về đúng kích thước gốc (W, H)
        if raw_small.shape[:2] != (h, w):
            raw_mask = cv2.resize(raw_small, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            raw_mask = raw_small.copy()
        raw_mask = np.clip(raw_mask.astype(np.float32), 0.0, 1.0)

        # Bước 3: Chuỗi tinh chỉnh mặt nạ trên vùng chủ thể -> đảo ROI nền sau cùng -> EMA
        if not refine:
            # Khi tắt tinh chỉnh: đặt lại prev_mask để lần bật lại không bị bóng ma cũ
            self.prev_mask = None
            return raw_mask, raw_mask.copy(), face_points

        # Chạy hình thái học trên ảnh thu gọn với kernel co giãn tỷ lệ để không ăn mòn tay/ngón ở 720p
        work_w = small_bgr.shape[1]
        k_ratio = work_w / 640.0
        eff_open = _to_odd(max(3, int(round(open_size * k_ratio))), minimum=3)
        eff_close = _to_odd(max(3, int(round(close_size * k_ratio))), minimum=3)

        # Nhánh MediaPipe tận dụng xác suất mềm bằng phân ngưỡng trễ 2 mức (giữ tóc & tay/vật liên thông)
        low_thr = 0.28 if (method == "mediapipe" and roi != "face") else None
        morph_subject = refine_morphology(
            subject_small,
            open_size=eff_open,
            close_size=eff_close,
            threshold=0.50,
            low_threshold=low_thr,
        )

        # Khôi phục vật cầm tay (chuột, điện thoại...) chạm cơ thể dựa trên nền tĩnh có cổng
        if rescue_objects and method == "mediapipe" and roi != "face":
            if self._bg_ref_frames >= 8 and self._bg_ref_lab is not None and self._bg_ref_valid is not None:
                morph_subject = rescue_connected_objects(
                    small_bgr,
                    morph_subject,
                    self._bg_ref_lab,
                    self._bg_ref_valid,
                )
            self._update_bg_reference(small_bgr, np.maximum(subject_small, morph_subject))

        # Kết hợp mặt nạ hình thái học sạch với xác suất mềm ở dải biên hẹp, rồi chạy Color Guided Filter 3 kênh
        if method == "mediapipe" and roi != "face":
            k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            m_u8 = (morph_subject > 0.5).astype(np.uint8)
            edge_ring = (cv2.dilate(m_u8, k_ring) - cv2.erode(m_u8, k_ring)) > 0
            soft_seed = np.where(
                edge_ring,
                0.5 * morph_subject + 0.5 * subject_small,
                morph_subject,
            ).astype(np.float32)

            # Ở 720p trở lên, áp hệ số Color Guided Filter lên ảnh dẫn 0.5x (640x360) giúp biên sắc hơn 2x
            target_guide = (
                cv2.resize(frame_bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                if w >= 960
                else None
            )
            guided_out = guided_filter_mask(
                small_bgr,
                soft_seed,
                radius=2,
                eps=2.0e-2,
                target_bgr=target_guide,
            )
            # Giữ lõi trong (1.0) và nền ngoài (0.0) hoàn toàn sạch không mờ đục
            inner_core = cv2.erode(m_u8, k_ring) > 0
            outer_bg = cv2.dilate(m_u8, k_ring) == 0
            if guided_out.shape[:2] != (small_bgr.shape[0], small_bgr.shape[1]):
                gh, gw = guided_out.shape[:2]
                inner_core = cv2.resize(inner_core.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
                outer_bg = cv2.resize(outer_bg.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
            guided_out = np.where(inner_core, 1.0, np.where(outer_bg, 0.0, guided_out)).astype(np.float32)

            if guided_out.shape[:2] != (h, w):
                soft_subject = cv2.resize(guided_out, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                soft_subject = guided_out
            soft_subject = np.clip(soft_subject.astype(np.float32), 0.0, 1.0)
        else:
            # Với mặt (Convex Hull) hoặc nhánh cổ điển: dùng Guided Filter nhẹ + Feather mềm
            guided_small = guided_filter_mask(
                small_bgr,
                morph_subject,
                radius=3,
                eps=5e-3,
                target_bgr=None,
            )
            eff_blur = _to_odd(max(3, int(round(blur_size * k_ratio))), minimum=3)
            soft_small = feather_mask(guided_small, blur_size=eff_blur)
            if soft_small.shape[:2] != (h, w):
                soft_subject = cv2.resize(soft_small, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                soft_subject = soft_small
            soft_subject = np.clip(soft_subject.astype(np.float32), 0.0, 1.0)

        # Đảo mặt nạ SAU KHI tinh chỉnh trên chủ thể để ROI hậu cảnh & ROI người đối xứng chính xác
        soft_mask = (1.0 - soft_subject) if roi == "background" else soft_subject

        refined_mask = smooth_mask_ema(
            soft_mask,
            self.prev_mask,
            alpha=ema_alpha,
            adaptive=True,
        )
        self.prev_mask = refined_mask
        return raw_mask, refined_mask, face_points

    def close(self) -> None:
        """Giải phóng tài nguyên mô hình MediaPipe khi đóng ứng dụng."""
        if self._mp_segmenter is not None:
            self._mp_segmenter.close()
            self._mp_segmenter = None
        if self._mp_multiclass_segmenter is not None:
            self._mp_multiclass_segmenter.close()
            self._mp_multiclass_segmenter = None
        if self._mp_face_landmarker is not None:
            self._mp_face_landmarker.close()
            self._mp_face_landmarker = None
