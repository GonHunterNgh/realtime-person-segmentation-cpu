"""
Module 1: Thu nhận luồng video và tiền xử lý khung hình (Capture & Preprocess).

Nhiệm vụ chính theo đề cương:
- Mở Webcam hoặc tệp video mẫu (tự động phát lặp lại khi hết video).
- Lật ngang khung hình (mirror) để tạo cảm giác tự nhiên như soi gương.
- Chuẩn hóa kích thước ảnh về 640x480 hoặc 1280x720.
- Tùy chọn tiền xử lý cân bằng sáng CLAHE nhẹ trên kênh L (không gian màu LAB)
  cho trường hợp phòng thiếu sáng hoặc ngược sáng mà không làm lệch màu da.
"""

from pathlib import Path
import sys
import cv2
import numpy as np


# Hai mức độ phân giải chuẩn theo yêu cầu đề cương
RESOLUTIONS = {
    "640x480": (640, 480),
    "1280x720": (1280, 720),
}


def apply_clahe_lab(
    frame_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Cân bằng sáng cục bộ bằng CLAHE trên kênh độ sáng L trong không gian màu LAB.

    Lý do dùng không gian LAB thay vì BGR:
    - Kênh L chứa riêng thông tin độ sáng (Lightness), còn kênh A và B chứa sắc độ màu.
    - Chỉ cân bằng kênh L giúp cải thiện vùng tối/ngược sáng mà không làm sai lệch màu da.
    """
    # Bước 1: Chuyển ảnh BGR (chuẩn OpenCV) sang không gian màu LAB
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Bước 2: Áp dụng CLAHE (Contrast Limited Adaptive Histogram Equalization) lên kênh L
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    # Bước 3: Ghép lại 3 kênh và chuyển ngược từ LAB về BGR
    merged_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def preprocess_frame(
    frame_bgr: np.ndarray,
    size: tuple[int, int] = (640, 480),
    mirror: bool = True,
    enable_clahe: bool = False,
) -> np.ndarray:
    """
    Tiền xử lý 1 khung hình đầu vào: lật ngang, chuẩn hóa kích thước và cân bằng sáng.

    Tham số:
        frame_bgr: Ảnh đầu vào định dạng BGR (uint8).
        size: Kích thước chuẩn (width, height), ví dụ (640, 480) hoặc (1280, 720).
        mirror: True để lật ngang như gương (cv2.flip mã 1).
        enable_clahe: True để bật cân bằng sáng CLAHE cho phòng thiếu sáng/ngược sáng.
    """
    result = frame_bgr

    # Bước 1: Lật ngang ảnh theo trục dọc (flipCode = 1)
    if mirror:
        result = cv2.flip(result, 1)

    # Bước 2: Đưa khung hình về đúng kích thước (width, height)
    target_w, target_h = int(size[0]), int(size[1])
    h, w = result.shape[:2]
    if (w, h) != (target_w, target_h):
        # Thu nhỏ dùng INTER_AREA (ít răng cưa), phóng to dùng INTER_LINEAR (mượt và nhanh)
        interp = cv2.INTER_AREA if (target_w < w or target_h < h) else cv2.INTER_LINEAR
        result = cv2.resize(result, (target_w, target_h), interpolation=interp)

    # Bước 3: Cân bằng sáng cục bộ CLAHE nếu bật chế độ hỗ trợ thiếu sáng
    if enable_clahe:
        result = apply_clahe_lab(result, clip_limit=2.0, tile_grid_size=(8, 8))

    return result


class VideoSource:
    """
    Quản lý nguồn video thống nhất cho cả Webcam và tệp video mẫu (.mp4, .avi).
    """

    def __init__(
        self,
        source: int | str | Path = 0,
        size: tuple[int, int] = (640, 480),
        mirror: bool = True,
        enable_clahe: bool = False,
        loop_video: bool = True,
    ):
        self.source = source
        self.size = (int(size[0]), int(size[1]))
        self.mirror = mirror
        self.enable_clahe = enable_clahe
        self.loop_video = loop_video

        self.cap: cv2.VideoCapture | None = None
        self.is_file: bool = False
        self._backend: int | None = None

    @staticmethod
    def _open_webcam_capture(index: int) -> tuple[cv2.VideoCapture, int]:
        """
        Mở webcam theo chỉ số. Trên Windows ưu tiên DirectShow (CAP_DSHOW) để tránh lỗi
        MSMF (_step >= minstep) khi đổi độ phân giải trong lúc luồng video đang chạy.
        """
        if sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap, int(cv2.CAP_DSHOW)
            cap.release()
        return cv2.VideoCapture(index), int(cv2.CAP_ANY)

    def open(self, source: int | str | Path | None = None) -> bool:
        """Mở nguồn video mới (đóng nguồn cũ nếu đang mở). Trả về True nếu mở thành công."""
        if source is not None:
            self.source = source

        self.release()

        # Phân biệt nguồn là tệp video hay chỉ số webcam (int)
        if isinstance(self.source, (str, Path)):
            self.is_file = True
            self._backend = None
            video_path = str(self.source)
            if not Path(video_path).exists():
                return False
            self.cap = cv2.VideoCapture(video_path)
        else:
            self.is_file = False
            self.cap, self._backend = self._open_webcam_capture(int(self.source))
            if self.cap.isOpened():
                # Gợi ý độ phân giải mong muốn cho webcam
                try:
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
                except cv2.error:
                    pass

        if not self.cap or not self.cap.isOpened():
            self.release()
            return False
        return True

    def is_opened(self) -> bool:
        """Kiểm tra nguồn video có đang mở sẵn sàng đọc khung hình không."""
        return self.cap is not None and self.cap.isOpened()

    def set_resolution(self, width: int, height: int) -> bool:
        """
        Đổi độ phân giải đầu ra (ví dụ 640x480 hoặc 1280x720).
        Trả về True nếu đổi thành công, False nếu mở lại webcam thất bại.
        """
        self.size = (int(width), int(height))
        if self.cap is not None and self.cap.isOpened() and not self.is_file:
            # Trên Windows với backend không phải DirectShow (ví dụ MSMF), mở lại capture
            # để driver cấp lại bộ đệm đúng stride, tránh lỗi cv2.error (_step >= minstep).
            if sys.platform.startswith("win") and self._backend != getattr(cv2, "CAP_DSHOW", None):
                return self.open(self.source)
            try:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
            except cv2.error:
                return False
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        """
        Đọc 1 khung hình và chạy qua bước tiền xử lý.
        Nếu đang đọc tệp video và đã đến cuối tệp, tự động tua về khung đầu tiên.
        """
        if not self.is_opened():
            return False, None

        try:
            ret, frame = self.cap.read()
        except cv2.error:
            return False, None

        # Khi đọc hết tệp video: tua về frame 0 để chạy thử lặp lại liên tục
        if not ret and self.is_file and self.loop_video:
            try:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
            except cv2.error:
                return False, None

        if not ret or frame is None or frame.size == 0:
            return False, None

        processed = preprocess_frame(
            frame,
            size=self.size,
            mirror=self.mirror,
            enable_clahe=self.enable_clahe,
        )
        return True, processed

    def release(self) -> None:
        """Giải phóng webcam hoặc tệp video."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
