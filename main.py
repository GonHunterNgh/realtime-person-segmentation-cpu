"""
Ứng dụng giao diện người dùng (CustomTkinter) cho đồ án cuối kỳ môn Xử lý ảnh số:
"Xây dựng hệ thống tách người, tinh chỉnh biên vùng tách và phủ hiệu ứng ảnh thời gian thực trên CPU"

Bố cục 2 cột trực tiếp (không qua màn hình chờ):
- Cột trái (~74%): Tiêu đề đồ án + thanh thông số thời gian thực, khung hiển thị video (toàn khung
  hoặc đối chứng 2×2), và góc thông tin Nhóm 23 + trạng thái ghim gọn ở cạnh dưới.
- Cột phải (~26%): Bảng điều khiển đầy đủ tiếng Việt (Nguồn vào, Độ phân giải, Tách vùng gồm
  MediaPipe Đa lớp / MediaPipe Nhanh / Cổ điển, Vùng chọn ROI, Hiệu ứng & Ảnh phủ, Tùy chọn
  tinh chỉnh/2×2/CLAHE, Thanh trượt cường độ & EMA α, nút Chụp ảnh & Xuất bộ 11 mẫu).

Cách chạy:
    python main.py                  # Mở trực tiếp Webcam (tự chuyển Video mẫu nếu không có cam)
    python main.py --demo           # Chạy trực tiếp bằng video mẫu assets/sample_test.mp4
    python main.py --video demo.mp4 # Mở tệp video cụ thể
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tkinter import filedialog

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from evaluate import DEFAULT_VIDEO_PATH, create_sample_video
from export_demo_samples import DEFAULT_OUT_DIR, export_11_effects_from_frame
from src import (
    EFFECTS_BY_ROI,
    EFFECT_LABELS,
    FPSCounter,
    MaskSegmenter,
    RESOLUTIONS,
    VideoSource,
    apply_effect,
    build_comparison_grid,
    get_sticker_preset,
    save_snapshot,
)


APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
SAMPLE_DIR = APP_DIR / "sample"
OUTPUTS_DIR = APP_DIR / "outputs"

# Tên đồ án chính thức làm tiêu đề cửa sổ và thanh đầu ứng dụng
PROJECT_TITLE = "Hệ thống tách người, tinh chỉnh biên và phủ hiệu ứng ảnh thời gian thực trên CPU"

# Hệ màu tối đồng nhất kiểu Optical Studio (nền matte slate, viền 1px mảnh, 1 màu nhấn Teal)
PALETTE = {
    "bg": "#0B0F14",
    "surface": "#121821",
    "well": "#18212E",
    "stage": "#080B10",
    "border": "#243041",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "accent": "#0F766E",
    "accent_hover": "#14B8A6",
    "accent_text": "#5EEAD4",
    "btn_muted": "#1E293B",
    "btn_muted_hover": "#2B3A50",
}

# Ánh xạ giữa nhãn nút bấm giao diện và (method, mp_model)
SEG_MODE_UI_TO_PAIR = {
    "MP Đa lớp": ("mediapipe", "multiclass"),
    "MP Nhanh": ("mediapipe", "selfie"),
    "Cổ điển": ("classical", "selfie"),
}
SEG_PAIR_TO_UI = {
    ("mediapipe", "multiclass"): "MP Đa lớp",
    ("mediapipe", "selfie"): "MP Nhanh",
    ("classical", "selfie"): "Cổ điển",
    ("classical", "multiclass"): "Cổ điển",
}

ROI_UI_TO_CODE = {"Mặt": "face", "Người": "person", "Nền": "background"}
ROI_CODE_TO_UI = {v: k for k, v in ROI_UI_TO_CODE.items()}

RES_UI_TO_CODE = {"640×480": "640x480", "1280×720": "1280x720"}
RES_CODE_TO_UI = {v: k for k, v in RES_UI_TO_CODE.items()}


class DigitalImageApp(ctk.CTk):
    """Cửa sổ chính của ứng dụng tách người và phủ hiệu ứng thời gian thực."""

    def __init__(self, args: argparse.Namespace):
        super().__init__()
        self.args = args

        # Cấu hình cửa sổ chính với tiêu đề đúng tên đồ án
        self.title(PROJECT_TITLE)
        self.geometry("1280x780")
        self.minsize(1020, 680)
        self.configure(fg_color=PALETTE["bg"])

        # Khởi tạo 4 module lõi trước để kiểm tra sẵn có mô hình multiclass
        init_size = RESOLUTIONS[args.resolution]
        self.video_source = VideoSource(
            source=0,
            size=init_size,
            mirror=True,
            enable_clahe=False,
            loop_video=True,
        )
        default_mp = args.mp_model
        self.segmenter = MaskSegmenter(infer_width=320, mp_model=default_mp)
        if default_mp == "multiclass" and not self.segmenter.has_multiclass_model():
            default_mp = "selfie"
            self.segmenter.mp_model = "selfie"
        self.fps_counter = FPSCounter(window_size=25)

        # Trạng thái cấu hình xử lý hiện tại
        self.source_mode: str = "Video mẫu" if (args.demo or args.video) else "Webcam"
        self.source_id: str = "init"
        self.resolution_key: str = args.resolution
        self.method_code: str = args.method
        self.mp_model_code: str = default_mp
        self.roi_code: str = args.roi

        # Chọn hiệu ứng mặc định hợp lệ theo ROI ban đầu
        roi_effects = EFFECTS_BY_ROI[self.roi_code]
        self.effect_code: str = args.effect if args.effect in roi_effects else roi_effects[0]

        # Ảnh nền & nhãn dán mặc định từ thư mục assets/
        self.bg_image: np.ndarray | None = None
        self.bg_name: str = "Mặc định"
        self.sticker_image: np.ndarray | None = None
        self.sticker_name: str = "Chưa nạp"
        self.sticker_scale: float = 2.3
        self.sticker_offset_y: float = 0.0
        self._load_default_assets()

        # Bộ đệm khung hình hiện tại phục vụ hiển thị, chụp ảnh và xuất 11 mẫu
        self._current_ctk_image: ctk.CTkImage | None = None
        self._last_raw_bgr: np.ndarray | None = None
        self._last_display_bgr: np.ndarray | None = None
        self._last_output_bgr: np.ndarray | None = None
        self._after_id: str | None = None
        self._frame_count: int = 0
        self._snapshot_saved: bool = False
        self._closing: bool = False

        # Dựng giao diện 2 cột và vào thẳng vòng lặp xử lý (không còn màn hình chờ)
        self._build_ui()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        if args.auto_close and args.auto_close > 0:
            self.after(int(args.auto_close * 1000), self._on_close)

        self._open_initial_source()
        self._after_id = self.after(20, self._update_frame)

    # =================================================================
    # 1. NẠP TÀI NGUYÊN MẶC ĐỊNH & DỰNG GIAO DIỆN 2 CỘT
    # =================================================================

    def _load_default_assets(self) -> None:
        """Tự động nạp sẵn 1 ảnh nền và 1 nhãn dán PNG có sẵn trong assets/."""
        for candidate in ("bg_office_modern.jpg", "bg_office.jpg"):
            default_bg = ASSETS_DIR / candidate
            if default_bg.exists():
                img = cv2.imread(str(default_bg), cv2.IMREAD_COLOR)
                if img is not None:
                    self.bg_image = img
                    self.bg_name = default_bg.name
                    break

        default_sticker = ASSETS_DIR / "glasses.png"
        if default_sticker.exists():
            img = cv2.imread(str(default_sticker), cv2.IMREAD_UNCHANGED)
            if img is not None:
                self.sticker_image = img
                self.sticker_name = default_sticker.name
                self.sticker_scale, self.sticker_offset_y = get_sticker_preset(default_sticker)

    def _build_ui(self) -> None:
        """Xây dựng bố cục 2 cột: Trái hiển thị video + góc Nhóm 23, Phải bảng điều khiển."""
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)

        # ---------------- CỘT TRÁI: KHU VỰC HIỂN THỊ VIDEO ----------------
        left_panel = ctk.CTkFrame(
            self,
            fg_color=PALETTE["surface"],
            border_width=1,
            border_color=PALETTE["border"],
            corner_radius=12,
        )
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(14, 7), pady=14)
        left_panel.grid_rowconfigure(1, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)

        # Thanh tiêu đề đồ án + thông số thời gian thực ở cạnh trên
        header_bar = ctk.CTkFrame(
            left_panel,
            fg_color=PALETTE["well"],
            border_width=1,
            border_color=PALETTE["border"],
            corner_radius=8,
            height=46,
        )
        header_bar.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 8))
        header_bar.grid_columnconfigure(0, weight=1)
        header_bar.grid_columnconfigure(1, weight=0)

        ctk.CTkLabel(
            header_bar,
            text="Tách người, tinh chỉnh biên & phủ hiệu ứng (CPU)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=PALETTE["text"],
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=(12, 8), pady=10)

        mono_font = "Menlo" if sys.platform == "darwin" else "Consolas"
        self.info_label = ctk.CTkLabel(
            header_bar,
            text="Đang khởi động...",
            font=ctk.CTkFont(family=mono_font, size=12, weight="bold"),
            text_color=PALETTE["accent_text"],
            anchor="e",
        )
        self.info_label.grid(row=0, column=1, sticky="e", padx=(8, 12), pady=10)

        # Khung chứa video (tắt propagate để ảnh không làm cửa sổ tự phình to)
        self.video_container = ctk.CTkFrame(
            left_panel,
            fg_color=PALETTE["stage"],
            border_width=1,
            border_color=PALETTE["border"],
            corner_radius=10,
        )
        self.video_container.grid(row=1, column=0, sticky="nsew", padx=12, pady=0)
        self.video_container.pack_propagate(False)

        self.video_label = ctk.CTkLabel(
            self.video_container,
            text="Đang mở nguồn hình ảnh...",
            font=ctk.CTkFont(size=14),
            text_color=PALETTE["muted"],
        )
        self.video_label.pack(expand=True, fill="both")

        # Thanh đáy: Góc trái ghim gọn Nhóm 23 (3 thành viên + môn học), bên phải hiển thị trạng thái
        footer_bar = ctk.CTkFrame(left_panel, fg_color="transparent")
        footer_bar.grid(row=2, column=0, sticky="ew", padx=12, pady=(8, 10))
        footer_bar.grid_columnconfigure(0, weight=0)
        footer_bar.grid_columnconfigure(1, weight=1)

        group_card = ctk.CTkFrame(
            footer_bar,
            fg_color=PALETTE["well"],
            border_width=1,
            border_color=PALETTE["border"],
            corner_radius=8,
        )
        group_card.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            group_card,
            text="Nhóm 23 · Xử lý ảnh số (DIPR430685) · GVHD: PGS.TS. Hoàng Văn Dũng",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=PALETTE["accent_text"],
            anchor="w",
        ).pack(anchor="w", padx=10, pady=(5, 0))

        ctk.CTkLabel(
            group_card,
            text="Trần Thiên Bảo (24110162)  ·  Hoa Vĩ Khang (24110240)  ·  Nguyễn Ngọc Thoại (24110342)",
            font=ctk.CTkFont(size=11),
            text_color=PALETTE["text"],
            anchor="w",
        ).pack(anchor="w", padx=10, pady=(1, 5))

        self.status_label = ctk.CTkLabel(
            footer_bar,
            text="Sẵn sàng xử lý thời gian thực.",
            font=ctk.CTkFont(size=11),
            text_color=PALETTE["muted"],
            anchor="e",
            justify="right",
        )
        self.status_label.grid(row=0, column=1, sticky="e", padx=(12, 2))

        # ---------------- CỘT PHẢI: BẢNG ĐIỀU KHIỂN ----------------
        right_panel = ctk.CTkFrame(
            self,
            width=332,
            fg_color=PALETTE["surface"],
            border_width=1,
            border_color=PALETTE["border"],
            corner_radius=12,
        )
        right_panel.grid(row=0, column=1, sticky="nsew", padx=(7, 14), pady=14)
        right_panel.grid_propagate(False)
        right_panel.grid_rowconfigure(1, weight=1)
        right_panel.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            right_panel,
            text="Điều khiển xử lý",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=PALETTE["text"],
            anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 4))

        controls = ctk.CTkScrollableFrame(right_panel, fg_color="transparent")
        controls.grid(row=1, column=0, sticky="nsew", padx=6, pady=0)

        seg_kwargs = {
            "height": 26,
            "fg_color": PALETTE["well"],
            "selected_color": PALETTE["accent"],
            "selected_hover_color": PALETTE["accent_hover"],
            "unselected_color": PALETTE["well"],
            "unselected_hover_color": PALETTE["btn_muted_hover"],
            "text_color": PALETTE["text"],
        }

        # Nguồn đầu vào
        self._add_section_title(controls, "Nguồn đầu vào")
        self.source_seg = ctk.CTkSegmentedButton(
            controls,
            values=["Webcam", "Video mẫu"],
            command=self._on_source_changed,
            **seg_kwargs,
        )
        self.source_seg.set(self.source_mode)
        self.source_seg.pack(fill="x", padx=6, pady=(0, 3))

        # Độ phân giải
        self._add_section_title(controls, "Độ phân giải")
        self.res_seg = ctk.CTkSegmentedButton(
            controls,
            values=["640×480", "1280×720"],
            command=self._on_resolution_changed,
            **seg_kwargs,
        )
        self.res_seg.set(RES_CODE_TO_UI[self.resolution_key])
        self.res_seg.pack(fill="x", padx=6, pady=(0, 3))

        # Phương pháp tách vùng (hỗ trợ cả MediaPipe Đa lớp 6-class & Selfie nhanh & Cổ điển)
        self._add_section_title(controls, "Phương pháp tách vùng")
        seg_values = (
            ["MP Đa lớp", "MP Nhanh", "Cổ điển"]
            if self.segmenter.has_multiclass_model()
            else ["MP Nhanh", "Cổ điển"]
        )
        self.method_seg = ctk.CTkSegmentedButton(
            controls,
            values=seg_values,
            command=self._on_method_changed,
            **seg_kwargs,
        )
        init_seg_ui = SEG_PAIR_TO_UI.get((self.method_code, self.mp_model_code), seg_values[0])
        self.method_seg.set(init_seg_ui if init_seg_ui in seg_values else seg_values[0])
        self.method_seg.pack(fill="x", padx=6, pady=(0, 3))

        # Vùng chọn (ROI)
        self._add_section_title(controls, "Vùng tác động (ROI)")
        self.roi_seg = ctk.CTkSegmentedButton(
            controls,
            values=["Mặt", "Người", "Nền"],
            command=self._on_roi_changed,
            **seg_kwargs,
        )
        self.roi_seg.set(ROI_CODE_TO_UI[self.roi_code])
        self.roi_seg.pack(fill="x", padx=6, pady=(0, 3))

        # Hiệu ứng & Ảnh phủ
        self._add_section_title(controls, "Hiệu ứng & Ảnh phủ")
        self.effect_menu = ctk.CTkOptionMenu(
            controls,
            height=28,
            fg_color=PALETTE["well"],
            button_color=PALETTE["accent"],
            button_hover_color=PALETTE["accent_hover"],
            text_color=PALETTE["text"],
            values=self._get_effect_labels_for_roi(self.roi_code),
            command=self._on_effect_changed,
        )
        self.effect_menu.set(EFFECT_LABELS[self.effect_code])
        self.effect_menu.pack(fill="x", padx=6, pady=(0, 4))

        self.load_asset_btn = ctk.CTkButton(
            controls,
            text="Nạp ảnh nền / nhãn dán...",
            height=26,
            fg_color=PALETTE["btn_muted"],
            hover_color=PALETTE["btn_muted_hover"],
            text_color=PALETTE["text"],
            border_width=1,
            border_color=PALETTE["border"],
            command=self._on_load_asset,
        )
        self.load_asset_btn.pack(fill="x", padx=6, pady=(0, 2))

        self.asset_info_label = ctk.CTkLabel(
            controls,
            text=f"Nền: {self.bg_name} · Nhãn: {self.sticker_name}",
            font=ctk.CTkFont(size=11),
            text_color=PALETTE["muted"],
            anchor="w",
        )
        self.asset_info_label.pack(fill="x", padx=8, pady=(0, 3))

        # Tinh chỉnh & Hiển thị
        self._add_section_title(controls, "Tinh chỉnh & Hiển thị")
        chk_kwargs = {
            "checkbox_width": 17,
            "checkbox_height": 17,
            "font": ctk.CTkFont(size=12),
            "text_color": PALETTE["text"],
            "fg_color": PALETTE["accent"],
            "hover_color": PALETTE["accent_hover"],
            "border_color": PALETTE["border"],
        }

        self.refine_var = ctk.BooleanVar(value=True)
        self.refine_chk = ctk.CTkCheckBox(
            controls,
            text="Tinh chỉnh biên & ổn định Mask",
            variable=self.refine_var,
            **chk_kwargs,
        )
        self.refine_chk.pack(anchor="w", padx=6, pady=2)

        self.grid_var = ctk.BooleanVar(value=not self.args.no_grid)
        self.grid_chk = ctk.CTkCheckBox(
            controls,
            text="Hiển thị đối chứng 2×2",
            variable=self.grid_var,
            **chk_kwargs,
        )
        self.grid_chk.pack(anchor="w", padx=6, pady=2)

        self.clahe_var = ctk.BooleanVar(value=False)
        self.clahe_chk = ctk.CTkCheckBox(
            controls,
            text="Cân bằng sáng CLAHE (thiếu sáng)",
            variable=self.clahe_var,
            command=self._on_clahe_toggled,
            **chk_kwargs,
        )
        self.clahe_chk.pack(anchor="w", padx=6, pady=(2, 3))

        # Thanh trượt tham số
        self._add_section_title(controls, "Tham số tinh chỉnh")
        slider_kwargs = {
            "progress_color": PALETTE["accent"],
            "button_color": PALETTE["accent_text"],
            "button_hover_color": "#99F6E4",
            "fg_color": PALETTE["well"],
        }

        self.intensity_var = ctk.DoubleVar(value=0.75)
        self.intensity_label = ctk.CTkLabel(
            controls,
            text="Cường độ hiệu ứng: 0.75",
            font=ctk.CTkFont(size=12),
            text_color=PALETTE["text"],
            anchor="w",
        )
        self.intensity_label.pack(fill="x", padx=6, pady=(0, 1))
        self.intensity_slider = ctk.CTkSlider(
            controls,
            from_=0.0,
            to=1.0,
            number_of_steps=100,
            variable=self.intensity_var,
            command=self._on_intensity_changed,
            **slider_kwargs,
        )
        self.intensity_slider.pack(fill="x", padx=6, pady=(0, 3))

        self.ema_var = ctk.DoubleVar(value=0.60)
        self.ema_label = ctk.CTkLabel(
            controls,
            text="Độ mượt EMA (α): 0.60",
            font=ctk.CTkFont(size=12),
            text_color=PALETTE["text"],
            anchor="w",
        )
        self.ema_label.pack(fill="x", padx=6, pady=(0, 1))
        self.ema_slider = ctk.CTkSlider(
            controls,
            from_=0.10,
            to=1.00,
            number_of_steps=90,
            variable=self.ema_var,
            command=self._on_ema_changed,
            **slider_kwargs,
        )
        self.ema_slider.pack(fill="x", padx=6, pady=(0, 2))

        # Hai nút thao tác ghim cố định ở đáy bảng điều khiển
        action_row = ctk.CTkFrame(right_panel, fg_color="transparent")
        action_row.grid(row=2, column=0, sticky="ew", padx=12, pady=(6, 12))
        action_row.grid_columnconfigure(0, weight=1)
        action_row.grid_columnconfigure(1, weight=1)

        self.capture_btn = ctk.CTkButton(
            action_row,
            text="Chụp ảnh",
            height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=PALETTE["accent"],
            hover_color=PALETTE["accent_hover"],
            text_color="#FFFFFF",
            command=self.capture_snapshot,
        )
        self.capture_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.export_11_btn = ctk.CTkButton(
            action_row,
            text="Xuất 11 mẫu",
            height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=PALETTE["btn_muted"],
            hover_color=PALETTE["btn_muted_hover"],
            text_color=PALETTE["text"],
            border_width=1,
            border_color=PALETTE["border"],
            command=self.export_all_11_samples,
        )
        self.export_11_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0))

    @staticmethod
    def _add_section_title(parent: ctk.CTkBaseClass, text: str) -> None:
        """Thêm tiêu đề rõ ràng cho từng nhóm điều khiển."""
        ctk.CTkLabel(
            parent,
            text=text,
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=PALETTE["muted"],
            anchor="w",
        ).pack(fill="x", padx=6, pady=(3, 1))

    @staticmethod
    def _get_effect_labels_for_roi(roi_code: str) -> list[str]:
        """Lấy danh sách tên hiệu ứng tiếng Việt tương ứng với vùng ROI đang chọn."""
        return [EFFECT_LABELS[code] for code in EFFECTS_BY_ROI[roi_code]]

    # =================================================================
    # 2. QUẢN LÝ NGUỒN VIDEO (WEBCAM / VIDEO MẪU + DỰ PHÒNG KHÔNG CRASH)
    # =================================================================

    def _ensure_demo_video(self) -> Path:
        """Tạo sẵn assets/sample_test.mp4 nếu chưa có để dùng ngay làm video demo."""
        if not DEFAULT_VIDEO_PATH.exists():
            create_sample_video(video_path=DEFAULT_VIDEO_PATH, gt_dir=None, num_frames=50)
        return DEFAULT_VIDEO_PATH

    def _open_video_file(self, path: Path, note: str | None = None) -> bool:
        """Mở tệp video, tắt lật gương và đặt lại trạng thái EMA/FPS."""
        self.video_source.mirror = False
        ok = self.video_source.open(path)
        if ok:
            self.source_mode = "Video mẫu"
            self.source_seg.set("Video mẫu")
            self.source_id = f"file:{path.name}"
            self.segmenter.reset()
            self.fps_counter.reset()
            self.status_label.configure(text=note or f"Đang phát video: {path.name}")
            return True
        self.status_label.configure(text=f"Không thể mở tệp video: {path}")
        return False

    def _open_webcam(self) -> bool:
        """Thử mở Webcam; nếu máy không có webcam/chưa cấp quyền thì tự chuyển sang Video mẫu."""
        self.video_source.mirror = True
        if self.video_source.open(0):
            ok, frame = self.video_source.read()
            if ok and frame is not None:
                self.source_mode = "Webcam"
                self.source_seg.set("Webcam")
                self.source_id = "webcam:0"
                self.segmenter.reset()
                self.fps_counter.reset()
                self.status_label.configure(text="Đã kết nối Webcam.")
                return True
            self.video_source.release()

        demo_path = self._ensure_demo_video()
        return self._open_video_file(
            demo_path,
            note="Không mở được Webcam — đã chuyển sang Video mẫu.",
        )

    def _open_initial_source(self) -> None:
        """Mở nguồn video ban đầu dựa theo tham số dòng lệnh."""
        if self.args.video:
            path = Path(self.args.video)
            if path.exists():
                self._open_video_file(path)
                return
            self.status_label.configure(text=f"Không tìm thấy {path} — chuyển sang Video mẫu.")
            self._open_video_file(self._ensure_demo_video())
        elif self.args.demo:
            self._open_video_file(self._ensure_demo_video())
        else:
            self._open_webcam()

    # =================================================================
    # 3. XỬ LÝ SỰ KIỆN TỪ BẢNG ĐIỀU KHIỂN
    # =================================================================

    def _on_source_changed(self, value: str) -> None:
        if value == "Webcam":
            self._open_webcam()
            return

        self._ensure_demo_video()
        file_path = filedialog.askopenfilename(
            title="Chọn tệp video mẫu (.mp4, .avi)",
            initialdir=str(SAMPLE_DIR if SAMPLE_DIR.is_dir() else ASSETS_DIR),
            filetypes=[("Tệp video", "*.mp4 *.avi *.mov *.mkv"), ("Tất cả tệp", "*.*")],
        )
        if file_path:
            self._open_video_file(Path(file_path))
        else:
            self._open_video_file(
                DEFAULT_VIDEO_PATH,
                note=f"Đang phát video mẫu: {DEFAULT_VIDEO_PATH.name}",
            )

    def _on_resolution_changed(self, value: str) -> None:
        self.resolution_key = RES_UI_TO_CODE[value]
        w, h = RESOLUTIONS[self.resolution_key]
        ok = self.video_source.set_resolution(w, h)
        self.fps_counter.reset()
        if ok:
            self.status_label.configure(text=f"Đã chuyển độ phân giải {value}.")
            return

        recovered = self._open_webcam()
        if not recovered:
            self.status_label.configure(text=f"Lỗi đổi độ phân giải {value} trên webcam.")
        elif self.video_source.is_file:
            self.status_label.configure(text=f"Lỗi mở lại webcam {value} — chuyển sang Video mẫu.")
        else:
            self.status_label.configure(text=f"Đã phục hồi webcam ở {value}.")

    def _on_method_changed(self, value: str) -> None:
        method_code, mp_model_code = SEG_MODE_UI_TO_PAIR[value]
        self.method_code = method_code
        self.mp_model_code = mp_model_code
        self.segmenter.mp_model = mp_model_code
        self.fps_counter.reset()
        self.status_label.configure(text=f"Đã chuyển tách vùng: {value}.")

    def _on_roi_changed(self, value: str) -> None:
        self.set_roi(ROI_UI_TO_CODE[value])

    def set_roi(self, roi_code: str) -> None:
        """Đổi vùng ROI và tự động cập nhật danh sách hiệu ứng tương ứng trong dropdown."""
        self.roi_code = roi_code
        self.roi_seg.set(ROI_CODE_TO_UI[roi_code])

        effect_codes = EFFECTS_BY_ROI[roi_code]
        labels = [EFFECT_LABELS[code] for code in effect_codes]
        self.effect_menu.configure(values=labels)

        self.effect_code = effect_codes[0]
        self.effect_menu.set(labels[0])

    def _on_effect_changed(self, label: str) -> None:
        for code in EFFECTS_BY_ROI[self.roi_code]:
            if EFFECT_LABELS[code] == label:
                self.effect_code = code
                break

    def _on_load_asset(self) -> None:
        """Mở hộp thoại chọn ảnh nền (JPG/PNG) hoặc nhãn dán trong suốt (PNG RGBA)."""
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh nền hoặc nhãn dán PNG",
            initialdir=str(ASSETS_DIR),
            filetypes=[("Hình ảnh", "*.png *.jpg *.jpeg *.webp"), ("Tất cả tệp", "*.*")],
        )
        if not file_path:
            return

        path = Path(file_path)
        img_raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img_raw is None:
            self.status_label.configure(text=f"Không đọc được tệp ảnh: {path.name}")
            return

        has_alpha = img_raw.ndim == 3 and img_raw.shape[2] == 4
        if self.roi_code == "face" or (self.roi_code == "person" and has_alpha):
            self.sticker_image = img_raw
            self.sticker_name = path.name
            self.sticker_scale, self.sticker_offset_y = get_sticker_preset(path)
            self.set_roi("face")
            self.effect_code = "face_sticker"
            self.effect_menu.set(EFFECT_LABELS["face_sticker"])
            self.status_label.configure(text=f"Đã nạp nhãn dán: {path.name}")
        else:
            bg_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bg_bgr is not None:
                self.bg_image = bg_bgr
                self.bg_name = path.name
                self.set_roi("background")
                self.effect_code = "bg_replace"
                self.effect_menu.set(EFFECT_LABELS["bg_replace"])
                self.status_label.configure(text=f"Đã nạp ảnh nền: {path.name}")

        self.asset_info_label.configure(text=f"Nền: {self.bg_name} · Nhãn: {self.sticker_name}")

    def _on_clahe_toggled(self) -> None:
        enabled = bool(self.clahe_var.get())
        self.video_source.enable_clahe = enabled
        state_text = "Bật" if enabled else "Tắt"
        self.status_label.configure(text=f"Cân bằng sáng CLAHE: {state_text}.")

    def _on_intensity_changed(self, value: float) -> None:
        self.intensity_label.configure(text=f"Cường độ hiệu ứng: {float(value):.2f}")

    def _on_ema_changed(self, value: float) -> None:
        self.ema_label.configure(text=f"Độ mượt EMA (α): {float(value):.2f}")

    def capture_snapshot(self, custom_path: Path | None = None) -> Path | None:
        """Lưu khung hình đang hiển thị vào outputs/ (hoặc đường dẫn chỉ định)."""
        frame = self._last_display_bgr if self._last_display_bgr is not None else self._last_output_bgr
        if frame is None:
            self.status_label.configure(text="Chưa có khung hình để lưu.")
            return None

        if custom_path is not None:
            custom_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(custom_path), frame)
            saved = custom_path
        else:
            prefix = "grid_2x2" if self.grid_var.get() else self.effect_code
            saved = save_snapshot(frame, output_dir=OUTPUTS_DIR, prefix=prefix)

        rel = saved.relative_to(APP_DIR) if saved.is_relative_to(APP_DIR) else saved
        self.status_label.configure(text=f"Đã lưu: {rel}")
        return saved

    def export_all_11_samples(self) -> None:
        """Xuất trọn bộ 11 mẫu hiệu ứng + ảnh so sánh từ chính khung hình trực tiếp hiện tại."""
        if self._last_raw_bgr is None:
            self.status_label.configure(text="Chưa có khung hình để xuất 11 mẫu.")
            return
        self.export_11_btn.configure(state="disabled")
        self.status_label.configure(text="Đang xuất 11 mẫu hiệu ứng...")
        self.update_idletasks()
        try:
            saved = export_11_effects_from_frame(
                self._last_raw_bgr.copy(),
                output_dir=DEFAULT_OUT_DIR,
                bg_image=self.bg_image,
                intensity=float(self.intensity_var.get()),
            )
            self.status_label.configure(
                text=f"Đã xuất {len(saved)} ảnh vào outputs/demo_11_effects/."
            )
        except Exception as exc:
            self.status_label.configure(text=f"Xuất 11 mẫu thất bại: {exc}")
        finally:
            self.export_11_btn.configure(state="normal")

    # =================================================================
    # 4. VÒNG LẶP XỬ LÝ KHUNG HÌNH & HIỂN THỊ GIỮ ĐÚNG TỶ LỆ
    # =================================================================

    def _display_frame(self, frame_bgr: np.ndarray) -> None:
        """Chuyển BGR -> RGB và hiển thị vừa khít khung chứa mà vẫn giữ nguyên tỷ lệ ảnh."""
        box_w = self.video_container.winfo_width()
        box_h = self.video_container.winfo_height()
        if box_w < 50 or box_h < 50:
            box_w, box_h = 860, 620

        h, w = frame_bgr.shape[:2]
        scale = min((box_w - 8) / float(w), (box_h - 8) / float(h))
        disp_w = max(1, int(round(w * scale)))
        disp_h = max(1, int(round(h * scale)))

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(disp_w, disp_h))
        self._current_ctk_image = ctk_img
        self.video_label.configure(image=ctk_img, text="")

    def _update_frame(self) -> None:
        """Xử lý 1 khung hình qua 4 module lõi và lên lịch cho khung hình tiếp theo."""
        if self._closing:
            return

        self.fps_counter.start_frame()
        ok, frame_bgr = self.video_source.read()

        if ok and frame_bgr is not None:
            refine = bool(self.refine_var.get())
            intensity = float(self.intensity_var.get())
            ema_alpha = float(self.ema_var.get())

            raw_mask, refined_mask, face_points = self.segmenter.segment(
                frame_bgr,
                roi=self.roi_code,
                method=self.method_code,
                refine=refine,
                ema_alpha=ema_alpha,
                source_id=self.source_id,
                mp_model=self.mp_model_code,
            )
            active_mask = refined_mask if refine else raw_mask

            output_bgr = apply_effect(
                frame_bgr,
                mask=active_mask,
                effect_name=self.effect_code,
                intensity=intensity,
                face_points=face_points,
                bg_image=self.bg_image,
                sticker_image=self.sticker_image,
                sticker_scale=self.sticker_scale,
                sticker_offset_y=self.sticker_offset_y,
            )

            if self.grid_var.get():
                display_bgr = build_comparison_grid(frame_bgr, raw_mask, refined_mask, output_bgr)
            else:
                display_bgr = output_bgr

            fps = self.fps_counter.end_frame()
            self._last_raw_bgr = frame_bgr
            self._last_output_bgr = output_bgr
            self._last_display_bgr = display_bgr
            self._display_frame(display_bgr)

            res_text = RES_CODE_TO_UI[self.resolution_key]
            method_text = SEG_PAIR_TO_UI.get((self.method_code, self.mp_model_code), "MediaPipe")
            refine_text = "Bật" if refine else "Tắt"
            clahe_text = " · CLAHE" if self.clahe_var.get() else ""
            self.info_label.configure(
                text=f"{res_text} · {method_text} · Tinh chỉnh: {refine_text}{clahe_text} · {fps:.1f} FPS"
            )

            self._frame_count += 1
            if self.args.snapshot and (not self._snapshot_saved) and self._frame_count >= 12:
                self.capture_snapshot(Path(self.args.snapshot))
                self._snapshot_saved = True
                if not self.args.auto_close:
                    self.after(200, self._on_close)
                    return

        self._after_id = self.after(15, self._update_frame)

    def _on_close(self) -> None:
        """Giải phóng webcam, mô hình MediaPipe và đóng cửa sổ gọn gàng."""
        if self._closing:
            return
        self._closing = True
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
        self.video_source.release()
        self.segmenter.close()
        self.destroy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ứng dụng tách người, tinh chỉnh biên và phủ hiệu ứng ảnh thời gian thực."
    )
    parser.add_argument("--demo", action="store_true", help="Chạy thẳng video mẫu assets/sample_test.mp4.")
    parser.add_argument("--video", type=str, default=None, help="Đường dẫn tệp video đầu vào (.mp4/.avi).")
    parser.add_argument(
        "--resolution",
        choices=list(RESOLUTIONS.keys()),
        default="640x480",
        help="Độ phân giải ban đầu (mặc định: 640x480).",
    )
    parser.add_argument(
        "--method",
        choices=["mediapipe", "classical"],
        default="mediapipe",
        help="Phương pháp tách vùng ban đầu (mặc định: mediapipe).",
    )
    parser.add_argument(
        "--mp-model",
        choices=["multiclass", "selfie"],
        default="multiclass",
        help="Mô hình MediaPipe (multiclass = 6 lớp chính xác cao, selfie = siêu nhẹ 244 KB).",
    )
    parser.add_argument(
        "--roi",
        choices=["face", "person", "background"],
        default="background",
        help="Vùng quan tâm ROI ban đầu (mặc định: background).",
    )
    parser.add_argument(
        "--effect",
        type=str,
        default="bg_blur",
        help="Mã hiệu ứng ban đầu (ví dụ: bg_blur, bg_replace, face_sticker, person_sketch).",
    )
    parser.add_argument("--no-grid", action="store_true", help="Tắt chế độ đối chứng 2×2 lúc khởi động.")
    parser.add_argument(
        "--snapshot",
        type=str,
        default=None,
        help="Tự động lưu 1 ảnh kết quả sau khi chạy ổn định rồi thoát (phục vụ smoke test).",
    )
    parser.add_argument(
        "--auto-close",
        type=float,
        default=0.0,
        help="Tự động đóng cửa sổ sau N giây (phục vụ kiểm thử GUI tự động).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    app = DigitalImageApp(args)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
