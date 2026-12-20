"""
Ứng dụng giao diện người dùng (CustomTkinter) cho đồ án cuối kỳ môn Xử lý ảnh số:
"Xây dựng hệ thống tách người, tinh chỉnh biên vùng tách và phủ hiệu ứng ảnh thời gian thực trên CPU"

Bố cục bám sát Hình 3.3 của đề cương:
- Cột trái (~75%): Thanh thông số thời gian thực + khung hiển thị video (toàn khung hoặc đối chứng 2x2).
- Cột phải (~25%): Bảng điều khiển đầy đủ tiếng Việt (Nguồn vào, Độ phân giải, Phương pháp tách vùng,
  Vùng chọn ROI, Hiệu ứng & Ảnh phủ, Bật/tắt Tinh chỉnh / Đối chứng 2x2 / CLAHE, Thanh trượt & Lưu ảnh).

Cách chạy:
    python main.py                  # Tự mở Webcam (nếu không có Webcam sẽ chuyển sang Video mẫu)
    python main.py --demo           # Chạy trực tiếp bằng video mẫu assets/sample_test.mp4
    python main.py --video demo.mp4 # Mở tệp video cụ thể
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from evaluate import DEFAULT_VIDEO_PATH, create_sample_video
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
OUTPUTS_DIR = APP_DIR / "outputs"

# Ánh xạ giữa nhãn tiếng Việt trên nút bấm và mã xử lý trong src/
METHOD_UI_TO_CODE = {"MediaPipe": "mediapipe", "Cổ điển": "classical"}
METHOD_CODE_TO_UI = {v: k for k, v in METHOD_UI_TO_CODE.items()}

ROI_UI_TO_CODE = {"Mặt": "face", "Người": "person", "Nền": "background"}
ROI_CODE_TO_UI = {v: k for k, v in ROI_UI_TO_CODE.items()}

RES_UI_TO_CODE = {"640×480": "640x480", "1280×720": "1280x720"}
RES_CODE_TO_UI = {v: k for k, v in RES_UI_TO_CODE.items()}


class DigitalImageApp(ctk.CTk):
    """Cửa sổ chính của ứng dụng tách người và phủ hiệu ứng thời gian thực."""

    def __init__(self, args: argparse.Namespace):
        super().__init__()
        self.args = args

        # Cấu hình cửa sổ chính
        self.title("Hệ thống tách người và phủ hiệu ứng ảnh thời gian thực (CustomTkinter)")
        self.geometry("1220x770")
        self.minsize(960, 650)

        # Trạng thái cấu hình xử lý hiện tại
        self.source_mode: str = "Video mẫu" if (args.demo or args.video) else "Webcam"
        self.source_id: str = "init"
        self.resolution_key: str = args.resolution
        self.method_code: str = args.method
        self.roi_code: str = args.roi

        # Chọn hiệu ứng mặc định hợp lệ theo ROI ban đầu
        roi_effects = EFFECTS_BY_ROI[self.roi_code]
        if args.effect in roi_effects:
            self.effect_code: str = args.effect
        else:
            self.effect_code = roi_effects[0]

        # Ảnh nền & nhãn dán mặc định từ thư mục assets/
        self.bg_image: np.ndarray | None = None
        self.bg_name: str = "Mặc định"
        self.sticker_image: np.ndarray | None = None
        self.sticker_name: str = "Chưa nạp"
        self.sticker_scale: float = 2.3
        self.sticker_offset_y: float = 0.0
        self._load_default_assets()

        # Khởi tạo 4 module lõi
        init_size = RESOLUTIONS[self.resolution_key]
        self.video_source = VideoSource(
            source=0,
            size=init_size,
            mirror=True,
            enable_clahe=False,
            loop_video=True,
        )
        self.segmenter = MaskSegmenter(infer_width=320)
        self.fps_counter = FPSCounter(window_size=25)

        # Biến giữ ảnh hiện tại để tránh garbage collector của Tkinter & phục vụ chụp lưu
        self._current_ctk_image: ctk.CTkImage | None = None
        self._last_display_bgr: np.ndarray | None = None
        self._last_output_bgr: np.ndarray | None = None
        self._after_id: str | None = None
        self._frame_count: int = 0
        self._snapshot_saved: bool = False
        self._closing: bool = False

        # Dựng giao diện 2 cột theo Hình 3.3
        self._build_ui()

        # Mở nguồn video ban đầu (Webcam hoặc Video mẫu)
        self._open_initial_source()

        # Gắn sự kiện đóng cửa sổ an toàn và hẹn giờ tự đóng (nếu chạy chế độ test)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        if args.auto_close and args.auto_close > 0:
            self.after(int(args.auto_close * 1000), self._on_close)

        # Bắt đầu vòng lặp đọc & xử lý khung hình
        self._after_id = self.after(20, self._update_frame)

    # =================================================================
    # 1. NẠP TÀI NGUYÊN MẶC ĐỊNH & DỰNG GIAO DIỆN 2 CỘT (HÌNH 3.3)
    # =================================================================

    def _load_default_assets(self) -> None:
        """Tự động nạp sẵn 1 ảnh nền và 1 nhãn dán PNG có sẵn trong assets/."""
        default_bg = ASSETS_DIR / "bg_office.jpg"
        if default_bg.exists():
            img = cv2.imread(str(default_bg), cv2.IMREAD_COLOR)
            if img is not None:
                self.bg_image = img
                self.bg_name = default_bg.name

        default_sticker = ASSETS_DIR / "glasses.png"
        if default_sticker.exists():
            img = cv2.imread(str(default_sticker), cv2.IMREAD_UNCHANGED)
            if img is not None:
                self.sticker_image = img
                self.sticker_name = default_sticker.name
                self.sticker_scale, self.sticker_offset_y = get_sticker_preset(default_sticker)

    def _build_ui(self) -> None:
        """Xây dựng bố cục 2 cột: Trái (~75%) hiển thị video, Phải (~25%) bảng điều khiển."""
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=3)  # Cột hiển thị chính (~75%)
        self.grid_columnconfigure(1, weight=0)  # Cột điều khiển cố định gọn gàng (~25%)

        # ---------------- CỘT TRÁI: KHU VỰC HIỂN THỊ VIDEO ----------------
        left_panel = ctk.CTkFrame(self, corner_radius=12)
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(12, 6), pady=12)
        left_panel.grid_rowconfigure(1, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)

        # Thanh thông số góc trên (đúng mẫu: 640×480 | MediaPipe | Tinh chỉnh: Bật | 28 FPS)
        info_bar = ctk.CTkFrame(left_panel, corner_radius=8, height=40)
        info_bar.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        self.info_label = ctk.CTkLabel(
            info_bar,
            text="Đang khởi động nguồn video...",
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
        )
        self.info_label.pack(side="left", padx=12, pady=6)

        # Khung chứa video (tắt propagate để ảnh không làm cửa sổ tự phình to vô hạn)
        self.video_container = ctk.CTkFrame(left_panel, fg_color="#11161d", corner_radius=10)
        self.video_container.grid(row=1, column=0, sticky="nsew", padx=10, pady=4)
        self.video_container.pack_propagate(False)

        self.video_label = ctk.CTkLabel(
            self.video_container,
            text="Đang chờ khung hình...",
            font=ctk.CTkFont(size=15),
        )
        self.video_label.pack(expand=True, fill="both")

        # Dòng trạng thái / ghi chú nhỏ phía dưới khung video
        self.status_label = ctk.CTkLabel(
            left_panel,
            text="Lưu ý: Có thể chuyển đổi nhanh giữa chế độ xem toàn khung kết quả và chế độ đối chứng 2×2.",
            font=ctk.CTkFont(size=12),
            text_color=("gray30", "gray72"),
            anchor="w",
        )
        self.status_label.grid(row=2, column=0, sticky="ew", padx=12, pady=(4, 8))

        # ---------------- CỘT PHẢI: BẢNG ĐIỀU KHIỂN ----------------
        right_panel = ctk.CTkFrame(self, width=310, corner_radius=12)
        right_panel.grid(row=0, column=1, sticky="nsew", padx=(6, 12), pady=12)
        right_panel.grid_propagate(False)
        right_panel.grid_rowconfigure(1, weight=1)
        right_panel.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            right_panel,
            text="Bảng điều khiển",
            font=ctk.CTkFont(size=17, weight="bold"),
        ).grid(row=0, column=0, pady=(8, 2))

        # Phần điều khiển ở giữa có thể cuộn khi thu nhỏ cửa sổ, nhưng hiển thị trọn vẹn ở kích thước mặc định
        controls = ctk.CTkScrollableFrame(right_panel, fg_color="transparent")
        controls.grid(row=1, column=0, sticky="nsew", padx=4, pady=0)

        # 1. Nguồn đầu vào
        self._add_section_title(controls, "1. Nguồn đầu vào")
        self.source_seg = ctk.CTkSegmentedButton(
            controls,
            values=["Webcam", "Video mẫu"],
            height=26,
            command=self._on_source_changed,
        )
        self.source_seg.set(self.source_mode)
        self.source_seg.pack(fill="x", padx=4, pady=(0, 3))

        # 2. Độ phân giải
        self._add_section_title(controls, "2. Độ phân giải")
        self.res_seg = ctk.CTkSegmentedButton(
            controls,
            values=["640×480", "1280×720"],
            height=26,
            command=self._on_resolution_changed,
        )
        self.res_seg.set(RES_CODE_TO_UI[self.resolution_key])
        self.res_seg.pack(fill="x", padx=4, pady=(0, 3))

        # 3. Phương pháp tách vùng
        self._add_section_title(controls, "3. Phương pháp tách vùng")
        self.method_seg = ctk.CTkSegmentedButton(
            controls,
            values=["MediaPipe", "Cổ điển"],
            height=26,
            command=self._on_method_changed,
        )
        self.method_seg.set(METHOD_CODE_TO_UI[self.method_code])
        self.method_seg.pack(fill="x", padx=4, pady=(0, 3))

        # 4. Vùng chọn (ROI)
        self._add_section_title(controls, "4. Vùng chọn (ROI)")
        self.roi_seg = ctk.CTkSegmentedButton(
            controls,
            values=["Mặt", "Người", "Nền"],
            height=26,
            command=self._on_roi_changed,
        )
        self.roi_seg.set(ROI_CODE_TO_UI[self.roi_code])
        self.roi_seg.pack(fill="x", padx=4, pady=(0, 3))

        # 5. Hiệu ứng & Ảnh phủ (dropdown tự cập nhật khi đổi ROI)
        self._add_section_title(controls, "5. Hiệu ứng & Ảnh phủ")
        self.effect_menu = ctk.CTkOptionMenu(
            controls,
            height=26,
            values=self._get_effect_labels_for_roi(self.roi_code),
            command=self._on_effect_changed,
        )
        self.effect_menu.set(EFFECT_LABELS[self.effect_code])
        self.effect_menu.pack(fill="x", padx=4, pady=(0, 3))

        self.load_asset_btn = ctk.CTkButton(
            controls,
            text="Nạp ảnh nền / nhãn dán...",
            height=26,
            fg_color=("gray78", "gray28"),
            hover_color=("gray68", "gray36"),
            text_color=("gray10", "gray95"),
            command=self._on_load_asset,
        )
        self.load_asset_btn.pack(fill="x", padx=4, pady=(0, 2))

        self.asset_info_label = ctk.CTkLabel(
            controls,
            text=f"Nền: {self.bg_name} | Nhãn: {self.sticker_name}",
            font=ctk.CTkFont(size=11),
            text_color=("gray35", "gray68"),
            anchor="w",
        )
        self.asset_info_label.pack(fill="x", padx=6, pady=(0, 2))

        # 6. Tùy chọn tinh chỉnh & hiển thị (3 checkbox)
        self._add_section_title(controls, "6. Tinh chỉnh & Hiển thị")
        self.refine_var = ctk.BooleanVar(value=True)
        self.refine_chk = ctk.CTkCheckBox(
            controls,
            text="Bật tinh chỉnh & ổn định Mask",
            checkbox_width=18,
            checkbox_height=18,
            font=ctk.CTkFont(size=12),
            variable=self.refine_var,
        )
        self.refine_chk.pack(anchor="w", padx=4, pady=2)

        self.grid_var = ctk.BooleanVar(value=not self.args.no_grid)
        self.grid_chk = ctk.CTkCheckBox(
            controls,
            text="Hiển thị đối chứng 2×2",
            checkbox_width=18,
            checkbox_height=18,
            font=ctk.CTkFont(size=12),
            variable=self.grid_var,
        )
        self.grid_chk.pack(anchor="w", padx=4, pady=2)

        self.clahe_var = ctk.BooleanVar(value=False)
        self.clahe_chk = ctk.CTkCheckBox(
            controls,
            text="Cân bằng sáng CLAHE (thiếu sáng)",
            checkbox_width=18,
            checkbox_height=18,
            font=ctk.CTkFont(size=12),
            variable=self.clahe_var,
            command=self._on_clahe_toggled,
        )
        self.clahe_chk.pack(anchor="w", padx=4, pady=(2, 2))

        # 7. Thanh trượt tham số (Cường độ hiệu ứng & Độ mượt EMA alpha)
        self._add_section_title(controls, "7. Tham số điều chỉnh")

        self.intensity_var = ctk.DoubleVar(value=0.70)
        self.intensity_label = ctk.CTkLabel(
            controls, text="Cường độ hiệu ứng: 0.70", font=ctk.CTkFont(size=12), anchor="w"
        )
        self.intensity_label.pack(fill="x", padx=4, pady=(0, 1))
        self.intensity_slider = ctk.CTkSlider(
            controls,
            from_=0.0,
            to=1.0,
            number_of_steps=100,
            variable=self.intensity_var,
            command=self._on_intensity_changed,
        )
        self.intensity_slider.pack(fill="x", padx=4, pady=(0, 3))

        self.ema_var = ctk.DoubleVar(value=0.60)
        self.ema_label = ctk.CTkLabel(
            controls, text="Độ mượt EMA (α): 0.60", font=ctk.CTkFont(size=12), anchor="w"
        )
        self.ema_label.pack(fill="x", padx=4, pady=(0, 1))
        self.ema_slider = ctk.CTkSlider(
            controls,
            from_=0.10,
            to=1.00,
            number_of_steps=90,
            variable=self.ema_var,
            command=self._on_ema_changed,
        )
        self.ema_slider.pack(fill="x", padx=4, pady=(0, 2))

        # 8. Nút chụp & lưu ảnh kết quả (ghim cố định ở đáy bảng điều khiển để luôn bấm được ngay)
        self.capture_btn = ctk.CTkButton(
            right_panel,
            text="Chụp & Lưu ảnh kết quả",
            height=38,
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self.capture_snapshot,
        )
        self.capture_btn.grid(row=2, column=0, sticky="ew", padx=12, pady=(4, 10))

    @staticmethod
    def _add_section_title(parent: ctk.CTkBaseClass, text: str) -> None:
        """Thêm tiêu đề nhỏ cho từng cụm chức năng trên bảng điều khiển."""
        ctk.CTkLabel(
            parent,
            text=text,
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=4, pady=(3, 1))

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
            self.status_label.configure(text=note or f"Đang phát video mẫu: {path.name}")
            return True
        self.status_label.configure(text=f"Không thể mở tệp video: {path}")
        return False

    def _open_webcam(self) -> bool:
        """Thử mở Webcam; nếu máy không có webcam/chưa cấp quyền thì tự chuyển sang Video mẫu."""
        self.video_source.mirror = True
        if self.video_source.open(0):
            # Kiểm tra đọc thử 1 khung hình để chắc chắn webcam thực sự cấp ảnh
            ok, frame = self.video_source.read()
            if ok and frame is not None:
                self.source_mode = "Webcam"
                self.source_seg.set("Webcam")
                self.source_id = "webcam:0"
                self.segmenter.reset()
                self.fps_counter.reset()
                self.status_label.configure(text="Đã kết nối Webcam thành công.")
                return True
            self.video_source.release()

        # Dự phòng thân thiện: không crash, tự chuyển sang video mẫu demo
        demo_path = self._ensure_demo_video()
        return self._open_video_file(
            demo_path,
            note="Không mở được Webcam (chưa có camera hoặc chưa cấp quyền) — đã tự chuyển sang Video mẫu demo.",
        )

    def _open_initial_source(self) -> None:
        """Mở nguồn video ban đầu dựa theo tham số dòng lệnh."""
        if self.args.video:
            path = Path(self.args.video)
            if path.exists():
                self._open_video_file(path)
                return
            self.status_label.configure(text=f"Không tìm thấy {path} — chuyển sang Video mẫu demo.")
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

        # Bấm "Video mẫu": mở hộp thoại chọn .mp4/.avi (mặc định mở tại thư mục assets/)
        self._ensure_demo_video()
        file_path = filedialog.askopenfilename(
            title="Chọn tệp video mẫu (.mp4, .avi)",
            initialdir=str(ASSETS_DIR),
            filetypes=[("Tệp video", "*.mp4 *.avi *.mov *.mkv"), ("Tất cả tệp", "*.*")],
        )
        if file_path:
            self._open_video_file(Path(file_path))
        else:
            # Nếu người dùng đóng hộp thoại: phát video mẫu tạo sẵn để thử ngay
            self._open_video_file(
                DEFAULT_VIDEO_PATH,
                note=f"Đang dùng video mẫu tạo sẵn: {DEFAULT_VIDEO_PATH.name}",
            )

    def _on_resolution_changed(self, value: str) -> None:
        self.resolution_key = RES_UI_TO_CODE[value]
        w, h = RESOLUTIONS[self.resolution_key]
        ok = self.video_source.set_resolution(w, h)
        self.fps_counter.reset()
        if ok:
            self.status_label.configure(text=f"Đã chuyển độ phân giải sang {value}.")
            return

        # Nếu mở lại webcam thất bại sau khi đổi độ phân giải (ví dụ lỗi MSMF trên Windows):
        # chủ động gọi lại luồng phục hồi (thử mở lại webcam hoặc chuyển sang video mẫu demo).
        recovered = self._open_webcam()
        if not recovered:
            self.status_label.configure(
                text=f"Lỗi đổi độ phân giải {value} trên webcam — không thể mở lại nguồn video."
            )
        elif self.video_source.is_file:
            self.status_label.configure(
                text=f"Lỗi mở lại webcam ở {value} — đã tự chuyển sang Video mẫu demo."
            )
        else:
            self.status_label.configure(text=f"Đã phục hồi webcam ở độ phân giải {value}.")

    def _on_method_changed(self, value: str) -> None:
        self.method_code = METHOD_UI_TO_CODE[value]
        self.fps_counter.reset()

    def _on_roi_changed(self, value: str) -> None:
        self.set_roi(ROI_UI_TO_CODE[value])

    def set_roi(self, roi_code: str) -> None:
        """Đổi vùng ROI và tự động cập nhật danh sách hiệu ứng tương ứng trong dropdown."""
        self.roi_code = roi_code
        self.roi_seg.set(ROI_CODE_TO_UI[roi_code])

        effect_codes = EFFECTS_BY_ROI[roi_code]
        labels = [EFFECT_LABELS[code] for code in effect_codes]
        self.effect_menu.configure(values=labels)

        # Chọn hiệu ứng đầu tiên của ROI mới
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
        # Đang ở ROI Mặt (hoặc ảnh PNG có kênh alpha ở ROI Người) -> nạp làm nhãn dán
        if self.roi_code == "face" or (self.roi_code == "person" and has_alpha):
            self.sticker_image = img_raw
            self.sticker_name = path.name
            self.sticker_scale, self.sticker_offset_y = get_sticker_preset(path)
            self.set_roi("face")
            self.effect_code = "face_sticker"
            self.effect_menu.set(EFFECT_LABELS["face_sticker"])
            self.status_label.configure(text=f"Đã nạp nhãn dán: {path.name}")
        else:
            # Nạp làm ảnh thay phông nền và chuyển thẳng sang hiệu ứng Thay phông nền
            bg_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bg_bgr is not None:
                self.bg_image = bg_bgr
                self.bg_name = path.name
                self.set_roi("background")
                self.effect_code = "bg_replace"
                self.effect_menu.set(EFFECT_LABELS["bg_replace"])
                self.status_label.configure(text=f"Đã nạp ảnh nền mới: {path.name}")

        self.asset_info_label.configure(text=f"Nền: {self.bg_name} | Nhãn: {self.sticker_name}")

    def _on_clahe_toggled(self) -> None:
        enabled = bool(self.clahe_var.get())
        self.video_source.enable_clahe = enabled
        state_text = "Bật" if enabled else "Tắt"
        self.status_label.configure(text=f"Cân bằng sáng CLAHE (kênh L - LAB): {state_text}.")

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

        self.status_label.configure(text=f"Đã lưu ảnh kết quả: {saved.relative_to(APP_DIR) if saved.is_relative_to(APP_DIR) else saved}")
        return saved

    # =================================================================
    # 4. VÒNG LẶP XỬ LÝ KHUNG HÌNH & HIỂN THỊ GIỮ ĐÚNG TỶ LỆ
    # =================================================================

    def _display_frame(self, frame_bgr: np.ndarray) -> None:
        """Chuyển BGR -> RGB và hiển thị vừa khít khung chứa mà vẫn giữ nguyên tỷ lệ ảnh."""
        box_w = self.video_container.winfo_width()
        box_h = self.video_container.winfo_height()
        if box_w < 50 or box_h < 50:
            box_w, box_h = 840, 600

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

            # Module 2: Tách vùng ROI & tinh chỉnh mặt nạ
            raw_mask, refined_mask, face_points = self.segmenter.segment(
                frame_bgr,
                roi=self.roi_code,
                method=self.method_code,
                refine=refine,
                ema_alpha=ema_alpha,
                source_id=self.source_id,
            )
            active_mask = refined_mask if refine else raw_mask

            # Module 3 + 4: Áp hiệu ứng / phủ ảnh & trộn ảnh theo mặt nạ mềm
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

            # Chế độ hiển thị đối chứng 2x2 hoặc toàn khung kết quả
            if self.grid_var.get():
                display_bgr = build_comparison_grid(frame_bgr, raw_mask, refined_mask, output_bgr)
            else:
                display_bgr = output_bgr

            fps = self.fps_counter.end_frame()
            self._last_output_bgr = output_bgr
            self._last_display_bgr = display_bgr
            self._display_frame(display_bgr)

            # Cập nhật thanh thông số góc trên (đúng mẫu Hình 3.3)
            res_text = RES_CODE_TO_UI[self.resolution_key]
            method_text = METHOD_CODE_TO_UI[self.method_code]
            refine_text = "Bật" if refine else "Tắt"
            clahe_text = "  |  CLAHE: Bật" if self.clahe_var.get() else ""
            self.info_label.configure(
                text=f"{res_text}  |  {method_text}  |  Tinh chỉnh: {refine_text}{clahe_text}  |  {fps:.1f} FPS"
            )

            self._frame_count += 1
            # Hỗ trợ cờ --snapshot <path> phục vụ kiểm thử tự động và chụp ảnh minh họa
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
    parser.add_argument("--no-grid", action="store_true", help="Tắt chế độ đối chứng 2x2 lúc khởi động.")
    parser.add_argument(
        "--snapshot",
        type=str,
        default=None,
        help="Tự động lưu 1 ảnh kết quả sau khi chạy ổn định rồi thoát (hữu ích cho smoke test).",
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
