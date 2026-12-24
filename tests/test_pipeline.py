"""
Bộ kiểm thử tự động (pytest) cho toàn bộ pipeline 4 module của đồ án cuối kỳ
môn Xử lý ảnh số (03_Tieu_Luan_Cuoi_Ky_App).

Bao phủ:
- Module 1 (src/capture.py): đọc video mẫu, tự lặp khung hình, resize 640x480 & 1280x720,
  lật ngang (mirror), cân bằng sáng CLAHE (LAB).
- Module 2 (src/segmentation.py): cả 2 nhánh MediaPipe & Classical, cả 3 ROI (face/person/background),
  chuỗi tinh chỉnh (Opening -> Closing -> Gaussian -> EMA), kiểm tra EMA giảm dao động ΔM_t.
- Module 3 (src/effects.py): toàn bộ 11 hiệu ứng theo Bảng 3.1, Affine 2D xoay đúng dấu theo
  theta = atan2(y_R - y_L, x_R - x_L), an toàn khi không phát hiện khuôn mặt / sát mép khung hình.
- Module 4 (src/compositor.py): công thức Alpha Blending m*fg + (1-m)*bg, lưới đối chứng 2x2,
  FPSCounter, và lưu ảnh kết quả.
"""

from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pytest

# Đảm bảo import được gói src từ thư mục gốc ứng dụng
APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from src.capture import RESOLUTIONS, VideoSource, apply_clahe_lab, preprocess_frame
from src.compositor import (
    FPSCounter,
    blend_with_mask,
    build_comparison_grid,
    decontaminate_foreground,
    mask_to_bgr,
    save_snapshot,
)
from src.effects import (
    EFFECTS_BY_ROI,
    EFFECT_LABELS,
    apply_effect,
    apply_face_sticker,
    get_sticker_preset,
)
from src.segmentation import (
    METHODS,
    MP_MODELS,
    ROIS,
    MaskSegmenter,
    OneEuroFilter,
    detect_skin_mask,
    feather_mask,
    guided_filter_mask,
    hysteresis_threshold_mask,
    refine_morphology,
    rescue_connected_objects,
    smooth_mask_ema,
)

ASSETS_DIR = APP_ROOT / "assets"


# =====================================================================
# FIXTURE TẠO DỮ LIỆU TEST TỔNG HỢP (TỰ CHỨA, KHÔNG PHỤ THUỘC WEBCAM)
# =====================================================================


def make_synthetic_portrait(width: int = 640, height: int = 480, shift_x: int = 0) -> np.ndarray:
    """Tạo khung hình tổng hợp có nền phòng nhiều chi tiết + hình người + vùng da khuôn mặt."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    # Nền gradient + sọc dọc có cấu trúc để các bộ lọc blur/sketch/cartoon tạo thay đổi rõ rệt
    for y in range(height):
        frame[y, :, 0] = int(140 + 40 * (y / max(1, height)))
        frame[y, :, 1] = int(90 + 50 * (y / max(1, height)))
        frame[y, :, 2] = int(45 + 30 * (y / max(1, height)))
    for x in range(0, width, 40):
        cv2.line(frame, (x, 0), (x, height), (210, 170, 90), 2)
    cv2.rectangle(frame, (20, 20), (width // 4, height // 3), (30, 120, 180), -1)

    cx = width // 2 + shift_x
    cy_head = int(height * 0.34)
    head_rx = max(20, int(width * 0.085))
    head_ry = max(25, int(height * 0.14))

    # Thân người (áo xanh đậm)
    cv2.ellipse(
        frame,
        (cx, int(height * 0.85)),
        (int(width * 0.22), int(height * 0.35)),
        0,
        0,
        360,
        (110, 55, 35),
        -1,
    )

    # Đầu người màu da chuẩn (BGR tương ứng vùng màu da trong HSV và YCrCb)
    skin_bgr = (145, 175, 225)
    cv2.ellipse(frame, (cx, cy_head), (head_rx, head_ry), 0, 0, 360, skin_bgr, -1)

    # Chi tiết mắt, mũi, miệng để hiệu ứng mờ/khảm/mịn/vẽ nét có biên rõ ràng
    eye_dx = max(8, int(head_rx * 0.4))
    eye_y = cy_head - int(head_ry * 0.15)
    cv2.circle(frame, (cx - eye_dx, eye_y), max(3, head_rx // 8), (30, 30, 30), -1)
    cv2.circle(frame, (cx + eye_dx, eye_y), max(3, head_rx // 8), (30, 30, 30), -1)
    cv2.line(frame, (cx, eye_y + 4), (cx, cy_head + int(head_ry * 0.2)), (95, 115, 155), 2)
    cv2.ellipse(
        frame,
        (cx, cy_head + int(head_ry * 0.42)),
        (max(6, head_rx // 3), max(3, head_ry // 10)),
        0,
        0,
        180,
        (80, 90, 175),
        2,
    )
    return frame


@pytest.fixture(scope="module")
def sample_frame_640() -> np.ndarray:
    return make_synthetic_portrait(640, 480)


@pytest.fixture(scope="module")
def sample_frame_720() -> np.ndarray:
    return make_synthetic_portrait(1280, 720)


@pytest.fixture(scope="module")
def segmenter():
    seg = MaskSegmenter(infer_width=320)
    yield seg
    seg.close()


@pytest.fixture
def sample_video_path(tmp_path: Path) -> Path:
    """Tạo tệp video mẫu 5 khung hình có màu sắc khác nhau để kiểm thử đọc & lặp video."""
    video_file = tmp_path / "sample_test.avi"
    writer = cv2.VideoWriter(
        str(video_file),
        cv2.VideoWriter_fourcc(*"MJPG"),
        15.0,
        (320, 240),
    )
    assert writer.isOpened(), "Không tạo được tệp video mẫu MJPG để kiểm thử"
    for i in range(5):
        frame = np.full((240, 320, 3), 20 + i * 40, dtype=np.uint8)
        # Đặt khối màu ở góc trái trên để kiểm tra hướng lật ngang
        frame[10:60, 10:60] = (10, 240, 10)
        writer.write(frame)
    writer.release()
    return video_file


# =====================================================================
# KIỂM THỬ MODULE 1: THU NHẬN & TIỀN XỬ LÝ (src/capture.py)
# =====================================================================


class TestModule1Capture:
    @pytest.mark.parametrize("res_key,expected_wh", list(RESOLUTIONS.items()))
    def test_preprocess_resize_resolutions(self, sample_frame_640, res_key, expected_wh):
        out = preprocess_frame(sample_frame_640, size=expected_wh, mirror=False, enable_clahe=False)
        assert out.shape == (expected_wh[1], expected_wh[0], 3)
        assert out.dtype == np.uint8

    def test_preprocess_mirror_horizontal(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        img[:, :40] = (0, 0, 255)  # Dải đỏ bên trái
        flipped = preprocess_frame(img, size=(200, 100), mirror=True, enable_clahe=False)
        # Sau khi lật ngang: bên trái thành đen, bên phải thành đỏ
        assert flipped[50, 10].tolist() == [0, 0, 0]
        assert flipped[50, 190].tolist() == [0, 0, 255]

    def test_apply_clahe_lab_improves_low_light_contrast(self):
        # Ảnh thiếu sáng tương phản thấp (giá trị nằm hẹp trong [18, 42])
        rng = np.random.default_rng(42)
        dark = rng.integers(18, 43, size=(240, 320, 3), dtype=np.uint8)
        enhanced = apply_clahe_lab(dark, clip_limit=2.0, tile_grid_size=(8, 8))

        assert enhanced.shape == dark.shape
        assert enhanced.dtype == np.uint8

        l_before = cv2.cvtColor(dark, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        l_after = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        assert l_after.std() > l_before.std(), "CLAHE phải làm tăng độ tương phản cục bộ kênh L"

    def test_video_source_read_loop_and_resize(self, sample_video_path: Path):
        with VideoSource(
            source=sample_video_path,
            size=(640, 480),
            mirror=True,
            enable_clahe=True,
            loop_video=True,
        ) as vs:
            assert vs.is_opened()
            # Video chỉ có 5 frame -> đọc 12 frame liên tiếp phải thành công nhờ tự lặp
            for _ in range(12):
                ok, frame = vs.read()
                assert ok is True
                assert frame is not None
                assert frame.shape == (480, 640, 3)
                assert frame.dtype == np.uint8

            # Kiểm tra lật ngang: khối xanh lá ban đầu ở góc trái trên -> sau mirror nằm bên phải trên
            assert frame[50, 580, 1] > frame[50, 60, 1]

            # Đổi độ phân giải sang 1280x720 trực tiếp
            vs.set_resolution(1280, 720)
            ok2, frame_hd = vs.read()
            assert ok2 is True
            assert frame_hd is not None
            assert frame_hd.shape == (720, 1280, 3)

    def test_video_source_missing_file_returns_false(self, tmp_path: Path):
        vs = VideoSource(source=tmp_path / "khong_ton_tai.mp4")
        assert vs.open() is False
        assert vs.is_opened() is False
        ok, frame = vs.read()
        assert ok is False and frame is None

    def test_video_source_read_handles_cv2_error_gracefully(self):
        class _BrokenCap:
            def isOpened(self) -> bool:
                return True

            def read(self):
                raise cv2.error("simulated MSMF _step >= minstep error")

            def release(self) -> None:
                pass

        vs = VideoSource(source=0)
        vs.cap = _BrokenCap()
        ok, frame = vs.read()
        assert ok is False and frame is None
        vs.cap = None


# =====================================================================
# KIỂM THỬ MODULE 2: TÁCH VÙNG ROI & TINH CHỈNH MẶT NẠ (src/segmentation.py)
# =====================================================================


class TestModule2Segmentation:
    def test_detect_skin_mask_identifies_skin_and_rejects_blue_bg(self, sample_frame_640):
        skin_mask = detect_skin_mask(sample_frame_640)
        assert skin_mask.shape == sample_frame_640.shape[:2]
        assert skin_mask.dtype == np.float32
        assert skin_mask.min() >= 0.0 and skin_mask.max() <= 1.0
        # Tâm khuôn mặt màu da phải có giá trị cao hơn vùng nền xanh góc trên-phải
        assert skin_mask[int(480 * 0.34), 320] > 0.5
        assert skin_mask[20, 600] == 0.0

    def test_refine_morphology_removes_specks_and_fills_holes(self):
        mask = np.zeros((160, 160), dtype=np.float32)
        # Vùng đối tượng chính hình vuông đặc 80x80
        mask[40:120, 40:120] = 1.0
        # Đốm nhiễu nhỏ ngoài đối tượng (2x2 px) -> Phép Mở phải xóa được
        mask[10:12, 10:12] = 1.0
        # Lỗ khuyết nhỏ bên trong đối tượng (3x3 px) -> Phép Đóng phải lấp được
        mask[78:81, 78:81] = 0.0

        cleaned = refine_morphology(mask, open_size=5, close_size=9)
        assert cleaned.dtype == np.float32
        assert cleaned[10, 10] == 0.0, "Phép Mở (Opening) phải loại đốm nhiễu ngoài"
        assert cleaned[79, 79] == 1.0, "Phép Đóng (Closing) phải lấp lỗ khuyết bên trong"

    def test_feather_mask_creates_soft_boundary(self):
        hard = np.zeros((100, 100), dtype=np.float32)
        hard[25:75, 25:75] = 1.0
        soft = feather_mask(hard, blur_size=11)

        assert soft.shape == hard.shape
        assert soft.dtype == np.float32
        assert 0.0 <= float(soft.min()) and float(soft.max()) <= 1.0
        # Có các điểm biên nằm trung gian trong (0.05, 0.95)
        transition_pixels = np.sum((soft > 0.05) & (soft < 0.95))
        assert transition_pixels > 100

    def test_smooth_mask_ema_exact_formula_and_reduces_delta_mt(self):
        # Kiểm tra đúng công thức: M_t = alpha * M_curr + (1 - alpha) * M_(t-1)
        m_prev = np.full((32, 32), 0.2, dtype=np.float32)
        m_curr = np.full((32, 32), 0.8, dtype=np.float32)
        out = smooth_mask_ema(m_curr, m_prev, alpha=0.6)
        expected = 0.6 * 0.8 + 0.4 * 0.2
        assert np.allclose(out, expected, atol=1e-5)

        # Kiểm tra chuỗi mặt nạ có nhiễu biên dao động qua 20 khung hình -> EMA phải giảm ΔM_t
        rng = np.random.default_rng(7)
        base = np.zeros((120, 160), dtype=np.float32)
        base[25:95, 45:115] = 1.0
        border_band = np.zeros_like(base, dtype=bool)
        border_band[22:28, 42:118] = True
        border_band[92:98, 42:118] = True
        border_band[22:98, 42:48] = True
        border_band[22:98, 112:118] = True

        raw_seq = []
        ema_seq = []
        prev = None
        for _ in range(20):
            noisy = base.copy()
            noisy[border_band] = rng.uniform(0.0, 1.0, size=int(border_band.sum())).astype(np.float32)
            raw_seq.append(noisy)
            prev = smooth_mask_ema(noisy, prev, alpha=0.45)
            ema_seq.append(prev)

        delta_raw = float(np.mean([np.mean(np.abs(raw_seq[i] - raw_seq[i - 1])) for i in range(1, len(raw_seq))]))
        delta_ema = float(np.mean([np.mean(np.abs(ema_seq[i] - ema_seq[i - 1])) for i in range(1, len(ema_seq))]))
        assert delta_ema < delta_raw * 0.75, f"EMA phải giảm rõ ΔM_t (raw={delta_raw:.4f}, ema={delta_ema:.4f})"

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("roi", ROIS)
    @pytest.mark.parametrize("refine", [False, True])
    def test_segmenter_all_combinations_shape_dtype_range(self, segmenter, sample_frame_640, method, roi, refine):
        raw_mask, refined_mask, face_points = segmenter.segment(
            sample_frame_640,
            roi=roi,
            method=method,
            refine=refine,
            ema_alpha=0.6,
            source_id=f"test_{method}_{roi}_{refine}",
        )
        for mask in (raw_mask, refined_mask):
            assert mask.shape == (480, 640)
            assert mask.dtype == np.float32
            assert float(mask.min()) >= 0.0
            assert float(mask.max()) <= 1.0

        assert set(face_points.keys()) == {"left_eye", "right_eye", "nose", "face_box", "detected"}
        if not refine:
            assert np.allclose(raw_mask, refined_mask, atol=1e-6)

    def test_background_mask_is_inverse_of_person_mask(self, segmenter, sample_frame_640):
        raw_person, _, _ = segmenter.segment(
            sample_frame_640, roi="person", method="mediapipe", refine=False, source_id="inv_check"
        )
        raw_bg, _, _ = segmenter.segment(
            sample_frame_640, roi="background", method="mediapipe", refine=False, source_id="inv_check"
        )
        assert np.allclose(raw_bg, 1.0 - raw_person, atol=1e-5)

    def test_refined_background_is_exact_inverse_of_refined_person(self, sample_frame_720):
        """Đảm bảo không bị lỗi đảo hình thái học khi chọn ROI hậu cảnh (1 - mask phải đảo SAU tinh chỉnh)."""
        seg_p = MaskSegmenter(infer_width=320)
        seg_b = MaskSegmenter(infer_width=320)
        try:
            _, ref_p, _ = seg_p.segment(sample_frame_720, roi="person", method="mediapipe", refine=True, source_id="sym")
            _, ref_b, _ = seg_b.segment(sample_frame_720, roi="background", method="mediapipe", refine=True, source_id="sym")
            assert np.allclose(ref_b, 1.0 - ref_p, atol=1e-5)
        finally:
            seg_p.close()
            seg_b.close()

    def test_hysteresis_threshold_keeps_connected_weak_band_and_drops_detached_noise(self):
        mask = np.zeros((80, 80), dtype=np.float32)
        mask[20:60, 20:50] = 0.85          # Vùng lõi chắc chắn (>= 0.55)
        mask[30:45, 50:62] = 0.35          # Vùng yếu liên thông (ngón tay / vật cầm tay)
        mask[5:12, 5:12] = 0.35            # Nhiễu rời ngoài nền (không nối vào lõi)

        out = hysteresis_threshold_mask(mask, high_threshold=0.55, low_threshold=0.25)
        assert out[35, 55] == 1.0, "Phải giữ vùng yếu liên thông với chủ thể"
        assert out[8, 8] == 0.0, "Phải loại nhiễu yếu rời rạc ngoài nền"

    def test_guided_filter_mask_snaps_to_image_edge(self):
        guide = np.zeros((100, 100, 3), dtype=np.uint8)
        guide[:, :50] = (230, 230, 230)    # Nửa trái sáng, nửa phải tối -> biên thật ở x=50
        coarse = np.zeros((100, 100), dtype=np.float32)
        coarse[:, :52] = 1.0               # Mặt nạ thô hơi tràn sang 2px
        refined = guided_filter_mask(guide, coarse, radius=4, eps=1e-3)
        assert refined.shape == (100, 100) and refined.dtype == np.float32
        assert refined[50, 25] > 0.95
        assert refined[50, 75] < 0.05
        # Biên tại x=50 phải sắc nét hơn Gaussian mờ rộng
        assert (refined[50, 48] - refined[50, 52]) > 0.5

    def test_adaptive_ema_snaps_fast_motion_while_smoothing_small_jitter(self):
        prev = np.zeros((40, 40), dtype=np.float32)
        curr = np.zeros((40, 40), dtype=np.float32)
        curr[:20, :] = 0.10  # Rung nhẹ <= 0.20 -> giữ nguyên alpha gốc 0.5
        curr[20:, :] = 0.95  # Chuyển động nhanh -> tự tăng alpha bám tức thì

        out = smooth_mask_ema(curr, prev, alpha=0.5, adaptive=True)
        assert out[5, 5] == pytest.approx(0.05, abs=1e-5)
        assert out[30, 30] > 0.75, "Chuyển động nhanh phải bám nhanh hơn EMA cố định (0.475)"

    def test_multiclass_model_segments_when_available(self, sample_frame_640):
        seg = MaskSegmenter(infer_width=320, mp_model="multiclass")
        try:
            assert "multiclass" in MP_MODELS
            raw, ref, _ = seg.segment(sample_frame_640, roi="background", method="mediapipe", refine=True, source_id="mc")
            assert raw.shape == (480, 640) and ref.shape == (480, 640)
            assert 0.0 <= float(ref.min()) and float(ref.max()) <= 1.0
        finally:
            seg.close()

    def test_color_guided_filter_separates_equal_luminance_colors(self):
        """Color Guided Filter 3 kênh phải nhận diện được biên giữa 2 màu cùng độ sáng xám."""
        guide = np.zeros((100, 100, 3), dtype=np.uint8)
        # Hai màu BGR khác nhau rõ rệt nhưng có độ sáng xám gần bằng nhau (~75)
        guide[:, :50] = (40, 40, 200)   # Đỏ
        guide[:, 50:] = (220, 75, 20)   # Xanh lam
        coarse = np.zeros((100, 100), dtype=np.float32)
        coarse[:, :52] = 1.0

        out = guided_filter_mask(guide, coarse, radius=3, eps=1e-2)
        assert out[50, 25] > 0.95
        assert out[50, 75] < 0.05
        assert (out[50, 48] - out[50, 52]) > 0.4

    def test_rescue_connected_objects_recovers_handheld_item_and_ignores_detached(self):
        """Phải giữ vật cầm tay chạm vào người (chuột/điện thoại) và bỏ qua đốm rời ngoài nền."""
        bg_frame = np.full((180, 320, 3), (210, 210, 210), dtype=np.uint8)
        bg_lab = cv2.cvtColor(bg_frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_valid = np.ones((180, 320), dtype=bool)
        bg_valid[40:160, 100:200] = False  # Vùng thân người chưa từng lộ nền

        curr = bg_frame.copy()
        subject_mask = np.zeros((180, 320), dtype=np.float32)
        subject_mask[40:160, 100:200] = 1.0
        curr[40:160, 100:200] = (50, 60, 140)

        # Vật cầm trên tay (ví dụ chuột màu tối) chạm sát cạnh phải người (x=200..226)
        curr[90:120, 200:226] = (30, 30, 190)
        # Vật rời rạc cách xa người ở góc trên trái -> không được gộp
        curr[15:35, 15:40] = (30, 180, 30)

        rescued = rescue_connected_objects(curr, subject_mask, bg_lab, bg_valid)
        assert rescued[105, 212] > 0.5, "Phải khôi phục vật cầm tay chạm sát chủ thể"
        assert rescued[25, 25] < 0.5, "Không được gộp vật thể rời rạc ngoài nền"

    def test_one_euro_filter_smooths_jitter_and_tracks_fast_step(self):
        flt = OneEuroFilter(min_cutoff=1.5, beta=0.02)
        # Rung ±3px quanh 100 -> đầu ra phải ít dao động hơn
        t = 0.0
        raw_vals = [100.0 + (3.0 if i % 2 == 0 else -3.0) for i in range(12)]
        out_vals = []
        for v in raw_vals:
            out_vals.append(flt.filter(v, t))
            t += 1.0 / 30.0
        raw_amp = float(np.std(raw_vals[4:]))
        out_amp = float(np.std(out_vals[4:]))
        assert out_amp < raw_amp * 0.65

        # Bước nhảy nhanh (+80px trong 3 khung) -> tự tăng cutoff để bám nhanh
        for _ in range(3):
            last = flt.filter(180.0, t)
            t += 1.0 / 30.0
        assert last > 145.0

    def test_segmenter_ema_reduces_temporal_jitter_end_to_end(self):
        """Chạy trực tiếp MaskSegmenter trên chuỗi ảnh có nhiễu và xác nhận ΔM_t giảm khi bật tinh chỉnh."""
        seg_off = MaskSegmenter(infer_width=320)
        seg_on = MaskSegmenter(infer_width=320)
        rng = np.random.default_rng(123)
        try:
            frames = []
            for idx in range(20):
                base = make_synthetic_portrait(640, 480, shift_x=(idx % 2) * 6)
                noise = rng.integers(-22, 23, size=base.shape, dtype=np.int16)
                noisy_frame = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                frames.append(noisy_frame)

            # Kiểm tra cả 2 nhánh MediaPipe (từ frame 1) và Classical (trạng thái ổn định sau khởi động MOG2)
            for method, start_idx in (("mediapipe", 1), ("classical", 10)):
                seg_off.reset()
                seg_on.reset()
                masks_off = []
                masks_on = []
                for f in frames:
                    _, m_off, _ = seg_off.segment(f, roi="person", method=method, refine=False, source_id=f"jit_{method}")
                    _, m_on, _ = seg_on.segment(f, roi="person", method=method, refine=True, ema_alpha=0.5, source_id=f"jit_{method}")
                    masks_off.append(m_off)
                    masks_on.append(m_on)

                delta_off = float(
                    np.mean([np.mean(np.abs(masks_off[i] - masks_off[i - 1])) for i in range(start_idx, len(masks_off))])
                )
                delta_on = float(
                    np.mean([np.mean(np.abs(masks_on[i] - masks_on[i - 1])) for i in range(start_idx, len(masks_on))])
                )
                assert delta_off > 0.0
                assert delta_on < delta_off, (
                    f"Nhánh {method}: chuỗi tinh chỉnh phải giảm ΔM_t (off={delta_off:.5f}, on={delta_on:.5f})"
                )
        finally:
            seg_off.close()
            seg_on.close()

    def test_segmenter_resets_ema_state_on_config_change(self, sample_frame_640):
        seg = MaskSegmenter(infer_width=320)
        try:
            seg.segment(sample_frame_640, roi="person", method="mediapipe", refine=True, source_id="s1")
            assert seg.prev_mask is not None
            # Tắt tinh chỉnh -> prev_mask phải được xóa để tránh bóng ma khi bật lại
            seg.segment(sample_frame_640, roi="person", method="mediapipe", refine=False, source_id="s1")
            assert seg.prev_mask is None
            # Bật lại rồi đổi ROI -> không lỗi và prev_mask cập nhật theo ROI mới
            raw_bg, ref_bg, _ = seg.segment(
                sample_frame_640, roi="background", method="mediapipe", refine=True, source_id="s1"
            )
            assert seg.prev_mask is not None
            assert np.allclose(seg.prev_mask, ref_bg)
            assert raw_bg.shape == (480, 640)
        finally:
            seg.close()

    def test_segmenter_720p_and_no_face_no_crash(self, segmenter, sample_frame_720):
        raw_hd, ref_hd, _ = segmenter.segment(
            sample_frame_720, roi="background", method="mediapipe", refine=True, source_id="hd"
        )
        assert raw_hd.shape == (720, 1280) and ref_hd.shape == (720, 1280)

        # Ảnh trơn không có khuôn mặt -> không được crash
        blank = np.full((480, 640, 3), 120, dtype=np.uint8)
        for method in METHODS:
            raw_f, ref_f, fp = segmenter.segment(blank, roi="face", method=method, refine=True, source_id="blank")
            assert raw_f.shape == (480, 640) and ref_f.shape == (480, 640)
            assert fp["detected"] is False

    def test_segmenter_invalid_args_raise_value_error(self, segmenter, sample_frame_640):
        with pytest.raises(ValueError):
            segmenter.segment(sample_frame_640, roi="invalid_roi")
        with pytest.raises(ValueError):
            segmenter.segment(sample_frame_640, method="invalid_method")


# =====================================================================
# KIỂM THỬ MODULE 3: 11 HIỆU ỨNG THEO BẢNG 3.1 & AFFINE 2D (src/effects.py)
# =====================================================================


class TestModule3Effects:
    def test_effects_catalog_matches_table_3_1(self):
        assert set(EFFECTS_BY_ROI.keys()) == {"face", "person", "background"}
        expected_all = {
            "face_blur", "face_mosaic", "face_smooth", "face_sticker",
            "person_gray", "person_clahe", "person_sketch", "person_glow",
            "bg_blur", "bg_replace", "bg_cartoon",
        }
        actual_all = {e for effects in EFFECTS_BY_ROI.values() for e in effects}
        assert actual_all == expected_all
        assert expected_all.issubset(set(EFFECT_LABELS.keys()))

    @pytest.mark.parametrize(
        "effect_name",
        [
            "face_blur", "face_mosaic", "face_smooth", "face_sticker",
            "person_gray", "person_clahe", "person_sketch", "person_glow",
            "bg_blur", "bg_replace", "bg_cartoon",
        ],
    )
    def test_all_11_effects_valid_output_and_visible_change(self, sample_frame_640, effect_name):
        h, w = sample_frame_640.shape[:2]
        # Tạo mặt nạ hình tròn giữa ảnh (có ranh giới rõ cho cả person_glow và các hiệu ứng trộn)
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.circle(mask, (w // 2, h // 2), 140, 1.0, -1)

        face_points = {
            "left_eye": (w // 2 - 35, int(h * 0.34)),
            "right_eye": (w // 2 + 35, int(h * 0.34) + 8),
            "nose": (w // 2, int(h * 0.40)),
            "face_box": (w // 2 - 60, int(h * 0.22), 120, 140),
            "detected": True,
        }
        sticker = cv2.imread(str(ASSETS_DIR / "glasses.png"), cv2.IMREAD_UNCHANGED)
        bg_img = cv2.imread(str(ASSETS_DIR / "bg_office.jpg"), cv2.IMREAD_COLOR)
        assert sticker is not None and sticker.shape[2] == 4
        assert bg_img is not None

        out = apply_effect(
            sample_frame_640,
            mask=mask,
            effect_name=effect_name,
            intensity=0.8,
            face_points=face_points,
            bg_image=bg_img,
            sticker_image=sticker,
        )

        assert out.shape == sample_frame_640.shape
        assert out.dtype == np.uint8
        # Không trả về ảnh đen/trắng hỏng
        assert 1.0 < float(out.mean()) < 254.0
        # Phải tạo ra thay đổi thực sự so với ảnh gốc
        diff = float(np.mean(np.abs(out.astype(np.float32) - sample_frame_640.astype(np.float32))))
        assert diff > 0.15, f"Hiệu ứng {effect_name} không tạo thay đổi đủ rõ (diff={diff:.4f})"

    def test_effects_outside_mask_remain_untouched(self, sample_frame_640):
        # Kiểm tra khi mask = 0 ở góc trên-trái, hiệu ứng chỉ tác động bên trong vùng mask
        h, w = sample_frame_640.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        mask[200:360, 220:420] = 1.0

        for eff in ("face_blur", "face_mosaic", "person_gray", "bg_blur", "bg_replace"):
            out = apply_effect(sample_frame_640, mask, eff, intensity=0.8)
            assert np.array_equal(out[:80, :80], sample_frame_640[:80, :80]), (
                f"Hiệu ứng {eff} làm thay đổi điểm ảnh ngoài vùng mask!"
            )

    def test_face_sticker_affine_2d_rotation_sign_and_scale(self):
        """
        Kiểm tra dấu xoay Affine 2D:
        Khi mắt phải thấp hơn mắt trái (y_R > y_L -> nghiêng đầu sang phải / cùng chiều kim đồng hồ),
        đầu bên phải của nhãn dán thanh ngang PHẢI nằm thấp hơn đầu bên trái (y_right > y_left).
        """
        canvas = np.zeros((400, 400, 3), dtype=np.uint8)

        # Tạo nhãn dán thanh ngang đỏ đậm dài 200x20 có alpha = 255
        bar_sticker = np.zeros((20, 200, 4), dtype=np.uint8)
        bar_sticker[:, :, 2] = 255  # kênh R
        bar_sticker[:, :, 3] = 255  # kênh Alpha

        tilted_right = {
            "left_eye": (160, 180),
            "right_eye": (240, 220),  # y_R > y_L -> nghiêng phải (~+26.6 độ)
            "nose": (200, 225),
            "detected": True,
        }
        out_tilted = apply_face_sticker(
            canvas, bar_sticker, tilted_right, intensity=0.5, scale_factor=2.0, offset_y_ratio=0.0
        )

        # Tìm tọa độ các điểm ảnh đỏ đã dán bên trái tâm (x < 190) và bên phải tâm (x > 210)
        ys, xs = np.where(out_tilted[:, :, 2] > 150)
        assert len(xs) > 100
        mean_y_left = float(ys[xs < 190].mean())
        mean_y_right = float(ys[xs > 210].mean())
        assert mean_y_right > mean_y_left + 15.0, (
            f"Góc xoay Affine 2D bị ngược dấu! mean_y_left={mean_y_left:.1f}, mean_y_right={mean_y_right:.1f}"
        )

        # Kiểm tra co giãn theo khoảng cách 2 mắt (eye_dist lớn -> diện tích sticker lớn hơn)
        near_eyes = {"left_eye": (180, 200), "right_eye": (220, 200), "detected": True}
        far_eyes = {"left_eye": (140, 200), "right_eye": (260, 200), "detected": True}
        out_small = apply_face_sticker(canvas, bar_sticker, near_eyes, intensity=0.5, scale_factor=2.0)
        out_large = apply_face_sticker(canvas, bar_sticker, far_eyes, intensity=0.5, scale_factor=2.0)
        assert int(np.sum(out_large[:, :, 2] > 150)) > int(np.sum(out_small[:, :, 2] > 150)) * 3

    def test_face_sticker_safe_when_no_face_or_near_edge_and_all_presets(self, sample_frame_640):
        # Không tìm thấy mặt -> trả về bản sao ảnh gốc, không crash
        out_none = apply_effect(sample_frame_640, np.zeros((480, 640), dtype=np.float32), "face_sticker", face_points=None)
        assert np.array_equal(out_none, sample_frame_640)

        out_undetected = apply_face_sticker(
            sample_frame_640,
            cv2.imread(str(ASSETS_DIR / "glasses.png"), cv2.IMREAD_UNCHANGED),
            {"left_eye": None, "right_eye": None, "nose": None, "face_box": None, "detected": False},
        )
        assert np.array_equal(out_undetected, sample_frame_640)

        # Mặt sát mép trái trên (tràn khung) -> cắt biên an toàn không crash
        edge_face = {"left_eye": (5, 5), "right_eye": (45, 8), "nose": (25, 25), "detected": True}
        for name in ("glasses.png", "cat_ears.png"):
            st = cv2.imread(str(ASSETS_DIR / name), cv2.IMREAD_UNCHANGED)
            scale, offset_y = get_sticker_preset(ASSETS_DIR / name)
            out_edge = apply_face_sticker(
                sample_frame_640, st, edge_face, intensity=0.7, scale_factor=scale, offset_y_ratio=offset_y
            )
            assert out_edge.shape == sample_frame_640.shape and out_edge.dtype == np.uint8

    def test_bg_replace_with_all_sample_backgrounds_and_default_fallback(self, sample_frame_720):
        mask = np.ones((720, 1280), dtype=np.float32)
        # Fallback không truyền bg_image
        out_default = apply_effect(sample_frame_720, mask, "bg_replace", intensity=1.0, bg_image=None)
        assert out_default.shape == (720, 1280, 3) and out_default.dtype == np.uint8

        for bg_name in ("bg_office.jpg", "bg_beach.jpg"):
            bg = cv2.imread(str(ASSETS_DIR / bg_name), cv2.IMREAD_COLOR)
            out = apply_effect(sample_frame_720, mask, "bg_replace", intensity=1.0, bg_image=bg)
            assert out.shape == (720, 1280, 3) and out.dtype == np.uint8

    def test_bg_blur_normalized_eliminates_foreground_color_halo(self):
        """Kiểm tra Normalized Background-Only Blur không lem màu đỏ từ chủ thể sang nền xanh."""
        frame = np.full((240, 320, 3), (200, 30, 20), dtype=np.uint8)   # Nền xanh lam đồng nhất
        frame[60:180, 100:220] = (0, 0, 255)                            # Chủ thể đỏ rực ở giữa
        bg_mask = np.ones((240, 320), dtype=np.float32)
        bg_mask[60:180, 100:220] = 0.0

        out = apply_effect(frame, bg_mask, "bg_blur", intensity=0.9)
        # Điểm ảnh nền nằm ngay sát biên chủ thể (cách 4px) không được bị lem kênh đỏ R
        near_bg_red = float(out[120, 96, 2])
        assert near_bg_red < 35.0, f"Xóa phông bị lem quầng màu chủ thể sang nền (R={near_bg_red:.1f})"

    def test_decontaminate_foreground_removes_white_wall_spill_on_hair_edge(self):
        """Color Decontamination phải loại bớt màu tường trắng lem trên dải biên tóc bán trong suốt."""
        frame = np.full((120, 160, 3), (250, 250, 250), dtype=np.uint8)   # Tường trắng sáng
        frame[20:100, 40:120] = (20, 20, 20)                              # Tóc đen đậm bên trong
        # Dải biên bán trong suốt (alpha=0.5) bị pha 50% trắng tường -> xám sáng 135
        frame[20:100, 36:40] = (135, 135, 135)
        person_mask = np.zeros((120, 160), dtype=np.float32)
        person_mask[20:100, 40:120] = 1.0
        person_mask[20:100, 36:40] = 0.5

        cleaned = decontaminate_foreground(frame, person_mask)
        # Dải biên phải sẫm về màu tóc đen hơn rõ rệt, trong khi vùng nền và lõi giữ nguyên
        assert float(cleaned[60, 38].mean()) < 95.0
        assert np.array_equal(cleaned[60, 80], frame[60, 80])
        assert np.array_equal(cleaned[5, 5], frame[5, 5])

    def test_face_sticker_yaw_foreshortens_horizontally(self):
        """Khi mũi lệch hẳn về 1 bên mắt (quay mặt ngang), bề rộng nhãn dán phải co nhẹ theo phối cảnh."""
        canvas = np.zeros((300, 300, 3), dtype=np.uint8)
        bar = np.zeros((24, 180, 4), dtype=np.uint8)
        bar[:, :, 1] = 255
        bar[:, :, 3] = 255

        front = {"left_eye": (110, 150), "right_eye": (190, 150), "nose": (150, 175), "detected": True}
        turned = {"left_eye": (110, 150), "right_eye": (190, 150), "nose": (182, 175), "detected": True}

        out_front = apply_face_sticker(canvas, bar, front, intensity=0.5, scale_factor=2.0)
        out_turned = apply_face_sticker(canvas, bar, turned, intensity=0.5, scale_factor=2.0)

        w_front = int(np.ptp(np.where(out_front[:, :, 1] > 150)[1]))
        w_turned = int(np.ptp(np.where(out_turned[:, :, 1] > 150)[1]))
        assert w_turned < w_front - 10, f"Yaw phải co nhẹ chiều ngang kính (front={w_front}, turned={w_turned})"

    def test_invalid_effect_raises_value_error(self, sample_frame_640):
        mask = np.ones((480, 640), dtype=np.float32)
        with pytest.raises(ValueError):
            apply_effect(sample_frame_640, mask, "nonexistent_effect")


# =====================================================================
# KIỂM THỬ MODULE 4: TỔNG HỢP ẢNH, LƯỚI 2x2, FPS & LƯU ẢNH (src/compositor.py)
# =====================================================================


class TestModule4Compositor:
    def test_blend_with_mask_exact_formula(self):
        fg = np.full((60, 80, 3), [200, 100, 40], dtype=np.uint8)
        bg = np.full((60, 80, 3), [20, 220, 160], dtype=np.uint8)
        mask = np.zeros((60, 80), dtype=np.float32)
        mask[:20, :] = 0.0    # 100% bg
        mask[20:40, :] = 0.25 # 25% fg + 75% bg
        mask[40:, :] = 1.0    # 100% fg

        out = blend_with_mask(fg, bg, mask)
        assert out.shape == (60, 80, 3) and out.dtype == np.uint8
        assert np.array_equal(out[10, 10], bg[10, 10])
        assert np.array_equal(out[50, 10], fg[50, 10])

        expected_mid = (0.25 * fg[30, 10].astype(np.float32) + 0.75 * bg[30, 10].astype(np.float32)).astype(np.uint8)
        assert np.allclose(out[30, 10], expected_mid, atol=1)

    def test_build_comparison_grid_2x2_layout(self):
        # Dùng 4 nội dung có màu đặc trưng để xác nhận đúng vị trí 4 ô 2x2:
        # [1. Ảnh gốc (xanh lam) | 2. Mặt nạ thô (trắng 1.0)]
        # [3. Mặt nạ tinh chỉnh (xám 0.5) | 4. Kết quả (đỏ)]
        orig = np.full((480, 640, 3), (220, 20, 20), dtype=np.uint8)
        raw_mask = np.ones((480, 640), dtype=np.float32)
        ref_mask = np.full((480, 640), 0.5, dtype=np.float32)
        output = np.full((480, 640, 3), (20, 20, 220), dtype=np.uint8)

        grid = build_comparison_grid(orig, raw_mask, ref_mask, output)
        assert grid.shape == (480, 640, 3)
        assert grid.dtype == np.uint8

        # Lấy mẫu tâm mỗi ô (tránh vùng nhãn ở góc trên-trái)
        assert grid[120, 160, 0] > 200 and grid[120, 160, 2] < 40   # Ô 1: Ảnh gốc (lam)
        assert np.all(grid[120, 480] > 240)                         # Ô 2: Mặt nạ thô (trắng)
        assert np.all((grid[360, 160] > 110) & (grid[360, 160] < 145))  # Ô 3: Mặt nạ tinh chỉnh (xám)
        assert grid[360, 480, 2] > 200 and grid[360, 480, 0] < 40   # Ô 4: Kết quả (đỏ)

        # Kiểm tra mask_to_bgr độc lập
        m_bgr = mask_to_bgr(ref_mask)
        assert m_bgr.shape == (480, 640, 3) and m_bgr.dtype == np.uint8

    def test_fps_counter_and_step_averages(self):
        fps_counter = FPSCounter(window_size=10)
        assert fps_counter.get_fps() == 0.0

        for _ in range(3):
            fps_counter.start_frame()
            time.sleep(0.005)
            fps = fps_counter.end_frame({"seg": 4.0, "effect": 2.0})
            assert fps > 0.0

        avgs = fps_counter.get_step_averages()
        assert avgs["seg"] == pytest.approx(4.0, abs=1e-6)
        assert avgs["effect"] == pytest.approx(2.0, abs=1e-6)

        fps_counter.reset()
        assert fps_counter.get_fps() == 0.0
        assert fps_counter.get_step_averages() == {}

    def test_save_snapshot_writes_exact_png(self, sample_frame_640, tmp_path: Path):
        saved_path = save_snapshot(sample_frame_640, output_dir=tmp_path, prefix="test_snap")
        assert saved_path.exists()
        assert saved_path.suffix == ".png"
        assert saved_path.name.startswith("test_snap_")

        reloaded = cv2.imread(str(saved_path), cv2.IMREAD_COLOR)
        assert reloaded is not None
        assert np.array_equal(reloaded, sample_frame_640)


# =====================================================================
# KIỂM THỬ HÀM ĐO THỰC NGHIỆM (evaluate.py: IoU & ΔM_t)
# =====================================================================


class TestEvaluateMetrics:
    def test_compute_iou_and_mask_jitter_exact(self):
        from evaluate import compute_iou, compute_mask_jitter

        # Giao = 50x50 = 2500, Hợp = 100x50 + 100x50 - 2500 = 7500 -> IoU = 1/3
        pred = np.zeros((100, 100), dtype=np.float32)
        gt = np.zeros((100, 100), dtype=np.uint8)
        pred[:50, :100] = 0.9
        gt[:100, :50] = 255
        assert compute_iou(pred, gt) == pytest.approx(2500.0 / 7500.0, abs=1e-6)
        assert compute_iou(np.ones((20, 20), dtype=np.float32), np.full((20, 20), 255, dtype=np.uint8)) == 1.0

        # ΔM_t = mean(|M_t - M_(t-1)|): hai bước lệch đều 0.25 -> trung bình 0.25
        m0 = np.full((20, 20), 0.25, dtype=np.float32)
        m1 = np.full((20, 20), 0.50, dtype=np.float32)
        m2 = np.full((20, 20), 0.25, dtype=np.float32)
        assert compute_mask_jitter([m0, m1, m2]) == pytest.approx(0.25, abs=1e-6)

    def test_stationary_tc02_reduces_jitter_and_records_alpha(self, tmp_path: Path):
        from evaluate import (
            create_stationary_tc02_video,
            evaluate_tc02_stability,
            read_video_frames,
        )

        clip_path = tmp_path / "tc02_stay.mp4"
        create_stationary_tc02_video(video_path=clip_path, num_frames=20)
        frames = read_video_frames(clip_path, max_frames=20, size=(640, 480))
        rows = evaluate_tc02_stability(frames, warmup=4, ema_alpha=0.5)

        assert len(rows) == 2
        for r in rows:
            assert r["ema_alpha"] == pytest.approx(0.5, abs=1e-6)
            assert r["delta_off"] > 0.0
            assert r["delta_on"] < r["delta_off"], f"TC-02 đứng yên phải giảm ΔM_t cho {r['method']}"
            assert r["reduction_pct"] > 10.0

    def test_generate_all_evidence_outputs_4_grids(self, tmp_path: Path):
        from generate_evidence import generate_all_evidence

        res = generate_all_evidence(output_dir=tmp_path, ema_alpha=0.6)
        expected_files = [
            "tc01_classical_vs_mediapipe.png",
            "tc02_raw_vs_refined.png",
            "tc03_sticker_tracking.png",
            "tc04_lowlight_clahe.png",
            "evidence_summary.md",
        ]
        for fname in expected_files:
            fpath = tmp_path / fname
            assert fpath.exists() and fpath.stat().st_size > 0
            if fname.endswith(".png"):
                img = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
                assert img is not None and img.shape[0] >= 480 and img.shape[1] >= 640
        assert res["tc02"]["reduction_pct"] > 0.0
        assert res["tc04"]["l_mean_on"] > res["tc04"]["l_mean_off"]
        assert res["tc04"]["subject_l_std_on"] > res["tc04"]["subject_l_std_off"]

    def test_set_resolution_returns_false_when_reopen_fails(self, monkeypatch):
        import src.capture as capture_mod

        class _LiveCap:
            def isOpened(self) -> bool:
                return True

            def release(self) -> None:
                pass

        vs = VideoSource(source=0)
        vs.is_file = False
        vs.cap = _LiveCap()
        vs._backend = int(cv2.CAP_ANY)
        monkeypatch.setattr(capture_mod.sys, "platform", "win32")
        monkeypatch.setattr(vs, "open", lambda _src=None: False)

        assert vs.set_resolution(1280, 720) is False
        vs.cap = None

    def test_load_gt_masks_does_not_remap_out_of_range_numbered_mask(self, tmp_path: Path):
        from evaluate import load_ground_truth_masks

        gt_dir = tmp_path / "gt"
        gt_dir.mkdir()
        cv2.imwrite(str(gt_dir / "frame_0049.png"), np.full((60, 80), 255, dtype=np.uint8))

        # Tổng 35 khung -> mask đánh số 49 vượt phạm vi, KHÔNG được ánh xạ nhầm vào frame 0
        assert load_ground_truth_masks(gt_dir, total_frames=35) == {}
        # Tổng 50 khung -> giữ đúng chỉ số 49
        loaded = load_ground_truth_masks(gt_dir, total_frames=50)
        assert list(loaded.keys()) == [49]

    def test_generate_tc01_preserves_frame_49_gt_index(self, tmp_path: Path):
        from evaluate import create_sample_video
        from generate_evidence import generate_tc01_evidence

        vid = tmp_path / "vid50.mp4"
        create_sample_video(video_path=vid, gt_dir=None, num_frames=50)
        gt_dir = tmp_path / "gt49"
        gt_dir.mkdir()
        cv2.imwrite(str(gt_dir / "frame_0049.png"), np.full((480, 640), 255, dtype=np.uint8))

        res = generate_tc01_evidence(tmp_path / "out", vid, gt_dir=gt_dir)
        assert res["frame_index"] == 49
        assert "iou_mediapipe" in res

    def test_generate_all_evidence_does_not_overwrite_caller_gt_dir(self, tmp_path: Path, monkeypatch):
        import generate_evidence as ge

        custom_gt = tmp_path / "user_gt"
        custom_gt.mkdir()
        sentinel = np.full((480, 640), 123, dtype=np.uint8)
        sentinel_file = custom_gt / "frame_0005.png"
        cv2.imwrite(str(sentinel_file), sentinel)

        missing_default_vid = tmp_path / "missing_sample.mp4"
        monkeypatch.setattr(ge, "DEFAULT_VIDEO_PATH", missing_default_vid)
        monkeypatch.setattr(ge, "DEFAULT_TC02_VIDEO_PATH", tmp_path / "tc02.mp4")

        ge.generate_all_evidence(output_dir=tmp_path / "ev_out", gt_dir=custom_gt)

        # File mặt nạ của người dùng phải còn nguyên nội dung, không bị ghi đè hay xóa
        assert sentinel_file.exists()
        reloaded = cv2.imread(str(sentinel_file), cv2.IMREAD_GRAYSCALE)
        assert reloaded is not None and int(reloaded[0, 0]) == 123
        assert len(list(custom_gt.glob("*.png"))) == 1

    def test_generate_evidence_rejects_missing_explicit_paths(self, tmp_path: Path):
        from generate_evidence import generate_tc03_evidence, generate_tc04_evidence

        with pytest.raises(FileNotFoundError):
            generate_tc03_evidence(tmp_path, tc03_video=tmp_path / "not_found.mp4")
        with pytest.raises(FileNotFoundError):
            generate_tc04_evidence(tmp_path, tc04_video=tmp_path / "not_found.jpg")

    def test_generate_tc03_no_face_does_not_substitute_synthetic(self, tmp_path: Path):
        from generate_evidence import generate_tc03_evidence

        blank_vid = tmp_path / "blank.mp4"
        writer = cv2.VideoWriter(str(blank_vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 480))
        for _ in range(8):
            writer.write(np.full((480, 640, 3), 90, dtype=np.uint8))
        writer.release()

        res = generate_tc03_evidence(tmp_path / "out", tc03_video=blank_vid)
        assert res["status"] == "no_face_detected"
        assert res["path"] is None
        assert not (tmp_path / "out" / "tc03_sticker_tracking.png").exists()

    def test_generate_tc02_handles_short_video(self, tmp_path: Path):
        from evaluate import create_stationary_tc02_video
        from generate_evidence import generate_tc02_evidence

        short_vid = tmp_path / "short_4f.mp4"
        create_stationary_tc02_video(video_path=short_vid, num_frames=4)

        res = generate_tc02_evidence(tmp_path / "out", short_vid, ema_alpha=0.6)
        assert Path(res["path"]).exists()

    def test_read_video_frames_no_loop_by_default_and_max_gt_index(self, tmp_path: Path):
        from evaluate import create_sample_video, get_max_gt_frame_index, read_video_frames

        vid = tmp_path / "clip12.mp4"
        create_sample_video(video_path=vid, gt_dir=None, num_frames=12)
        # Yêu cầu đọc tối đa 50 khung nhưng video chỉ có 12 khung -> không được lặp vòng
        frames = read_video_frames(vid, max_frames=50, size=(640, 480))
        assert len(frames) == 12

        gt_dir = tmp_path / "gt60"
        gt_dir.mkdir()
        cv2.imwrite(str(gt_dir / "frame_0060.png"), np.full((60, 80), 255, dtype=np.uint8))
        assert get_max_gt_frame_index(gt_dir) == 60

    def test_generate_tc03_removes_stale_image_on_no_face(self, tmp_path: Path):
        from generate_evidence import generate_tc03_evidence

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        stale_png = out_dir / "tc03_sticker_tracking.png"
        cv2.imwrite(str(stale_png), np.zeros((10, 10, 3), dtype=np.uint8))
        assert stale_png.exists()

        blank_vid = tmp_path / "blank.mp4"
        writer = cv2.VideoWriter(str(blank_vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 480))
        for _ in range(6):
            writer.write(np.full((480, 640, 3), 80, dtype=np.uint8))
        writer.release()

        res = generate_tc03_evidence(out_dir, tc03_video=blank_vid)
        assert res["status"] == "no_face_detected"
        assert not stale_png.exists()

    def test_generate_tc03_validates_straight_and_order_independent_near_pose(self, tmp_path: Path):
        from evaluate import _draw_synthetic_person, _make_demo_room_bg
        from generate_evidence import generate_tc03_evidence

        bg = _make_demo_room_bg(640, 480)

        # Trường hợp 1: Khung thẳng mặt GẦN (1.25x) xuất hiện TRƯỚC khung thẳng mặt XA (1.0x)
        # -> vẫn phải nhận diện đủ tư thế gần camera (không phụ thuộc thứ tự khung hình).
        vid_order = tmp_path / "near_first.mp4"
        w1 = cv2.VideoWriter(str(vid_order), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 480))
        for tilt_deg, scale in [(0.0, 1.25), (0.0, 1.0), (16.0, 1.0), (-16.0, 1.0)]:
            frame, _ = _draw_synthetic_person(bg, 320, 240, tilt_deg=tilt_deg, person_scale=scale)
            w1.write(frame)
        w1.release()

        res_order = generate_tc03_evidence(tmp_path / "out1", tc03_video=vid_order)
        assert res_order["status"] == "ok"
        assert res_order["missing_poses"] == []

        # Trường hợp 2: Mọi khung đều nghiêng đầu mạnh (18°) -> phải báo thiếu "thẳng mặt".
        vid_tilted = tmp_path / "all_tilted.mp4"
        w2 = cv2.VideoWriter(str(vid_tilted), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 480))
        for _ in range(4):
            frame, _ = _draw_synthetic_person(bg, 320, 240, tilt_deg=18.0, person_scale=1.0)
            w2.write(frame)
        w2.release()

        res_tilted = generate_tc03_evidence(tmp_path / "out2", tc03_video=vid_tilted)
        assert "thẳng mặt" in res_tilted["missing_poses"]
        assert res_tilted["poses"][0]["covered"] is False



