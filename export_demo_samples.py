"""
Xuất trọn bộ 11 mẫu hiệu ứng (Bảng 3.1), lưới tổng hợp 11 hiệu ứng và ảnh so sánh
trước/sau nâng cấp độ chính xác từ một khung hình người thật (webcam hoặc video).

Cách dùng trực tiếp từ dòng lệnh:
    python export_demo_samples.py --image outputs/webcam_capture.png
    python export_demo_samples.py --video sample/real_person_sample.mp4 --frame 45
"""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np

from src import (
    MaskSegmenter,
    apply_effect,
    build_comparison_grid,
    feather_mask,
    get_sticker_preset,
    refine_morphology,
)


APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
DEFAULT_OUT_DIR = APP_DIR / "outputs" / "demo_11_effects"


def _write_or_raise(path: Path, img: np.ndarray) -> Path:
    """Ghi ảnh ra đĩa và ném lỗi rõ ràng nếu OpenCV ghi thất bại."""
    if not cv2.imwrite(str(path), img):
        raise OSError(f"Không ghi được tệp ảnh: {path}")
    return path


def _draw_caption_bar(img_bgr: np.ndarray, title: str) -> np.ndarray:
    """Vẽ thanh nhãn tối mảnh ở cạnh dưới của ô ảnh minh họa."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    bar_h = max(28, int(round(h * 0.095)))
    overlay = out[h - bar_h : h, :]
    out[h - bar_h : h, :] = (overlay * 0.30).astype(np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(0.68, w / 860.0))
    thickness = 1 if scale < 0.55 else 2
    (tw, th), _ = cv2.getTextSize(title, font, scale, thickness)
    x = max(8, (w - tw) // 2)
    y = h - (bar_h - th) // 2
    cv2.putText(out, title, (x, y), font, scale, (245, 248, 250), thickness, cv2.LINE_AA)
    return out


def _legacy_bg_pipeline(frame_bgr: np.ndarray, seg: MaskSegmenter) -> tuple[np.ndarray, np.ndarray]:
    """Mô phỏng pipeline cũ (selfie 244KB + đảo mask trước morphology + blur toàn ảnh) để đối chứng."""
    raw_person, _, _ = seg.segment(
        frame_bgr, roi="person", method="mediapipe", refine=False, source_id="legacy_cmp", mp_model="selfie"
    )
    raw_bg = 1.0 - raw_person
    morph_bg = refine_morphology(raw_bg, open_size=5, close_size=9, threshold=0.5)
    soft_bg = feather_mask(morph_bg, blur_size=11)
    blurred_full = cv2.GaussianBlur(frame_bgr, (31, 31), 0)
    w1 = soft_bg[:, :, np.newaxis]
    out_legacy = np.clip(w1 * blurred_full.astype(np.float32) + (1.0 - w1) * frame_bgr.astype(np.float32), 0, 255).astype(np.uint8)
    return soft_bg, out_legacy


def export_11_effects_from_frame(
    frame_bgr: np.ndarray,
    output_dir: str | Path = DEFAULT_OUT_DIR,
    bg_image: np.ndarray | None = None,
    intensity: float = 0.78,
) -> dict[str, Path]:
    """
    Xuất toàn bộ 11 mẫu hiệu ứng (thêm biến thể tai mèo cho face_sticker), lưới tổng hợp 4x3,
    lưới 2x2 chuẩn và ảnh đối chứng trước/sau nâng cấp độ chính xác.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Lưu khung hình gốc làm nguồn đối chứng
    raw_path = _write_or_raise(out_dir / "00_original.png", frame_bgr)

    # Nạp ảnh nền & nhãn dán thực tế
    if bg_image is None:
        bg_candidate = ASSETS_DIR / "bg_office_modern.jpg"
        if not bg_candidate.exists():
            bg_candidate = ASSETS_DIR / "bg_office.jpg"
        bg_image = cv2.imread(str(bg_candidate), cv2.IMREAD_COLOR) if bg_candidate.exists() else None

    glasses = cv2.imread(str(ASSETS_DIR / "glasses.png"), cv2.IMREAD_UNCHANGED)
    cat_ears = cv2.imread(str(ASSETS_DIR / "cat_ears.png"), cv2.IMREAD_UNCHANGED)
    g_scale, g_off = get_sticker_preset(ASSETS_DIR / "glasses.png")
    c_scale, c_off = get_sticker_preset(ASSETS_DIR / "cat_ears.png")

    seg = MaskSegmenter(infer_width=320, mp_model="multiclass")
    saved: dict[str, Path] = {"original": raw_path}
    try:
        # Tách mặt nạ cho 3 vùng ROI bằng mô hình chính xác cao (multiclass + 5 nâng cấp DIP)
        raw_face, ref_face, face_pts = seg.segment(
            frame_bgr, roi="face", method="mediapipe", refine=True, source_id="exp_face"
        )
        raw_person, ref_person, _ = seg.segment(
            frame_bgr, roi="person", method="mediapipe", refine=True, source_id="exp_person"
        )
        raw_bg, ref_bg, _ = seg.segment(
            frame_bgr, roi="background", method="mediapipe", refine=True, source_id="exp_bg"
        )

        specs = [
            ("01_face_blur", "1. Face Blur (Gaussian)", ref_face, "face_blur", {}),
            ("02_face_mosaic", "2. Face Mosaic", ref_face, "face_mosaic", {}),
            ("03_face_smooth", "3. Face Smooth (Bilateral)", ref_face, "face_smooth", {}),
            (
                "04_face_sticker_glasses",
                "4. Face Sticker (Glasses)",
                ref_face,
                "face_sticker",
                {"sticker_image": glasses, "sticker_scale": g_scale, "sticker_offset_y": g_off},
            ),
            ("05_person_gray", "5. Person Grayscale", ref_person, "person_gray", {}),
            ("06_person_clahe", "6. Person CLAHE (LAB)", ref_person, "person_clahe", {}),
            ("07_person_sketch", "7. Person Sketch (Sobel/Canny)", ref_person, "person_sketch", {}),
            ("08_person_glow", "8. Person Glow (Outward)", ref_person, "person_glow", {}),
            ("09_bg_blur", "9. BG Blur (Halo-Free)", ref_bg, "bg_blur", {}),
            ("10_bg_replace", "10. BG Replace", ref_bg, "bg_replace", {"bg_image": bg_image}),
            ("11_bg_cartoon", "11. BG Cartoon", ref_bg, "bg_cartoon", {}),
        ]

        grid_tiles: list[np.ndarray] = [_draw_caption_bar(frame_bgr, "0. Anh goc (Input)")]
        bg_blur_out = None

        for key, label, mask, eff_name, extra in specs:
            eff_intensity = 1.0 if eff_name in ("person_gray", "bg_replace") else intensity
            out_img = apply_effect(
                frame_bgr,
                mask=mask,
                effect_name=eff_name,
                intensity=eff_intensity,
                face_points=face_pts,
                bg_image=extra.get("bg_image", bg_image),
                sticker_image=extra.get("sticker_image"),
                sticker_scale=extra.get("sticker_scale", 2.3),
                sticker_offset_y=extra.get("sticker_offset_y", 0.0),
            )
            fpath = _write_or_raise(out_dir / f"{key}.png", out_img)
            saved[key] = fpath
            grid_tiles.append(_draw_caption_bar(out_img, label))
            if eff_name == "bg_blur":
                bg_blur_out = out_img

        # Xuất thêm mẫu tai mèo (cat_ears.png) cho hiệu ứng nhãn dán
        if cat_ears is not None:
            out_cat = apply_effect(
                frame_bgr,
                mask=ref_face,
                effect_name="face_sticker",
                intensity=intensity,
                face_points=face_pts,
                sticker_image=cat_ears,
                sticker_scale=c_scale,
                sticker_offset_y=c_off,
            )
            cat_path = _write_or_raise(out_dir / "04b_face_sticker_cat_ears.png", out_cat)
            saved["04b_face_sticker_cat_ears"] = cat_path

        # Dựng bảng tổng hợp 12 ô (Ảnh gốc + 11 hiệu ứng) bố cục 3 hàng x 4 cột
        tile_w, tile_h = 400, int(round(400 * frame_bgr.shape[0] / max(1, frame_bgr.shape[1])))
        resized_tiles = [cv2.resize(t, (tile_w, tile_h), interpolation=cv2.INTER_AREA) for t in grid_tiles]
        rows = [np.hstack(resized_tiles[r * 4 : (r + 1) * 4]) for r in range(3)]
        showcase_grid = np.vstack(rows)
        grid_path = _write_or_raise(out_dir / "demo_11_effects_grid.png", showcase_grid)
        saved["grid_11_effects"] = grid_path

        # Dựng khung đối chứng 2x2 cho bg_blur
        if bg_blur_out is not None:
            grid_2x2 = build_comparison_grid(frame_bgr, raw_bg, ref_bg, bg_blur_out)
            g2x2_path = _write_or_raise(out_dir / "demo_grid_2x2_bg_blur.png", grid_2x2)
            saved["grid_2x2"] = g2x2_path

            # Đối chứng trực quan Trước (Selfie cũ + blur lem viền) vs Sau (Multiclass + 5 tối ưu DIP)
            old_mask, old_blur = _legacy_bg_pipeline(frame_bgr, seg)
            old_mask_bgr = cv2.cvtColor(np.clip(old_mask * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            new_mask_bgr = cv2.cvtColor(np.clip(ref_bg * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

            cw, ch = 480, int(round(480 * frame_bgr.shape[0] / max(1, frame_bgr.shape[1])))
            c1 = _draw_caption_bar(cv2.resize(old_mask_bgr, (cw, ch)), "Truoc: Mat na cu (Selfie + dao morph)")
            c2 = _draw_caption_bar(cv2.resize(new_mask_bgr, (cw, ch)), "Sau: Multiclass + Guided Filter")
            c3 = _draw_caption_bar(cv2.resize(old_blur, (cw, ch)), "Truoc: Xoa phong cu (lem halo)")
            c4 = _draw_caption_bar(cv2.resize(bg_blur_out, (cw, ch)), "Sau: Normalized BG Blur (khong halo)")
            cmp_img = np.vstack((np.hstack((c1, c2)), np.hstack((c3, c4))))
            cmp_path = _write_or_raise(out_dir / "compare_before_after_accuracy.png", cmp_img)
            saved["compare_accuracy"] = cmp_path
    finally:
        seg.close()

    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Xuất 11 mẫu hiệu ứng từ ảnh hoặc video người thật.")
    parser.add_argument("--image", type=str, default=None, help="Đường dẫn ảnh người thật (.png/.jpg).")
    parser.add_argument("--video", type=str, default=None, help="Đường dẫn video người thật (.mp4).")
    parser.add_argument("--frame", type=int, default=30, help="Chỉ số khung hình cần trích từ video.")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Thư mục lưu kết quả.")
    args = parser.parse_args()

    frame_bgr = None
    if args.image:
        frame_bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    elif args.video:
        cap = cv2.VideoCapture(args.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, args.frame))
        ok, frame_bgr = cap.read()
        cap.release()
        if not ok:
            frame_bgr = None

    if frame_bgr is None:
        raise SystemExit("Không đọc được khung hình đầu vào. Truyền --image hoặc --video hợp lệ.")

    saved = export_11_effects_from_frame(frame_bgr, output_dir=args.out_dir)
    print(f"Đã xuất {len(saved)} ảnh mẫu vào: {args.out_dir}")
    for k, p in saved.items():
        print(f"  - {k}: {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
