"""
Script tự động tạo bộ ảnh minh chứng đối chứng 2x2 cho Phần 4 báo cáo (TC-01 .. TC-04).

Xuất 4 ảnh trực quan vào thư mục outputs/evidence/ (hoặc thư mục chỉ định qua --output-dir):
- tc01_classical_vs_mediapipe.png: So sánh nhánh Cổ điển (MOG2 + HSV/YCrCb) với MediaPipe trên cùng khung hình.
- tc02_raw_vs_refined.png:         So sánh mặt nạ thô vs sau tinh chỉnh (Opening -> Closing -> Gaussian -> EMA)
                                   trên chuỗi đứng yên kèm hệ số α và mức giảm ΔM_t.
- tc03_sticker_tracking.png:       Minh họa nhãn dán Affine 2D (kính / tai mèo) qua 4 tư thế:
                                   thẳng mặt, nghiêng trái, nghiêng phải và thay đổi khoảng cách (co giãn).
- tc04_lowlight_clahe.png:         So sánh khung hình thiếu sáng / ngược sáng khi Tắt vs Bật CLAHE (LAB - kênh L).

Hỗ trợ truyền dữ liệu người thật (1 lệnh thay toàn bộ ảnh mẫu bằng video tự quay của nhóm):
    python generate_evidence.py
    python generate_evidence.py --video real.mp4 --gt-dir real_gt/ --tc02-video stay.mp4 --tc03-video tilt.mp4 --tc04-video dark.mp4
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import cv2
import numpy as np

from evaluate import (
    ASSETS_DIR,
    DEFAULT_GT_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TC02_VIDEO_PATH,
    DEFAULT_VIDEO_PATH,
    _draw_synthetic_person,
    _make_demo_room_bg,
    compute_iou,
    compute_mask_jitter,
    create_sample_video,
    create_stationary_tc02_video,
    load_ground_truth_masks,
)
from src import (
    MaskSegmenter,
    VideoSource,
    apply_clahe_lab,
    apply_effect,
    build_comparison_grid,
    get_sticker_preset,
    mask_to_bgr,
)


def _read_frames_no_loop(video_path: Path, max_frames: int, size: tuple[int, int]) -> list[np.ndarray]:
    """Đọc tối đa max_frames khung hình từ tệp video mà KHÔNG tự lặp khi hết tệp."""
    frames: list[np.ndarray] = []
    source = VideoSource(source=video_path, size=size, mirror=False, enable_clahe=False, loop_video=False)
    if not source.open():
        raise FileNotFoundError(f"Không mở được video minh chứng: {video_path}")
    try:
        for _ in range(max_frames):
            ok, frame = source.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    finally:
        source.release()
    if not frames:
        raise RuntimeError(f"Video không có khung hình hợp lệ: {video_path}")
    return frames


def _list_numbered_gt_files(gt_dir: Path | None) -> dict[int, Path]:
    """Lập bảng {chỉ_số_khung: đường_dẫn_png} cho các mặt nạ chuẩn có đánh số (chưa đọc ảnh vào RAM)."""
    if gt_dir is None or not gt_dir.exists():
        return {}
    numbered: dict[int, Path] = {}
    for path in sorted(gt_dir.glob("*.png")):
        match = re.search(r"(\d+)", path.stem)
        if match:
            numbered[int(match.group(1))] = path
    return numbered


def _probe_frame_count(video_path: Path) -> int:
    """Ước lượng nhanh tổng số khung hình từ metadata video (0 nếu không xác định được)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return max(0, count)
    finally:
        cap.release()


DEFAULT_EVIDENCE_DIR = DEFAULT_OUTPUT_DIR / "evidence"


def _draw_label(tile_bgr: np.ndarray, text: str) -> np.ndarray:
    """Vẽ nhãn chữ trắng trên nền tối góc trên-trái mỗi ô ảnh 2x2."""
    out = tile_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52 if out.shape[1] >= 420 else 0.44
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 8, 6
    bw = min(out.shape[1], tw + pad_x * 2)
    bh = min(out.shape[0], th + baseline + pad_y * 2)
    out[0:bh, 0:bw] = (out[0:bh, 0:bw] * 0.40).astype(np.uint8)
    cv2.putText(out, text, (pad_x, pad_y + th), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def _compose_2x2(
    tiles: list[tuple[np.ndarray, str]],
    tile_size: tuple[int, int] = (480, 360),
) -> np.ndarray:
    """Ghép 4 cặp (ảnh BGR, tiêu đề ASCII) thành lưới 2x2 sắc nét có viền phân tách."""
    tw, th = tile_size
    rendered = []
    for img, label in tiles:
        resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        rendered.append(_draw_label(resized, label))

    top = np.hstack((rendered[0], rendered[1]))
    bottom = np.hstack((rendered[2], rendered[3]))
    grid = np.vstack((top, bottom))

    cv2.line(grid, (tw, 0), (tw, grid.shape[0] - 1), (80, 80, 80), 2)
    cv2.line(grid, (0, th), (grid.shape[1] - 1, th), (80, 80, 80), 2)
    return grid


def _draw_mask_contours(
    frame_bgr: np.ndarray,
    mp_mask: np.ndarray,
    classical_mask: np.ndarray,
) -> np.ndarray:
    """Vẽ đường bao đối chứng: Xanh lá = MediaPipe, Đỏ = Cổ điển."""
    out = frame_bgr.copy()
    cls_u8 = ((classical_mask >= 0.5).astype(np.uint8)) * 255
    mp_u8 = ((mp_mask >= 0.5).astype(np.uint8)) * 255

    c_cls, _ = cv2.findContours(cls_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c_mp, _ = cv2.findContours(mp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, c_cls, -1, (40, 40, 235), 2)
    cv2.drawContours(out, c_mp, -1, (40, 220, 60), 2)
    return out


def generate_tc01_evidence(
    output_dir: Path,
    video_path: Path,
    gt_dir: Path | None = None,
) -> dict:
    """
    TC-01: Tạo ảnh đối chứng 2x2 so sánh Cổ điển (MOG2 + HSV/YCrCb) vs MediaPipe.
    Đọc cuốn chiếu từng khung hình (streaming) thay vì giữ toàn bộ khung vào RAM,
    đảm bảo an toàn bộ nhớ ngay cả khi chỉ số mặt nạ GT rất lớn.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Không tìm thấy video TC-01: {video_path}")

    numbered_gt = _list_numbered_gt_files(gt_dir)
    target_idx: int | None = None
    gt_mask: np.ndarray | None = None
    frame: np.ndarray | None = None
    cls_mask = np.zeros((480, 640), dtype=np.float32)
    mp_mask = np.zeros((480, 640), dtype=np.float32)

    if numbered_gt:
        # Ưu tiên chọn chỉ số GT ở giữa nằm trong độ dài clip (nếu metadata đọc được)
        est_total = _probe_frame_count(video_path)
        candidates = sorted(idx for idx in numbered_gt if est_total <= 0 or idx < est_total)
        if not candidates:
            candidates = sorted(numbered_gt.keys())
        desired_idx = candidates[len(candidates) // 2]

        # Đọc cuốn chiếu tới desired_idx, chỉ giữ lại đúng 1 khung ảnh & cặp mặt nạ đích trong RAM
        source = VideoSource(source=video_path, size=(640, 480), mirror=False, enable_clahe=False, loop_video=False)
        if not source.open():
            raise FileNotFoundError(f"Không mở được video minh chứng: {video_path}")
        seg_cls = MaskSegmenter(infer_width=320)
        seg_mp = MaskSegmenter(infer_width=320)
        last_gt_hit: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None
        last_seen: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None
        try:
            for i in range(desired_idx + 1):
                ok, cur_frame = source.read()
                if not ok or cur_frame is None:
                    break
                _, cur_cls, _ = seg_cls.segment(
                    cur_frame, roi="person", method="classical", refine=True, source_id="ev_tc01_cls"
                )
                _, cur_mp, _ = seg_mp.segment(
                    cur_frame, roi="person", method="mediapipe", refine=True, source_id="ev_tc01_mp"
                )
                last_seen = (i, cur_frame, cur_cls, cur_mp)
                if i in numbered_gt:
                    last_gt_hit = last_seen
                if i == desired_idx:
                    break
        finally:
            source.release()
            seg_cls.close()
            seg_mp.close()

        chosen_hit = last_gt_hit if last_gt_hit is not None else last_seen
        if chosen_hit is None:
            raise RuntimeError(f"Video không có khung hình hợp lệ: {video_path}")
        target_idx, frame, cls_mask, mp_mask = chosen_hit
        if target_idx in numbered_gt:
            gt_mask = cv2.imread(str(numbered_gt[target_idx]), cv2.IMREAD_GRAYSCALE)
    else:
        # Không có GT đánh số: chỉ đọc tối đa 50 khung ngắn rồi chọn khung giữa
        frames = _read_frames_no_loop(video_path, max_frames=50, size=(640, 480))
        gt_masks = load_ground_truth_masks(gt_dir, len(frames)) if (gt_dir and gt_dir.exists()) else {}
        if gt_masks:
            sorted_gt = sorted(gt_masks.keys())
            target_idx = sorted_gt[len(sorted_gt) // 2]
            gt_mask = gt_masks[target_idx]
        else:
            target_idx = min(len(frames) - 1, max(0, len(frames) // 2))

        seg_cls = MaskSegmenter(infer_width=320)
        seg_mp = MaskSegmenter(infer_width=320)
        try:
            for i in range(target_idx + 1):
                _, cls_mask, _ = seg_cls.segment(
                    frames[i], roi="person", method="classical", refine=True, source_id="ev_tc01_cls"
                )
                _, mp_mask, _ = seg_mp.segment(
                    frames[i], roi="person", method="mediapipe", refine=True, source_id="ev_tc01_mp"
                )
        finally:
            seg_cls.close()
            seg_mp.close()
        frame = frames[target_idx]

    cls_iou_txt = ""
    mp_iou_txt = ""
    metrics: dict = {"frame_index": target_idx}

    if gt_mask is not None:
        gt = gt_mask
        if gt.shape[:2] != frame.shape[:2]:
            gt = cv2.resize(gt, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        iou_cls = compute_iou(cls_mask, gt)
        iou_mp = compute_iou(mp_mask, gt)
        cls_iou_txt = f" (IoU={iou_cls:.3f})"
        mp_iou_txt = f" (IoU={iou_mp:.3f})"
        metrics["iou_classical"] = iou_cls
        metrics["iou_mediapipe"] = iou_mp

    contour_vis = _draw_mask_contours(frame, mp_mask, cls_mask)
    grid = _compose_2x2(
        [
            (frame, f"1. Anh goc (Frame #{target_idx})"),
            (mask_to_bgr(cls_mask), f"2. Co dien MOG2+Skin{cls_iou_txt}"),
            (mask_to_bgr(mp_mask), f"3. MediaPipe Refined{mp_iou_txt}"),
            (contour_vis, "4. Bien tach: Xanh=MP, Do=Co dien"),
        ]
    )

    out_path = output_dir / "tc01_classical_vs_mediapipe.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    metrics["path"] = str(out_path)
    return metrics


def generate_tc02_evidence(
    output_dir: Path,
    tc02_video: Path,
    ema_alpha: float = 0.6,
) -> dict:
    """TC-02: Tạo ảnh đối chứng 2x2 giữa Mặt nạ thô và Mặt nạ tinh chỉnh (MediaPipe) trên chuỗi đứng yên."""
    if not tc02_video.exists():
        raise FileNotFoundError(f"Không tìm thấy video TC-02: {tc02_video}")

    frames = _read_frames_no_loop(tc02_video, max_frames=40, size=(640, 480))
    start_idx = min(5, max(0, len(frames) - 3))
    seg_off = MaskSegmenter(infer_width=320)
    seg_on = MaskSegmenter(infer_width=320)

    raw_masks: list[np.ndarray] = []
    ref_masks: list[np.ndarray] = []
    last_frame = frames[-1]
    try:
        for i, frame in enumerate(frames):
            raw_m, _, _ = seg_off.segment(
                frame, roi="background", method="mediapipe", refine=False, source_id="ev_tc02_off"
            )
            _, ref_m, _ = seg_on.segment(
                frame,
                roi="background",
                method="mediapipe",
                refine=True,
                ema_alpha=ema_alpha,
                source_id="ev_tc02_on",
            )
            if i >= start_idx:
                raw_masks.append(raw_m)
                ref_masks.append(ref_m)
            last_frame = frame
    finally:
        seg_off.close()
        seg_on.close()

    delta_off = compute_mask_jitter(raw_masks)
    delta_on = compute_mask_jitter(ref_masks)
    reduction_pct = ((delta_off - delta_on) / delta_off * 100.0) if delta_off > 1e-9 else 0.0

    raw_vis = raw_masks[-1]
    ref_vis = ref_masks[-1]
    output_bgr = apply_effect(last_frame, ref_vis, "bg_blur", intensity=0.75)

    grid = build_comparison_grid(last_frame, raw_vis, ref_vis, output_bgr, target_size=(960, 720))
    banner = (
        f"TC-02 MediaPipe Stationary (alpha={ema_alpha:.2f}): "
        f"dM_off={delta_off:.5f} -> dM_on={delta_on:.5f} (-{reduction_pct:.1f}%)"
    )
    cv2.rectangle(grid, (0, grid.shape[0] - 32), (grid.shape[1], grid.shape[0]), (20, 20, 20), -1)
    cv2.putText(
        grid,
        banner,
        (12, grid.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    out_path = output_dir / "tc02_raw_vs_refined.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    return {
        "path": str(out_path),
        "ema_alpha": ema_alpha,
        "delta_off": delta_off,
        "delta_on": delta_on,
        "reduction_pct": reduction_pct,
    }


def _face_pose_stats(face_points: dict) -> tuple[float, float]:
    """Trả về (góc nghiêng độ theta, khoảng cách hai mắt pixel) từ face_points."""
    le = face_points.get("left_eye")
    re_pt = face_points.get("right_eye")
    if le is None or re_pt is None:
        return 0.0, 0.0
    dx = float(re_pt[0] - le[0])
    dy = float(re_pt[1] - le[1])
    return math.degrees(math.atan2(dy, dx)), math.hypot(dx, dy)


def generate_tc03_evidence(
    output_dir: Path,
    tc03_video: Path | None = None,
    sticker_path: Path | None = None,
) -> dict:
    """
    TC-03: Minh họa gắn nhãn dán Affine 2D (glasses.png / cat_ears.png) qua 4 tư thế:
    thẳng mặt, nghiêng trái, nghiêng phải và thay đổi khoảng cách camera.
    """
    st_path = sticker_path if sticker_path is not None else (ASSETS_DIR / "glasses.png")
    sticker_img = cv2.imread(str(st_path), cv2.IMREAD_UNCHANGED)
    if sticker_img is None:
        raise FileNotFoundError(f"Không đọc được tệp nhãn dán: {st_path}")
    st_scale, st_offset_y = get_sticker_preset(st_path)

    seg = MaskSegmenter(infer_width=320)
    tiles: list[tuple[np.ndarray, str]] = []
    pose_metrics: list[dict] = []
    missing_poses: list[str] = []
    inspected_frames = 0
    is_synthetic = tc03_video is None

    try:
        if tc03_video is not None:
            if not tc03_video.exists():
                raise FileNotFoundError(f"Không tìm thấy video TC-03: {tc03_video}")

            # Chỉ lọc từ video người dùng cung cấp (tối đa 180 khung đầu), KHÔNG thay bằng ảnh tổng hợp
            frames = _read_frames_no_loop(tc03_video, max_frames=180, size=(640, 480))
            inspected_frames = len(frames)
            detected_samples = []
            for idx, frame in enumerate(frames):
                raw_m, _, fp = seg.segment(frame, roi="face", method="mediapipe", refine=False, source_id="ev_tc03")
                if fp.get("detected"):
                    theta, eye_dist = _face_pose_stats(fp)
                    detected_samples.append((idx, frame, raw_m, fp, theta, eye_dist))

            out_path = output_dir / "tc03_sticker_tracking.png"
            if not detected_samples:
                # Xóa ảnh cũ (nếu còn từ lần chạy trước) để không gây hiểu nhầm cho lần chạy không có mặt
                if out_path.exists():
                    out_path.unlink()
                return {
                    "path": None,
                    "status": "no_face_detected",
                    "sticker": st_path.name,
                    "source": tc03_video.name,
                    "inspected_frames": inspected_frames,
                    "poses": [],
                    "missing_poses": ["thẳng mặt", "nghiêng trái", "nghiêng phải", "gần camera"],
                }

            # Chọn tư thế thẳng mặt theo ngưỡng góc trung lập |theta| <= 8°; trong nhóm thẳng mặt,
            # ưu tiên khung ở xa hơn (khoảng cách mắt nhỏ hơn) để không làm ẩn khung "gần camera".
            neutral_samples = [s for s in detected_samples if abs(s[4]) <= 8.0]
            has_straight = len(neutral_samples) > 0
            if has_straight:
                straight = min(neutral_samples, key=lambda x: (x[5], abs(x[4])))
            else:
                straight = min(detected_samples, key=lambda x: abs(x[4]))

            tilt_left = min(detected_samples, key=lambda x: x[4])
            tilt_right = max(detected_samples, key=lambda x: x[4])
            nearest = max(detected_samples, key=lambda x: x[5])

            # Kiểm tra độ phủ thực tế cho đủ cả 4 tư thế (kể cả thẳng mặt)
            has_left = tilt_left[4] <= -4.0 and tilt_left[0] != straight[0]
            has_right = tilt_right[4] >= 4.0 and tilt_right[0] != straight[0]
            far_baseline = straight if has_straight else min(detected_samples, key=lambda x: x[5])
            has_near = (nearest[5] / max(far_baseline[5], 1e-5)) >= 1.10 and nearest[0] != far_baseline[0]
            if not has_straight:
                missing_poses.append("thẳng mặt")
            if not has_left:
                missing_poses.append("nghiêng trái")
            if not has_right:
                missing_poses.append("nghiêng phải")
            if not has_near:
                missing_poses.append("gần camera")

            chosen = [
                ("1. Thang mat", straight, has_straight),
                ("2. Nghieng trai", tilt_left, has_left),
                ("3. Nghieng phai", tilt_right, has_right),
                ("4. Gan camera", nearest, has_near),
            ]
            for prefix, (idx, frame, raw_m, fp, theta, eye_dist), covered in chosen:
                vis = apply_effect(
                    frame,
                    raw_m,
                    "face_sticker",
                    intensity=0.7,
                    face_points=fp,
                    sticker_image=sticker_img,
                    sticker_scale=st_scale,
                    sticker_offset_y=st_offset_y,
                )
                suffix = "" if covered else " [thieu]"
                label = f"{prefix}{suffix} (#{idx}, {theta:+.1f} deg, d={eye_dist:.0f}px)"
                tiles.append((vis, label))
                pose_metrics.append(
                    {
                        "pose": prefix,
                        "theta_deg": theta,
                        "eye_dist_px": eye_dist,
                        "frame": idx,
                        "covered": covered,
                    }
                )
        else:
            # Chế độ mẫu tổng hợp (chỉ dùng khi tc03_video is None): 4 tư thế chuẩn hóa
            bg = _make_demo_room_bg(640, 480)
            specs = [
                ("1. Thang mat", 0.0, 1.0),
                ("2. Nghieng trai", 16.0, 1.0),
                ("3. Nghieng phai", -16.0, 1.0),
                ("4. Gan hon (1.25x)", 0.0, 1.25),
            ]
            inspected_frames = len(specs)
            for prefix, tilt_deg, scale in specs:
                frame, _ = _draw_synthetic_person(
                    bg, center_x=320, center_y=240, tilt_deg=tilt_deg, person_scale=scale
                )
                raw_m, _, fp = seg.segment(frame, roi="face", method="mediapipe", refine=False, source_id="ev_tc03_syn")
                theta, eye_dist = _face_pose_stats(fp)
                vis = apply_effect(
                    frame,
                    raw_m,
                    "face_sticker",
                    intensity=0.7,
                    face_points=fp,
                    sticker_image=sticker_img,
                    sticker_scale=st_scale,
                    sticker_offset_y=st_offset_y,
                )
                label = f"{prefix} (theta={theta:+.1f} deg, d={eye_dist:.0f}px)"
                tiles.append((vis, label))
                pose_metrics.append({"pose": prefix, "theta_deg": theta, "eye_dist_px": eye_dist, "covered": True})
    finally:
        seg.close()

    grid = _compose_2x2(tiles)
    out_path = output_dir / "tc03_sticker_tracking.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    return {
        "path": str(out_path),
        "status": "ok" if not missing_poses else "partial_poses",
        "sticker": st_path.name,
        "synthetic": is_synthetic,
        "inspected_frames": inspected_frames,
        "poses": pose_metrics,
        "missing_poses": missing_poses,
    }


def _make_lowlight_backlit_sample() -> tuple[np.ndarray, np.ndarray]:
    """
    Tạo khung hình thiếu sáng / ngược sáng (cửa sổ sau sáng gắt, chủ thể tối tương phản thấp)
    để đánh giá tác dụng của tiền xử lý CLAHE trên kênh L (không gian màu LAB).
    """
    bg = _make_demo_room_bg(640, 480)
    # Tăng sáng mạnh vùng cửa sổ sau lưng để tạo bối cảnh ngược sáng
    win_x1, win_y1 = int(640 * 0.05), int(480 * 0.10)
    win_x2, win_y2 = int(640 * 0.30), int(480 * 0.58)
    frame_normal, gt_mask = _draw_synthetic_person(bg, center_x=320, center_y=240, tilt_deg=0.0)

    dark = np.clip(frame_normal.astype(np.float32) * 0.24 + 6.0, 0, 255).astype(np.uint8)
    # Cửa sổ ngược sáng giữ độ chói cao phía sau nền
    bg_only = gt_mask < 128
    win_region = np.zeros((480, 640), dtype=bool)
    win_region[win_y1:win_y2, win_x1:win_x2] = True
    dark[win_region & bg_only] = np.clip(
        frame_normal[win_region & bg_only].astype(np.float32) * 1.15 + 25.0, 0, 255
    ).astype(np.uint8)

    rng = np.random.default_rng(99)
    noise = rng.normal(0.0, 5.0, dark.shape).astype(np.float32)
    dark = np.clip(dark.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return dark, gt_mask


def generate_tc04_evidence(
    output_dir: Path,
    tc04_video: Path | None = None,
) -> dict:
    """
    TC-04: Đánh giá khung hình thiếu sáng / ngược sáng khi Tắt vs Bật CLAHE (LAB kênh L),
    so sánh cả độ tương phản kênh L lẫn chất lượng mặt nạ tách người.
    """
    gt_mask: np.ndarray | None = None
    if tc04_video is not None:
        if not tc04_video.exists():
            raise FileNotFoundError(f"Không tìm thấy nguồn TC-04: {tc04_video}")
        if tc04_video.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
            img = cv2.imread(str(tc04_video), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"Không đọc được ảnh TC-04: {tc04_video}")
            dark_frame = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
        else:
            frames = _read_frames_no_loop(tc04_video, max_frames=20, size=(640, 480))
            dark_frame = frames[len(frames) // 2]
    else:
        dark_frame, gt_mask = _make_lowlight_backlit_sample()

    clahe_frame = apply_clahe_lab(dark_frame, clip_limit=2.0, tile_grid_size=(8, 8))

    l_off = cv2.cvtColor(dark_frame, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    l_on = cv2.cvtColor(clahe_frame, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)

    seg = MaskSegmenter(infer_width=320)
    try:
        _, mask_off, _ = seg.segment(dark_frame, roi="person", method="mediapipe", refine=True, source_id="ev_tc04_off")
        _, mask_on, _ = seg.segment(clahe_frame, roi="person", method="mediapipe", refine=True, source_id="ev_tc04_on")
    finally:
        seg.close()

    # Đo độ tương phản cục bộ ngay trên vùng chủ thể tối (tránh bị ảnh hưởng bởi cửa sổ ngược sáng)
    if gt_mask is not None:
        dark_roi = gt_mask >= 128
    else:
        dark_roi = l_off <= float(np.percentile(l_off, 75))

    metrics: dict = {
        "l_mean_off": float(l_off.mean()),
        "l_std_off": float(l_off.std()),
        "l_mean_on": float(l_on.mean()),
        "l_std_on": float(l_on.std()),
        "subject_l_std_off": float(l_off[dark_roi].std()),
        "subject_l_std_on": float(l_on[dark_roi].std()),
        "fg_ratio_off": float((mask_off >= 0.5).mean()),
        "fg_ratio_on": float((mask_on >= 0.5).mean()),
    }

    mask_off_suffix = f" (FG={metrics['fg_ratio_off'] * 100:.1f}%)"
    mask_on_suffix = f" (FG={metrics['fg_ratio_on'] * 100:.1f}%)"
    if gt_mask is not None:
        iou_off = compute_iou(mask_off, gt_mask)
        iou_on = compute_iou(mask_on, gt_mask)
        metrics["iou_off"] = iou_off
        metrics["iou_on"] = iou_on
        mask_off_suffix = f" (IoU={iou_off:.3f})"
        mask_on_suffix = f" (IoU={iou_on:.3f})"

    grid = _compose_2x2(
        [
            (dark_frame, f"1. Thieu sang - CLAHE: Tat (L={metrics['l_mean_off']:.1f}, FG_std={metrics['subject_l_std_off']:.1f})"),
            (mask_to_bgr(mask_off), f"2. Mat na - CLAHE: Tat{mask_off_suffix}"),
            (clahe_frame, f"3. Sau CLAHE LAB (L={metrics['l_mean_on']:.1f}, FG_std={metrics['subject_l_std_on']:.1f})"),
            (mask_to_bgr(mask_on), f"4. Mat na - CLAHE: Bat{mask_on_suffix}"),
        ]
    )

    out_path = output_dir / "tc04_lowlight_clahe.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    metrics["path"] = str(out_path)
    return metrics


def generate_all_evidence(
    output_dir: str | Path = DEFAULT_EVIDENCE_DIR,
    tc01_video: Path | None = None,
    gt_dir: Path | None = None,
    tc02_video: Path | None = None,
    tc03_video: Path | None = None,
    tc04_video: Path | None = None,
    sticker_path: Path | None = None,
    ema_alpha: float = 0.6,
) -> dict:
    """Chạy trọn bộ tạo ảnh minh chứng TC-01..TC-04 và xuất bảng tóm tắt Markdown."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Tự sinh video mẫu nếu người dùng chưa truyền video quay thật.
    # Lưu ý: KHÔNG bao giờ ghi đè thư mục gt_dir do người dùng truyền tường minh (--gt-dir).
    caller_supplied_gt = gt_dir is not None
    if tc01_video is None:
        tc01_video = DEFAULT_VIDEO_PATH
        gt_dir = gt_dir if caller_supplied_gt else DEFAULT_GT_DIR
        if not tc01_video.exists() or (not caller_supplied_gt and not any(gt_dir.glob("*.png"))):
            create_sample_video(
                video_path=tc01_video,
                gt_dir=None if caller_supplied_gt else gt_dir,
                num_frames=50,
            )
    elif not tc01_video.exists():
        raise FileNotFoundError(f"Không tìm thấy video TC-01: {tc01_video}")

    if tc02_video is None:
        tc02_video = DEFAULT_TC02_VIDEO_PATH
        if not tc02_video.exists():
            create_stationary_tc02_video(video_path=tc02_video, num_frames=50)
    elif not tc02_video.exists():
        raise FileNotFoundError(f"Không tìm thấy video TC-02: {tc02_video}")

    tc01 = generate_tc01_evidence(out_dir, tc01_video, gt_dir=gt_dir)
    tc02 = generate_tc02_evidence(out_dir, tc02_video, ema_alpha=ema_alpha)
    tc03 = generate_tc03_evidence(out_dir, tc03_video=tc03_video, sticker_path=sticker_path)
    tc04 = generate_tc04_evidence(out_dir, tc04_video=tc04_video)

    if tc03.get("status") == "no_face_detected":
        tc03_file_cell = "*(không xuất ảnh)*"
        tc03_desc = (
            f"Không phát hiện được khuôn mặt trong `{tc03.get('source', '')}` "
            f"(đã quét {tc03.get('inspected_frames', 0)} khung đầu)"
        )
    else:
        tc03_file_cell = "`tc03_sticker_tracking.png`"
        missing = tc03.get("missing_poses") or []
        if missing:
            tc03_desc = (
                f"Nhãn dán `{tc03['sticker']}` (quét {tc03.get('inspected_frames', 0)} khung đầu; "
                f"thiếu tư thế: {', '.join(missing)})"
            )
        else:
            tc03_desc = (
                f"Nhãn dán `{tc03['sticker']}` bám đủ 4 tư thế "
                f"(thẳng / nghiêng trái / nghiêng phải / phóng to; quét {tc03.get('inspected_frames', 0)} khung)"
            )

    summary_lines = [
        "# Ảnh minh chứng thực nghiệm (TC-01 .. TC-04)",
        "",
        "| Kịch bản | Tệp ảnh đầu ra | Tóm tắt định lượng |",
        "| --- | --- | --- |",
        f"| **TC-01** | `tc01_classical_vs_mediapipe.png` | "
        + (
            f"Cổ điển IoU=`{tc01['iou_classical']:.4f}` vs MediaPipe IoU=`{tc01['iou_mediapipe']:.4f}` (frame #{tc01['frame_index']})"
            if "iou_mediapipe" in tc01
            else f"Đối chứng trực quan trên frame #{tc01['frame_index']}"
        )
        + " |",
        f"| **TC-02** | `tc02_raw_vs_refined.png` | "
        f"MediaPipe — chuỗi đứng yên ($\\alpha={tc02['ema_alpha']:.2f}$): $\\Delta M_t$ giảm từ `{tc02['delta_off']:.5f}` xuống `{tc02['delta_on']:.5f}` (**-{tc02['reduction_pct']:.1f}%**) |",
        f"| **TC-03** | {tc03_file_cell} | {tc03_desc} |",
        f"| **TC-04** | `tc04_lowlight_clahe.png` | "
        f"Độ sáng trung bình kênh L: `{tc04['l_mean_off']:.1f}` → `{tc04['l_mean_on']:.1f}`; "
        f"tương phản vùng tối (`FG_std`): `{tc04['subject_l_std_off']:.1f}` → `{tc04['subject_l_std_on']:.1f}`"
        + (
            f"; IoU tách người: `{tc04['iou_off']:.3f}` → `{tc04['iou_on']:.3f}`"
            if "iou_on" in tc04
            else f"; Tỷ lệ foreground: `{tc04['fg_ratio_off'] * 100:.1f}%` → `{tc04['fg_ratio_on'] * 100:.1f}%`"
        )
        + " |",
        "",
        "> **Chạy lại trên video người thật của nhóm:**",
        "> ```bash",
        "> python generate_evidence.py --video real.mp4 --gt-dir real_gt/ --tc02-video stay.mp4 --tc03-video tilt.mp4 --tc04-video lowlight.mp4",
        "> ```",
    ]
    summary_path = out_dir / "evidence_summary.md"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("Đã hoàn tất tạo minh chứng đối chứng 2×2 (TC-01..TC-04):")
    for key, res in (("TC-01", tc01), ("TC-02", tc02), ("TC-03", tc03), ("TC-04", tc04)):
        print(f"  - {key}: {res.get('path') or res.get('status')}")
    print(f"  - Summary: {summary_path}")

    return {"tc01": tc01, "tc02": tc02, "tc03": tc03, "tc04": tc04, "summary": str(summary_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tạo bộ ảnh minh chứng đối chứng 2x2 cho TC-01..TC-04 (outputs/evidence/)."
    )
    parser.add_argument("--video", type=str, default=None, help="Video cho TC-01 (mặc định dùng video mẫu).")
    parser.add_argument("--gt-dir", type=str, default=None, help="Thư mục mặt nạ chuẩn Ground Truth (.png) cho TC-01.")
    parser.add_argument("--tc02-video", type=str, default=None, help="Clip chủ thể ĐỨNG YÊN cho TC-02.")
    parser.add_argument("--tc03-video", type=str, default=None, help="Video xoay/nghiêng đầu cho TC-03.")
    parser.add_argument("--tc04-video", type=str, default=None, help="Video hoặc ảnh thiếu sáng/ngược sáng cho TC-04.")
    parser.add_argument("--sticker", type=str, default=None, help="Đường dẫn nhãn dán PNG cho TC-03 (mặc định: assets/glasses.png).")
    parser.add_argument("--ema-alpha", type=float, default=0.6, help="Hệ số EMA α cho TC-02 (mặc định: 0.6).")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_EVIDENCE_DIR), help="Thư mục lưu ảnh minh chứng.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    generate_all_evidence(
        output_dir=Path(args.output_dir),
        tc01_video=Path(args.video) if args.video else None,
        gt_dir=Path(args.gt_dir) if args.gt_dir else None,
        tc02_video=Path(args.tc02_video) if args.tc02_video else None,
        tc03_video=Path(args.tc03_video) if args.tc03_video else None,
        tc04_video=Path(args.tc04_video) if args.tc04_video else None,
        sticker_path=Path(args.sticker) if args.sticker else None,
        ema_alpha=float(np.clip(args.ema_alpha, 0.05, 1.0)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
