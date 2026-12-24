"""
Gói lõi xử lý ảnh số (4 module) cho đồ án cuối kỳ môn Xử lý ảnh số:
- capture.py:      Module 1 - Thu nhận video/webcam & tiền xử lý (mirror, resize, CLAHE)
- segmentation.py: Module 2 - Tách vùng ROI (MediaPipe / Cổ điển) & tinh chỉnh mặt nạ
- effects.py:      Module 3 - Hiệu ứng theo vùng ROI & dán nhãn Affine 2D
- compositor.py:   Module 4 - Trộn ảnh Alpha Blending, khung đối chứng 2x2, FPS & lưu ảnh
"""

from .capture import RESOLUTIONS, VideoSource, apply_clahe_lab, preprocess_frame
from .compositor import (
    FPSCounter,
    blend_with_mask,
    build_comparison_grid,
    decontaminate_foreground,
    mask_to_bgr,
    save_snapshot,
)
from .effects import (
    EFFECTS_BY_ROI,
    EFFECT_LABELS,
    STICKER_PRESETS,
    apply_effect,
    apply_face_sticker,
    effect_bg_blur,
    effect_bg_cartoon,
    effect_bg_replace,
    effect_face_blur,
    effect_face_mosaic,
    effect_face_smooth,
    effect_person_clahe,
    effect_person_glow,
    effect_person_gray,
    effect_person_sketch,
    get_sticker_preset,
)
from .segmentation import (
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

__all__ = [
    "RESOLUTIONS",
    "VideoSource",
    "apply_clahe_lab",
    "preprocess_frame",
    "METHODS",
    "MP_MODELS",
    "ROIS",
    "MaskSegmenter",
    "OneEuroFilter",
    "detect_skin_mask",
    "hysteresis_threshold_mask",
    "refine_morphology",
    "rescue_connected_objects",
    "feather_mask",
    "guided_filter_mask",
    "smooth_mask_ema",
    "EFFECTS_BY_ROI",
    "EFFECT_LABELS",
    "STICKER_PRESETS",
    "get_sticker_preset",
    "apply_effect",
    "apply_face_sticker",
    "effect_face_blur",
    "effect_face_mosaic",
    "effect_face_smooth",
    "effect_person_gray",
    "effect_person_clahe",
    "effect_person_sketch",
    "effect_person_glow",
    "effect_bg_blur",
    "effect_bg_replace",
    "effect_bg_cartoon",
    "blend_with_mask",
    "decontaminate_foreground",
    "mask_to_bgr",
    "build_comparison_grid",
    "FPSCounter",
    "save_snapshot",
]
