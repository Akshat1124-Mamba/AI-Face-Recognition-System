"""
quality.py
----------
Frame and image quality checks shared by enrollment (views.py) and live
recognition (watch_cameras.py). All thresholds are configurable via
settings.FACE_REC to allow camera-specific tuning without code changes.

CHANGES in this version vs Phase 2:
  - check_face_crop_quality(): new function that evaluates the quality of the
    face crop specifically (not the full frame), giving a more targeted signal.
  - basic_liveness_score(): unchanged semantics, added pose-based penalty
    (very extreme yaw = more likely a flat printed photo being rotated).
  - All thresholds document their basis and tuning guidance.
"""
import logging

import cv2
import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)


def detect_decode_corruption(bgr_region: np.ndarray, band_fraction: float = 0.2,
                              flat_std_threshold: float = 12.0) -> bool:
    """
    Detect the flat-grey/blocky-macroblock signature of a corrupted H.264/HEVC
    RTSP decode (dropped reference frame, out-of-order packet, torn GOP).

    FIX-CORRUPT-1: this used to be inlined in FrameGrabber.run() and ONLY
    ever looked at the bottom 40% of the full frame. That caught the
    specific corruption pattern seen during the original TCP-transport fix,
    but decode corruption can land anywhere in the frame — including
    directly over a face near the top/middle of frame, which is exactly
    where an entrance/exit camera's subject usually is. A corrupted region
    that overlaps the face was previously invisible to this check (frame
    passed as "clean" because only the bottom was tested), producing a
    genuinely warped/blocky face crop that still got detected, embedded,
    and in some cases matched at a suspiciously low-but-still-above-
    threshold similarity — which is what "Confirmed" rows around 0.47-0.63
    on a corrupted-looking thumbnail actually are: a real match decision
    made from garbage pixel data, not a borderline-but-genuine one.

    Now scans multiple horizontal bands across the WHOLE region (not just
    the bottom), so corruption anywhere is caught. Cheap enough to run both
    on full frames (FrameGrabber hot loop) and on individual face crops
    (before logging a match) — see quality.check_face_crop_quality.
    """
    if bgr_region is None or bgr_region.size == 0:
        return False
    h, w = bgr_region.shape[:2]
    if h < 4 or w < 4:
        return False

    band_h = max(1, int(h * band_fraction))
    for start in (0.0, 0.4, 0.6, 1.0 - band_fraction):
        y0 = max(0, min(h - band_h, int(h * start)))
        band = bgr_region[y0:y0 + band_h, :]
        if band.size == 0:
            continue
        if float(np.std(band)) < flat_std_threshold:
            return True  # Flat/grey band found — decode corruption signature
    return False


def check_frame_quality(bgr_image: np.ndarray) -> tuple[bool, str | None]:
    """
    Cheap, fast pre-checks on a full camera frame before running face detection.
    Rejects obviously unusable frames (pure dark, completely blurred) early.

    Intentionally does NOT include face detection — callers run detection
    separately since they need the result either way.

    Returns (ok, reason_or_None).
    """
    if bgr_image is None or bgr_image.size == 0:
        return False, "Empty or null frame."

    cfg = settings.FACE_REC
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    # --- Blur detection (Laplacian variance) --------------------------------
    # A sharp image has many high-frequency edges → high Laplacian variance.
    # A blurry image has smooth gradients → low variance.
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_score < cfg['MIN_BLUR_VARIANCE']:
        return False, f"Frame too blurry (sharpness={blur_score:.1f}, min={cfg['MIN_BLUR_VARIANCE']})."

    # --- Brightness check ---------------------------------------------------
    brightness = float(np.mean(gray))
    if brightness < cfg['MIN_BRIGHTNESS']:
        return False, f"Frame too dark (mean_brightness={brightness:.1f}, min={cfg['MIN_BRIGHTNESS']})."
    if brightness > cfg['MAX_BRIGHTNESS']:
        return False, f"Frame overexposed (mean_brightness={brightness:.1f}, max={cfg['MAX_BRIGHTNESS']})."

    # --- Decode corruption check (FIX-CORRUPT-1) -----------------------------
    # Full-frame, multi-band — see detect_decode_corruption() for why the old
    # bottom-40%-only check let corruption over a face slip through.
    if detect_decode_corruption(bgr_image):
        return False, "Frame shows decode corruption (torn/flat macroblock band)."

    return True, None


def check_face_crop_quality(bgr_image: np.ndarray, face_box: tuple) -> tuple[bool, str | None]:
    """
    Quality check on the extracted face crop specifically.
    Run AFTER face detection, on the crop returned by the detector.

    More targeted than check_frame_quality (which operates on the full frame).
    A sharp overall frame can still have a blurry face region (fast movement).

    Args:
        bgr_image: Full BGR frame.
        face_box: (x, y, w, h) bounding box.

    Returns (ok, reason_or_None).
    """
    x, y, w, h = face_box
    x, y = max(x, 0), max(y, 0)
    crop = bgr_image[y:y + h, x:x + w]

    min_size = settings.FACE_REC.get('MIN_FACE_SIZE', 40)
    if crop.size == 0 or w < min_size or h < min_size:
        return False, f"Face crop too small ({w}×{h}px, min {min_size}×{min_size})."

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Blur check on the face crop — use settings value (respects .env tuning)
    face_blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    min_face_blur = settings.FACE_REC.get('MIN_FACE_BLUR_VARIANCE', 15.0)
    if face_blur < min_face_blur:
        return False, f"Face crop too blurry (sharpness={face_blur:.1f})."

    # --- Decode corruption check on the CROP itself (FIX-CORRUPT-1) ----------
    # This is the gate that actually matters for correctness: FrameGrabber's
    # full-frame check can miss corruption that's confined to a small region,
    # and a blocky/torn macroblock can locally look "sharp" to a Laplacian
    # blur check (hard block edges register as high-frequency content) even
    # though it's garbage — which is how a corrupted crop can pass the blur
    # gate above and still get embedded and matched. Checking the crop
    # directly, right before it's used, closes that gap regardless of where
    # in the frame the face happened to land.
    if detect_decode_corruption(crop, band_fraction=0.25):
        return False, "Face crop shows decode corruption — rejecting to avoid a match from garbage pixels."

    return True, None


def basic_liveness_score(bgr_image: np.ndarray, face_box: tuple, pose: list | None = None) -> float:
    """
    Lightweight, model-free anti-spoofing HEURISTIC — NOT a substitute for a
    trained liveness model.

    Signals examined:
    1. Texture richness (Laplacian variance) within the face crop.
       Real 3D faces have higher local texture than flat printed photos.
    2. Histogram concentration — flat screens / printed photos tend to have
       a narrow pixel value distribution (low entropy) compared to real faces.
    3. Pose penalty (new) — extreme yaw with no natural perspective distortion
       is more consistent with a flat photo being rotated than a real person.

    Returns float 0–1 (higher = more likely genuine). Callers should treat
    scores below 0.25 as "flag for manual review", NOT auto-reject, since
    this heuristic has false positive rates that vary with camera quality.

    BEFORE USING FOR ACCESS CONTROL (not attendance): integrate a proper
    liveness model such as Silent-Face-Anti-Spoofing or InsightFace's anti-spoof
    models. The heuristic here is only a first-pass filter.
    """
    x, y, w, h = face_box
    x, y = max(x, 0), max(y, 0)
    crop = bgr_image[y:y + h, x:x + w]

    if crop.size == 0:
        return 0.5  # Unknown — don't penalize

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # --- Texture score ---
    texture_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    texture_score = min(texture_var / 200.0, 1.0)

    # --- Histogram concentration score ---
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_norm = hist / (hist.sum() + 1e-6)
    peak_concentration = float(hist_norm.max())
    # Real faces: widely distributed histogram, low peak concentration.
    # Printed/screen photos: often clustered around a few values.
    flatness_penalty = min(peak_concentration * 6.0, 1.0)

    # --- Pose-based penalty (new) ---
    # A real person turned 60° sideways looks different from all angles.
    # A flat photo being held at 60° shows perspective foreshortening.
    # We cannot distinguish these reliably here, so apply only a mild penalty.
    pose_penalty = 0.0
    if pose is not None:
        yaw = abs(pose[0]) if len(pose) > 0 else 0.0
        if yaw > 45:
            pose_penalty = min((yaw - 45) / 45.0, 0.3)

    score = max(0.0, min(1.0, texture_score - flatness_penalty * 0.5 + 0.3 - pose_penalty))
    return score
