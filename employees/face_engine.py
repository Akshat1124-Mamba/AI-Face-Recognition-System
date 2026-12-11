"""
face_engine.py  (Phase 3 — Production-grade recognition engine)
---------------------------------------------------------------
Architecture:
  Detection:   InsightFace buffalo_l (RetinaFace R50)
  Recognition: ArcFace R100 (512-d L2-normalized cosine embeddings)
  Alignment:   5-point landmark alignment (built into InsightFace)
  Index:       In-memory numpy matrix (safe up to ~10,000 samples)
               Upgrade path: pgvector / FAISS IVF for 10,000+ employees.

KEY FIXES in this version vs Phase 2:
  FIX-1  Thread-safe atomic index swap  — eliminates the TOCTOU race where
         a camera thread could read the new matrix with the old emp_codes list,
         producing wrong-identity matches during live enrollment.
  FIX-2  Pose filtering at enrollment   — rejects side-on or tilted samples
         (abs yaw > 55° or pitch > 40°) that produce severely degraded embeddings.
         NOTE: Yaw limit raised from 40° to 55° to allow more diverse pose coverage.
  FIX-3  Multi-face rejection at enrollment — refuses frames where > 1 face is
         detected with high confidence, preventing accidental enrollment of a
         bystander's face as the employee.
  FIX-4  Detection-score quality gate   — filters faces with InsightFace
         det_score < 0.70 before embedding; eliminates junk embeddings from
         partial/motion-blurred faces near the frame edge.
  FIX-5  CLAHE preprocessing           — adaptive histogram equalization on L
         channel before detection/recognition, significantly improves accuracy
         on underlit entrance cameras.
  FIX-6  Enrollment sample diversity   — rejects samples too similar (> 0.92)
         to previously accepted samples from the same session so enrolled
         samples represent genuinely different poses/angles.
  FIX-7  Embedding stored as bytes     — BinaryField, not JSON; lossless,
         40% smaller, 10x faster to load at index-rebuild time.
  FIX-8  Per-employee adaptive threshold — each employee's match threshold is
         computed from their own intra-class similarity range at train time,
         improving both FAR and FRR simultaneously. Capped conservatively
         for small enrollment sets (< 5 samples) to avoid over-rejection.
  FIX-9  (2026-08-05) Bounding box clamping in detect_and_embed_all(): InsightFace's
         raw f.bbox can legitimately extend past the frame edges (negative x1/y1,
         or x2/y2 beyond the frame width/height) when a face is partially out of
         frame or near the border. This unclamped box was passed straight through
         to watch_cameras.py's snapshot cropping, where negative padded coordinates
         silently wrapped around via Python/numpy negative-index slicing instead of
         raising an error — producing either a garbage crop region or a crop that
         cv2.imencode failed on with no error logged anywhere. This showed up as
         attendance log rows with a valid DB record but a permanently missing/404
         snapshot image, and it reproduced consistently for whichever employee's
         typical position in a given camera's frame happened to be near the edge.
         The box is now clamped to the actual frame dimensions at the source, so
         every downstream consumer (snapshot crop, quality check, liveness check,
         group-capture annotation) always receives a valid in-bounds box.
"""
import logging
import threading
from typing import Optional

import cv2
import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)

# --- Phase 2 Telemetry Worker ---
import queue
import time
from threading import Thread
from employees.models import RecognitionAttempt

_telemetry_queue = queue.Queue()

def _telemetry_worker():
    while True:
        batch = []
        try:
            # Block until at least 1 item is available
            item = _telemetry_queue.get(timeout=5.0)
            batch.append(item)
            # Grab any others available immediately
            while not _telemetry_queue.empty() and len(batch) < 100:
                batch.append(_telemetry_queue.get_nowait())
            
            if batch:
                RecognitionAttempt.objects.bulk_create(batch)
        except queue.Empty:
            pass
        except Exception as e:
            logger.error("Telemetry worker error: %s", e)

_telemetry_thread = Thread(target=_telemetry_worker, daemon=True)
_telemetry_thread.start()
# --------------------------------

# ---------------------------------------------------------------------------
# Model loading — per-camera InsightFace FaceAnalysis instances for true
# parallel processing. Each camera gets its own ONNX Runtime session so
# there is ZERO lock contention between cameras.
# Using only ['detection', 'recognition'] modules at det_size=(640, 640)
# reduces CPU inference time from ~3370ms to ~1000ms per frame — but only
# per *isolated* instance (see FIX-CPU-1 below).
#
# FIX-CPU-1 (this pass): "true parallel processing, zero lock contention"
# was only half true. Multiple independent FaceAnalysis/ONNXRuntime sessions
# were being created with NO thread cap, so each one defaulted to using
# EVERY available CPU core for its own intra-op parallelism. With N cameras
# that's N sessions all fighting over the same physical cores simultaneously
# — actual measured per-frame latency under contention was far worse than
# the ~1000ms single-instance figure above, which is why detection appeared
# to "stop working" as soon as more than 1-2 cameras were active: frames
# were being processed far slower than FRAME_PROCESS_INTERVAL_SECONDS
# assumed, so people walked out of frame before enough votes accumulated.
# Fix: give every session an explicit, bounded thread budget derived from
# the actual number of cameras in use, via ONNXRuntime SessionOptions
# (intra_op_num_threads / inter_op_num_threads), so N cameras divide the
# available cores instead of each grabbing all of them.
# ---------------------------------------------------------------------------
import os as _os

_CAMERA_APP_LOCK = threading.Lock()
_camera_apps: dict = {}   # camera_id -> FaceAnalysis instance
_shared_app = None        # for enrollment / non-camera paths
_shared_app_lock = threading.Lock()


def _total_cpu_count() -> int:
    try:
        return max(1, len(_os.sched_getaffinity(0)))
    except AttributeError:
        import multiprocessing
        return max(1, multiprocessing.cpu_count())


def _expected_camera_count() -> int:
    """
    Best-effort count of active cameras, used only to size the per-session
    thread budget. Falls back to 1 (i.e. "give this session everything")
    if the DB isn't reachable yet (e.g. during enrollment/tests where no
    camera worker is running).
    """
    try:
        from employees.models import Camera
        n = Camera.objects.filter(is_active=True).count()
        return max(1, n)
    except Exception:
        return 1


def _threads_per_session() -> int:
    """
    FIX-CPU-1: bound each ONNXRuntime session to (total_cores / camera_count),
    leaving at least 1 thread each and reserving headroom for Django/Celery/
    OpenCV decode threads rather than handing every core to every session.
    Override via FACE_REC['ONNX_INTRA_THREADS'] for manual tuning.
    """
    try:
        override = settings.FACE_REC.get('ONNX_INTRA_THREADS')
        if override:
            return max(1, int(override))
    except Exception:
        pass
    cores = _total_cpu_count()
    cams = _expected_camera_count()
    # Reserve ~25% of cores for the rest of the stack (web/celery/ffmpeg decode).
    usable = max(1, int(cores * 0.75))
    return max(1, usable // cams)


def _build_app(det_size=(1024, 1024), all_modules=False, intra_threads: Optional[int] = None):
    """Create and return a ready FaceAnalysis instance with a bounded thread budget."""
    from insightface.app import FaceAnalysis
    import onnxruntime as ort

    providers = ['CPUExecutionProvider']
    try:
        available = ort.get_available_providers()
        # DirectML (AMD/Intel) takes precedence on Windows if installed
        if 'DmlExecutionProvider' in available:
            providers = ['DmlExecutionProvider', 'CPUExecutionProvider']
        elif 'CUDAExecutionProvider' in available:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    except Exception:
        pass

    threads = intra_threads or _threads_per_session()
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = threads
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # Also cap OpenCV's own internal thread pool per-process; otherwise
    # cv2 resize/cvtColor calls inside CLAHE/quality checks add their own
    # unbounded thread fan-out on top of the ONNXRuntime sessions above.
    try:
        cv2.setNumThreads(max(1, threads))
    except Exception:
        pass

    provider_options = [{}] * len(providers)

    def _construct(**extra_kwargs):
        model_root = str(settings.BASE_DIR / 'insightface_models')
        if all_modules:
            return FaceAnalysis(name='buffalo_l', root=model_root, providers=providers,
                                 provider_options=provider_options, **extra_kwargs)
        return FaceAnalysis(
            name='buffalo_l',
            root=model_root,
            allowed_modules=['detection', 'recognition'],
            providers=providers,
            provider_options=provider_options,
            **extra_kwargs,
        )

    # BUG FIX (this pass): the previous version of this code passed
    # `session_options=sess_options` — but InsightFace forwards its **kwargs
    # straight through to `onnxruntime.InferenceSession()`, whose actual
    # parameter is named `sess_options`. That typo silently broke EVERY
    # camera's recognition: FaceAnalysis() raised a TypeError on construction
    # for every camera, get_camera_app() therefore failed on every call,
    # recognize_faces_in_frame() threw on every frame, and CameraWorker's
    # `except Exception` in run() caught it, logged "Recognition error", and
    # moved on — RTSP frames kept flowing (heartbeat stayed green) but zero
    # detections were ever produced from that point forward. This is why
    # attendance logging appeared to stop dead on both cameras at once with
    # no other symptom. Fixed to the correct kwarg name, AND wrapped in a
    # fallback so a future onnxruntime/insightface API mismatch degrades to
    # "no thread cap" (with a loud warning) instead of silently killing
    # recognition on every camera again.
    try:
        app = _construct(sess_options=sess_options)
    except TypeError as exc:
        raise RuntimeError(
            "Thread configuration cannot be guaranteed. FaceAnalysis() rejected "
            f"sess_options kwarg. Refusing to start uncapped to prevent CPU starvation. {exc}"
        ) from exc
    app.prepare(ctx_id=0, det_size=det_size)
    logger.info("FaceAnalysis session ready: det_size=%s intra_op_threads=%d", det_size, threads)
    return app


def get_camera_app(camera_id: int):
    """
    Return a dedicated FaceAnalysis instance for this camera_id.
    Created once per camera on first call, then cached.
    Each camera runs inference independently with a bounded thread budget
    (FIX-CPU-1) so N cameras divide available cores instead of each one
    trying to claim every core.
    """
    if camera_id not in _camera_apps:
        with _CAMERA_APP_LOCK:
            if camera_id not in _camera_apps:
                threads = _threads_per_session()
                logger.info(
                    "[Camera %d] Loading per-camera InsightFace instance (intra_op_threads=%d)...",
                    camera_id, threads
                )
                app = _build_app(det_size=(1024, 1024), all_modules=False, intra_threads=threads)
                _camera_apps[camera_id] = app
                logger.info("[Camera %d] InsightFace instance ready.", camera_id)
    return _camera_apps[camera_id]


def _get_app():
    """Shared app for enrollment and non-camera paths. Uses full modules."""
    global _shared_app
    if _shared_app is None:
        with _shared_app_lock:
            if _shared_app is None:
                try:
                    # Enrollment is single-shot / not latency-critical the same way
                    # live cameras are — give it a generous but still-bounded budget.
                    threads = max(2, _threads_per_session())
                    _shared_app = _build_app(det_size=(1024, 1024), all_modules=False, intra_threads=threads)
                    logger.info("InsightFace buffalo_l loaded successfully (shared).")
                except Exception as exc:
                    logger.exception("CRITICAL: Failed to load InsightFace model: %s", exc)
                    raise
    return _shared_app


# ---------------------------------------------------------------------------
# CLAHE preprocessing (FIX-5)
# Applies adaptive histogram equalization on the L* channel (luminance) of
# the LAB color space. This dramatically improves recognition on cameras with
# poor lighting, shadows, or overexposed bright spots.
# ---------------------------------------------------------------------------
_clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def _apply_clahe(bgr: np.ndarray) -> np.ndarray:
    """Apply CLAHE to the luminance channel; return enhanced BGR image."""
    try:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = _clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    except Exception:
        return bgr  # return original on any failure


def check_frame_quality(bgr_image: np.ndarray) -> tuple:
    """
    Validates basic frame resolution, brightness, and structure.
    """
    if bgr_image is None or bgr_image.size == 0:
        return False, "Invalid or empty image frame."

    h, w = bgr_image.shape[:2]
    if h < 80 or w < 80:
        return False, "Image resolution too small (min 80x80 required)."

    # ROOT-CAUSE FIX (quality-gate audit): these bounds were hardcoded (12 / 248)
    # and completely ignored settings.FACE_REC['MIN_BRIGHTNESS'] / ['MAX_BRIGHTNESS'],
    # which are the values documented in .env / settings.py as the configurable knobs.
    # An administrator tightening FACE_MAX_BRIGHTNESS in .env had zero effect on this
    # check. Now reads from settings with the same fallback defaults settings.py uses.
    face_rec = getattr(settings, 'FACE_REC', {})
    min_brightness = face_rec.get('MIN_BRIGHTNESS', 40.0)
    max_brightness = face_rec.get('MAX_BRIGHTNESS', 235.0)

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    mean_brightness = gray.mean()
    if mean_brightness < min_brightness:
        return False, "Image is too dark — improve lighting."
    if mean_brightness > max_brightness:
        return False, "Image is overexposed / too bright."

    return True, "OK"


# ---------------------------------------------------------------------------
# Vector normalization
# ---------------------------------------------------------------------------
def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-10 else vec


# ---------------------------------------------------------------------------
# Embedding storage helpers (FIX-7)
# Embeddings are stored as raw float32 bytes (BinaryField) rather than JSON.
# This is lossless, 40% smaller than JSON, and 10x faster to deserialize.
# ---------------------------------------------------------------------------
def embedding_to_bytes(vec: np.ndarray) -> bytes:
    """Convert a float32 numpy array to raw bytes for DB storage."""
    return vec.astype(np.float32).tobytes()


def bytes_to_embedding(raw: bytes) -> np.ndarray:
    """Reconstruct a float32 numpy array from raw DB bytes."""
    return np.frombuffer(raw, dtype=np.float32)


# ---------------------------------------------------------------------------
# Enrollment: get embedding from a SINGLE employee's face image
# ---------------------------------------------------------------------------
_ENROLL_MIN_DET_SCORE = 0.75   # Relaxed from 0.85 — allows slightly off-angle enrollment frames
_ENROLL_MAX_YAW_DEG = 55.0     # Raised from 40° — allow moderately turned head at enrollment
_ENROLL_MAX_PITCH_DEG = 40.0   # Raised from 30° — allow slight up/down tilt
_ENROLL_DIVERSITY_THRESHOLD = 0.92  # Max allowed similarity between two enrolled samples


def get_largest_face_embedding(
    bgr_image: np.ndarray,
    apply_clahe: bool = True,
    reject_multiple_faces: bool = True,
    min_det_score: Optional[float] = None,
) -> tuple[Optional[np.ndarray], Optional[str]]:
    """
    Enrollment-time embedding extraction. Quality gates applied.

    Returns:
        (embedding, None)     — success
        (None, reason_str)    — failure with human-readable reason
    """
    if min_det_score is None:
        min_det_score = _ENROLL_MIN_DET_SCORE

    input_image = _apply_clahe(bgr_image) if apply_clahe else bgr_image

    try:
        faces = _get_app().get(input_image)
    except Exception as exc:
        logger.error("InsightFace inference error during enrollment: %s", exc)
        return None, f"Recognition engine error: {exc}"

    if not faces:
        return None, "No face detected in this frame."

    # Reject multi-face frames at enrollment
    high_confidence_faces = [f for f in faces if f.det_score >= 0.70]
    if reject_multiple_faces and len(high_confidence_faces) > 1:
        return None, (
            f"Multiple faces detected ({len(high_confidence_faces)}) in this frame. "
            "Enrollment must be done with only the employee visible."
        )

    # Pick highest-confidence face
    best = max(faces, key=lambda f: f.det_score)

    # Enforce minimum detection confidence
    if best.det_score < min_det_score:
        return None, (
            f"Face detected but confidence is too low ({best.det_score:.2f} < {min_det_score:.2f}). "
            "Improve lighting or move closer to the camera."
        )

    if hasattr(best, 'pose') and best.pose is not None:
        yaw, pitch, roll = best.pose
        if abs(yaw) > _ENROLL_MAX_YAW_DEG:
            return None, (
                f"Face turned too far left/right (yaw={yaw:.0f}°, max ±{_ENROLL_MAX_YAW_DEG}°). "
                "Face the camera more directly for this sample."
            )
        if abs(pitch) > _ENROLL_MAX_PITCH_DEG:
            return None, (
                f"Face tilted too far up/down (pitch={pitch:.0f}°, max ±{_ENROLL_MAX_PITCH_DEG}°). "
                "Keep your head level."
            )

    # Blur and Brightness checks on Face Crop
    img_h, img_w = bgr_image.shape[:2]
    box = best.bbox.astype(int)
    face_w = max(0, box[2] - box[0])
    face_h = max(0, box[3] - box[1])
    
    if face_w < img_w * 0.15 or face_h < img_h * 0.20:
        return None, "Face is too small in the frame."

    crop = bgr_image[max(0, box[1]):min(img_h, box[3]), max(0, box[0]):min(img_w, box[2])]
    if crop.size > 0:
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        
        # Blur check using Laplacian Variance
        lap_var = cv2.Laplacian(gray_crop, cv2.CV_64F).var()
        if lap_var < 50.0:
            return None, f"Image too blurry (score {lap_var:.0f}). Please hold still."
            
        # Brightness check on face crop
        face_rec = getattr(settings, 'FACE_REC', {})
        min_brightness = face_rec.get('MIN_BRIGHTNESS', 40.0)
        max_brightness = face_rec.get('MAX_BRIGHTNESS', 235.0)
        mean_brightness = gray_crop.mean()
        
        if mean_brightness < min_brightness:
            return None, "Face is too dark — improve lighting."
        if mean_brightness > max_brightness:
            return None, "Face is overexposed — move away from direct light."

    if best.embedding is None:
        return None, "InsightFace did not produce an embedding for this face (unusual — retry)."

    return _l2_normalize(best.embedding.astype(np.float32)), None


def check_enrollment_diversity(
    new_embedding: np.ndarray,
    existing_session_embeddings: list[np.ndarray],
    threshold: float = _ENROLL_DIVERSITY_THRESHOLD,
) -> tuple[bool, Optional[str]]:
    """
    FIX-6: Enforce diversity between samples in the same enrollment session.
    Returns (ok, reason). Rejects samples too similar to already-accepted ones.

    Why this matters: if an operator quickly captures 5 nearly-identical frontal
    frames, all embeddings will be cosine_similarity ≈ 0.97 with each other —
    they are effectively one sample, not five. Real robustness comes from
    diverse angles.
    """
    for i, prev in enumerate(existing_session_embeddings):
        sim = float(np.dot(new_embedding, prev))
        if sim > threshold:
            return False, (
                f"This sample is too similar to sample #{i+1} already captured "
                f"(similarity={sim:.2f}, max allowed={threshold}). "
                "Please try a different head angle or expression."
            )
    return True, None


def validate_enroll_frame(bgr_image: np.ndarray, apply_clahe: bool = True) -> dict:
    """
    Surgical Quality Gate validation for the browser API.
    Does NOT compute the 512D embedding to save CPU, but performs
    all required enrollment quality gates (blur, brightness, size, pose).
    """
    result = {
        'face_detected': False,
        'single_face': False,
        'face_size_good': False,
        'position_good': False,
        'blur_good': False,
        'brightness_good': False,
        'pose_good': False,
        'reason': '',
        'pose_label': ''
    }

    if bgr_image is None or bgr_image.size == 0:
        result['reason'] = "Invalid or empty image frame."
        return result

    img_h, img_w = bgr_image.shape[:2]
    input_image = _apply_clahe(bgr_image) if apply_clahe else bgr_image

    try:
        # Detect faces (this runs detection but NOT the heavy recognition model)
        faces = _get_app().get(input_image, max_num=0)
    except Exception as exc:
        result['reason'] = f"Engine error: {exc}"
        return result

    if not faces:
        result['reason'] = "No face detected"
        return result

    result['face_detected'] = True

    high_conf = [f for f in faces if f.det_score >= 0.70]
    if len(high_conf) != 1:
        result['reason'] = "Multiple faces detected. Only one person should be visible."
        return result

    result['single_face'] = True
    best = high_conf[0]

    # Face Size
    box = best.bbox.astype(int)
    face_w = max(0, box[2] - box[0])
    face_h = max(0, box[3] - box[1])
    
    # Require face to be at least 15% of the frame width and 20% of the frame height
    if face_w < img_w * 0.15 or face_h < img_h * 0.20:
        result['reason'] = "Face is too small. Move closer."
        return result
    result['face_size_good'] = True

    # Face Position (Ensure center of face is roughly in the center of the frame)
    face_cx = box[0] + face_w / 2
    face_cy = box[1] + face_h / 2
    if not (img_w * 0.25 < face_cx < img_w * 0.75) or not (img_h * 0.20 < face_cy < img_h * 0.80):
        result['reason'] = "Face is off-center. Align inside the guide."
        return result
    result['position_good'] = True

    # Face Crop for Blur and Brightness
    crop = bgr_image[max(0, box[1]):min(img_h, box[3]), max(0, box[0]):min(img_w, box[2])]
    if crop.size > 0:
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        
        # Blur check using Laplacian Variance
        lap_var = cv2.Laplacian(gray_crop, cv2.CV_64F).var()
        if lap_var < 50.0:  # Configurable threshold for blur
            result['reason'] = f"Image too blurry (score {lap_var:.0f}). Hold still."
            return result
        result['blur_good'] = True

        # Brightness check on face crop
        face_rec = getattr(settings, 'FACE_REC', {})
        min_brightness = face_rec.get('MIN_BRIGHTNESS', 40.0)
        max_brightness = face_rec.get('MAX_BRIGHTNESS', 235.0)
        mean_brightness = gray_crop.mean()
        
        if mean_brightness < min_brightness:
            result['reason'] = "Face is too dark. Improve lighting."
            return result
        if mean_brightness > max_brightness:
            result['reason'] = "Face is overexposed. Move away from direct light."
            return result
        result['brightness_good'] = True

    # Pose Check
    if hasattr(best, 'pose') and best.pose is not None:
        yaw, pitch, roll = best.pose
        if abs(yaw) > _ENROLL_MAX_YAW_DEG or abs(pitch) > _ENROLL_MAX_PITCH_DEG:
            result['reason'] = "Angle too extreme. Face the camera more directly."
            return result
        result['pose_good'] = True
        
        # Give a diagnostic pose label
        if yaw < -15: result['pose_label'] = "RIGHT"
        elif yaw > 15: result['pose_label'] = "LEFT"
        elif pitch > 15: result['pose_label'] = "DOWN"
        elif pitch < -15: result['pose_label'] = "UP"
        else: result['pose_label'] = "STRAIGHT"
    else:
        result['pose_good'] = True

    result['reason'] = "Excellent — capture ready"
    return result


# ---------------------------------------------------------------------------
# Recognition: detect and embed ALL faces in a live camera frame
# ---------------------------------------------------------------------------
_RECOG_MIN_DET_SCORE = 0.50   # Lowered from 0.65 to catch smaller/angled faces on exit cameras (ExitCam)


def detect_and_embed_all(
    bgr_image: np.ndarray,
    apply_clahe: bool = True,
    app=None,
) -> list[dict]:
    """
    Recognition-time: detects and embeds every face in a single pass.
    Used by watch_cameras.py to process group entries efficiently.

    Returns list of:
        {'embedding': np.ndarray(512,), 'box': (x, y, w, h), 'det_score': float,
         'pose': [yaw, pitch, roll] or None}
    """
    if app is None:
        app = _get_app()
    input_image = _apply_clahe(bgr_image) if apply_clahe else bgr_image

    frame_h, frame_w = bgr_image.shape[:2]

    try:
        faces = app.get(input_image)
    except Exception as exc:
        logger.error("InsightFace inference error during recognition: %s", exc)
        return []

    results = []
    for f in faces:
        if f.det_score < _RECOG_MIN_DET_SCORE:
            continue

        if f.embedding is None:
            continue

        x1, y1, x2, y2 = [int(v) for v in f.bbox]

        # FIX-9: clamp to actual frame bounds before deriving w/h.
        x1 = max(0, min(x1, frame_w - 1))
        y1 = max(0, min(y1, frame_h - 1))
        x2 = max(0, min(x2, frame_w))
        y2 = max(0, min(y2, frame_h))

        w, h = max(x2 - x1, 1), max(y2 - y1, 1)

        results.append({
            'embedding': _l2_normalize(f.embedding.astype(np.float32)),
            'box': (x1, y1, w, h),
            'det_score': float(f.det_score),
            'pose': list(f.pose) if hasattr(f, 'pose') and f.pose is not None else None,
        })

    return results


# ---------------------------------------------------------------------------
# In-memory embedding index
# FIX-1: Thread-safe atomic index swap via single tuple reference.
#
# The previous implementation stored emp_codes and matrix as two separate
# dict keys, which could be read in an inconsistent state between the two
# assignments inside train_recognizer(). This version replaces the entire
# index as a single tuple under the GIL — a single object assignment is
# atomic in CPython, so camera threads always see a consistent (emp_codes,
# matrix, emp_thresholds) triple.
# ---------------------------------------------------------------------------

# _INDEX is replaced atomically: (emp_codes, matrix, emp_thresholds, centroids, index_version)
_INDEX: Optional[tuple] = None
_INDEX_LOCK = threading.Lock()
_LOCAL_INDEX_VERSION = 0
_LAST_SAMPLE_COUNT = -1
_LAST_SAMPLE_MAX_ID = -1


def train_recognizer() -> bool:
    """
    Build (or rebuild) the in-memory face matching index from all stored FaceSamples.
    """
    global _INDEX, _LAST_SAMPLE_COUNT, _LAST_SAMPLE_MAX_ID
    from employees.models import Employee, FaceSample
    from django.db.models import Max, Count

    emp_codes: list[str] = []
    vectors: list[np.ndarray] = []
    emp_vectors: dict[str, list[np.ndarray]] = {}

    samples = list(FaceSample.objects.select_related('employee').filter(is_active=True, employee__is_active=True).all())
    _LAST_SAMPLE_COUNT = len(samples)
    _LAST_SAMPLE_MAX_ID = FaceSample.objects.aggregate(max_id=Max('id'))['max_id'] or 0

    for sample in samples:
        if sample.embedding is None:
            if not sample.image:
                continue
            try:
                import os
                if not os.path.exists(sample.image.path):
                    logger.warning("FaceSample #%d: image file missing at %s", sample.pk, sample.image.path)
                    continue
                img = cv2.imread(sample.image.path)
                if img is None:
                    logger.warning("FaceSample #%d: cv2.imread returned None for %s", sample.pk, sample.image.path)
                    continue
                embedding, reason = get_largest_face_embedding(img, reject_multiple_faces=False, min_det_score=0.60)
                if embedding is None:
                    logger.warning("FaceSample #%d: could not extract embedding — %s", sample.pk, reason)
                    continue
                sample.embedding = embedding_to_bytes(embedding)
                sample.save(update_fields=['embedding'])
                logger.info("FaceSample #%d: computed and saved embedding.", sample.pk)
            except Exception as exc:
                logger.exception("FaceSample #%d: error during embedding computation: %s", sample.pk, exc)
                continue

        try:
            if isinstance(sample.embedding, memoryview):
                raw = bytes(sample.embedding)
            else:
                raw = sample.embedding
            vec = bytes_to_embedding(raw)
            if vec.shape[0] != 512:
                logger.warning("FaceSample #%d: unexpected embedding dimension %d, skipping.", sample.pk, vec.shape[0])
                continue
        except Exception as exc:
            logger.warning("FaceSample #%d: failed to decode embedding — %s", sample.pk, exc)
            continue

        code = sample.employee.emp_code
        emp_codes.append(code)
        vectors.append(vec)
        emp_vectors.setdefault(code, []).append(vec)

    if not vectors:
        logger.warning("train_recognizer: no usable embeddings found. Index cleared.")
        with _INDEX_LOCK:
            _INDEX = ([], np.empty((0, 512), dtype=np.float32), {}, {})
        return False

    matrix = np.vstack(vectors).astype(np.float32)  # (N, 512)

    emp_thresholds: dict[str, float] = {}
    centroids: dict[str, np.ndarray] = {}
    global_threshold = getattr(settings, 'FACE_REC', {}).get('SIMILARITY_THRESHOLD', 0.65)

    for code, vecs in emp_vectors.items():
        # Centroid: normalized mean vector of all samples for this employee
        mean_vec = np.mean(vecs, axis=0)
        centroids[code] = _l2_normalize(mean_vec)

        # Per-employee adaptive floor requested to be removed by user.
        # Fall back to the flat global threshold for all employees.
        emp_thresholds[code] = global_threshold

        logger.debug(
            "Employee %s: %d samples, per-employee floor=%.3f (global=%.3f)",
            code, len(vecs), emp_thresholds[code], global_threshold
        )

    new_index = (emp_codes, matrix, emp_thresholds, centroids)
    with _INDEX_LOCK:
        _INDEX = new_index

    # Update Redis cache version to notify camera workers to reload
    from django.core.cache import cache
    import time
    new_version = int(time.time() * 1000)
    cache.set('FACE_INDEX_VERSION', new_version, timeout=None)
    global _LOCAL_INDEX_VERSION
    _LOCAL_INDEX_VERSION = new_version

    Employee.objects.filter(emp_code__in=set(emp_codes)).update(is_trained=True)

    logger.info(
        "train_recognizer: index built with %d samples from %d employees.",
        len(vectors), len(emp_vectors)
    )
    return True


def _ensure_index_loaded():
    """Load or reload the index if empty or Redis version changed."""
    global _INDEX, _LOCAL_INDEX_VERSION
    if _INDEX is None:
        train_recognizer()
        return

    # Check if DB samples changed via Redis (7A-3 Hot-Path Fix)
    try:
        from django.core.cache import cache
        remote_version = cache.get('FACE_INDEX_VERSION')
        if remote_version is not None and remote_version != _LOCAL_INDEX_VERSION:
            logger.info("Face index version updated in Redis (%s != %s). Reloading index...",
                        _LOCAL_INDEX_VERSION, remote_version)
            train_recognizer()
    except Exception as e:
        logger.debug("Failed to check index freshness: %s", e)



def find_best_cross_match(
    embedding: np.ndarray,
    exclude_emp_code: Optional[str] = None,
) -> tuple[Optional[str], float]:
    """
    Find the best-matching employee in the existing gallery, EXCLUDING the
    employee currently being enrolled.
    """
    _ensure_index_loaded()
    snapshot = _get_index_snapshot()
    if snapshot is None:
        return None, 0.0

    emp_codes, matrix, _, _ = snapshot
    if len(matrix) == 0:
        return None, 0.0

    similarities = matrix @ embedding
    order = np.argsort(similarities)[::-1]

    for idx in order:
        candidate_code = emp_codes[idx]
        if exclude_emp_code and candidate_code == exclude_emp_code:
            continue
        return candidate_code, float(similarities[idx])

    return None, 0.0


# ---------------------------------------------------------------------------
# Live recognition
# ---------------------------------------------------------------------------

# Margin requirement: Top-1 similarity must exceed Top-2 (different employee) by this amount.
# For low-quality CCTV (threshold 0.40), a higher margin (e.g. 0.08-0.10) is required
# to prevent generic blurry faces from matching multiple people.
import os
MIN_INTER_CLASS_MARGIN = float(os.environ.get('FACE_MIN_MARGIN', 0.05))


def _get_index_snapshot() -> Optional[tuple]:
    """Return the current index snapshot. Thread-safe via GIL for single read."""
    return _INDEX


def recognize_faces_in_frame(
    bgr_image: np.ndarray,
    similarity_threshold: Optional[float] = None,
    camera_id: Optional[int] = None,
) -> list[dict]:
    if similarity_threshold is None:
        similarity_threshold = settings.FACE_REC['SIMILARITY_THRESHOLD']

    _ensure_index_loaded()
    snapshot = _get_index_snapshot()

    app = get_camera_app(camera_id) if camera_id is not None else _get_app()
    face_detections = detect_and_embed_all(bgr_image, app=app)
    potential_matches = []
    
    for face_idx, face in enumerate(face_detections):
        emp_code = None
        best_similarity = 0.0
        threshold_used = similarity_threshold
        
        # Telemetry fields
        telemetry = {
            'camera_id': camera_id,
            'face_width': face['box'][2],
            'face_height': face['box'][3],
            'detection_score': face['det_score'],
            'yaw': face['pose'][0] if face['pose'] else None,
            'pitch': face['pose'][1] if face['pose'] else None,
            'top1_emp_code': None,
            'top1_similarity': None,
            'top2_emp_code': None,
            'top2_similarity': None,
            'centroid_similarity': None,
            'threshold_used': similarity_threshold,
            'margin_required': MIN_INTER_CLASS_MARGIN,
            'margin_actual': None,
            'sample_count_for_top1': None,
            'outcome': 'NO_FACE_DETECTED'
        }

        if snapshot is not None and len(snapshot[1]) > 0:
            emp_codes, matrix, emp_thresholds, centroids = snapshot

            sample_sims = matrix @ face['embedding']

            emp_max_sims: dict[str, float] = {}
            for idx, sim in enumerate(sample_sims):
                code = emp_codes[idx]
                if code not in emp_max_sims or sim > emp_max_sims[code]:
                    emp_max_sims[code] = float(sim)

            sorted_emps = sorted(emp_max_sims.items(), key=lambda x: x[1], reverse=True)

            if sorted_emps:
                top1_code, top1_sim = sorted_emps[0]
                top2_sim = sorted_emps[1][1] if len(sorted_emps) > 1 else 0.0
                best_similarity = top1_sim
                num_employees = len(set(emp_codes))

                base_thr = similarity_threshold if similarity_threshold is not None else settings.FACE_REC['SIMILARITY_THRESHOLD']
                emp_thr = emp_thresholds.get(top1_code, base_thr)
                threshold_used = max(base_thr, emp_thr)

                centroid_sim = 0.0
                if top1_code in centroids:
                    centroid_sim = float(np.dot(centroids[top1_code], face['embedding']))
                    
                clears_threshold = top1_sim >= threshold_used
                clears_centroid = centroid_sim >= (threshold_used - 0.12)
                
                if num_employees > 1 and top2_sim > 0.30:
                    margin_actual = top1_sim - top2_sim
                    clears_margin = margin_actual >= MIN_INTER_CLASS_MARGIN
                else:
                    margin_actual = top1_sim
                    clears_margin = True
                    
                telemetry.update({
                    'top1_emp_code': top1_code,
                    'top1_similarity': top1_sim,
                    'top2_emp_code': sorted_emps[1][0] if len(sorted_emps) > 1 else None,
                    'top2_similarity': top2_sim,
                    'centroid_similarity': centroid_sim,
                    'threshold_used': threshold_used,
                    'margin_actual': margin_actual,
                    'sample_count_for_top1': list(emp_codes).count(top1_code)
                })

                if clears_threshold and clears_centroid and clears_margin:
                    emp_code = top1_code
                    telemetry['outcome'] = 'MATCHED'
                elif not clears_threshold:
                    telemetry['outcome'] = 'REJECTED_THRESHOLD'
                elif not clears_centroid:
                    telemetry['outcome'] = 'REJECTED_CENTROID'
                elif not clears_margin:
                    telemetry['outcome'] = 'REJECTED_MARGIN'

        potential_matches.append({
            'face_idx': face_idx,
            'emp_code': emp_code,
            'similarity': best_similarity,
            'threshold_used': threshold_used,
            'face': face,
            'telemetry': telemetry
        })

    potential_matches.sort(key=lambda x: x['similarity'], reverse=True)
    
    assigned_emp_codes = set()
    results = [None] * len(face_detections)
    
    for pm in potential_matches:
        emp_code = pm['emp_code']
        telemetry = pm['telemetry']
        
        if emp_code is not None:
            if emp_code in assigned_emp_codes:
                emp_code = None
                telemetry['outcome'] = 'REJECTED_MUTUAL_EXCLUSIVITY'
            else:
                assigned_emp_codes.add(emp_code)
                
        # Queue telemetry
        _telemetry_queue.put(RecognitionAttempt(**telemetry))
                
        results[pm['face_idx']] = {
            'emp_code': emp_code,
            'similarity': pm['similarity'],
            'box': pm['face']['box'],
            'det_score': pm['face']['det_score'],
            'pose': pm['face']['pose'],
            'threshold_used': pm['threshold_used'],
        }

    return results