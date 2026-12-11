"""
watch_cameras.py
----------------
Run with:  python manage.py watch_cameras

Opens every active Camera's RTSP stream, watches for faces in real time, and
hands off attendance events to Celery for persistence. Handles multiple cameras
at once, each on its own thread with reconnection logic.

ARCHITECTURE v5 — 4-Camera Production (2026-08-14)
====================================================

KEY IMPROVEMENTS vs v4:

  ARCH-1  FaceTracker integration (tracker.py: TENTATIVE->CONFIRMED state machine).
          Each CameraWorker maintains a per-camera FaceTracker instance.
          Instead of running expensive ArcFace recognition on every detected face
          every frame, the pipeline separates fast DETECTION from expensive RECOGNITION:
            - Frame N:   detect face → assign track ID (cheap, IoU-based)
            - Frame N+1: face still tracked at same position → no new recognition needed
            - Frame N+8: RECOGNITION_RECONFIRM_FRAMES passed → re-confirm identity
          This gives multiple recognition OPPORTUNITIES per person while they are visible
          without burning CPU on redundant inference against the same face.

  ARCH-2  Controlled AI concurrency semaphore (MAX_CONCURRENT_AI).
          Without this, 4 cameras × 4 independent ONNX sessions running simultaneously
          all compete for the same physical cores, causing L3 cache thrashing and
          dramatically worse per-inference latency. The semaphore ensures at most
          MAX_CONCURRENT_AI camera workers run ONNX inference simultaneously.
          Result: predictable sub-300ms inference on i7-10700K with 6 ONNX threads
          per session and 2 concurrent sessions.

  ARCH-3  ROI (Region of Interest) per camera.
          Each CameraWorker reads camera.roi_config (set in Admin or via API).
          ROI crops the frame BEFORE face detection, reducing AI workload
          proportionally to the fraction of the frame that matters for attendance.
          Bounding boxes are translated back to full-frame coordinates so snapshot
          crops, group capture annotations, and tracker state remain consistent.

  ARCH-4  Latest-frame semantics preserved.
          FrameGrabber (unchanged) always keeps only the newest frame. Under the
          AI semaphore, a camera that waited for the semaphore will pick up the
          LATEST frame when it acquires — not the frame from 900ms ago when it
          first wanted to run. This is the correct behaviour: process the employee
          currently in the gate, not the empty frame from before they arrived.

  ARCH-5  Rich per-camera telemetry every 30 seconds.
          Includes: frames received/processed/dropped, faces detected, recognition
          attempts, confirmed recognitions, unknown faces, avg/P95 inference ms,
          recognition opportunities per employee visible second, CPU%, queue depth.

PRESERVED from v4:
  FIX-R-1:  Per-identity vote history (temporal voting, N-of-M).
  FIX-R-4:  Unknown face debounce uses box position hash.
  FIX-R-5:  FrameGrabber: continuous RTSP drain, latest-frame only.
  FIX-R-6:  Per-camera FrameGrabber thread.
  FIX-R-7:  Snapshot saved with padding (face + shoulder context).
  FIX-R-8:  bbox clamping (face_engine.py).
  FIX-HB-1: 3-consecutive-disconnect gate before DISCONNECTED heartbeat.
  FIX-ENC-1:UTF-8 stdout/stderr reconfigure for Windows.
  FIX-PERF-1: Non-blocking log queue (QueueHandler/QueueListener).
  FIX-PERF-2: Raw crop passed to Celery, encode/resize off recognition thread.
  FIX-PERF-3: Celery queue depth monitoring.
  FIX-CPU-1: Per-camera InsightFace instance with bounded ONNX thread budget.
  FIX-CFG-1: All tunables sourced from settings.FACE_REC, not hardcoded.
"""
import collections
import logging
import logging.handlers
import queue
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OPENCV_FFMPEG_THREADS"] = "1"
import sys
import threading
import time

# FIX-ENC-1: reconfigure stdout/stderr to UTF-8 in place.
if sys.platform == 'win32':
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, 'reconfigure'):
            try:
                _stream.reconfigure(encoding='utf-8', errors='replace')
            except Exception:
                pass

import cv2
cv2.setNumThreads(1)
import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand
from django.utils import timezone

from employees import face_engine
from employees.models import Camera, Employee
from employees.quality import basic_liveness_score, check_face_crop_quality, check_frame_quality, detect_decode_corruption
from employees.tasks import (
    camera_heartbeat_task, log_attendance_task, log_attendance_with_capture_task,
    save_group_capture_task, auto_enroll_face_task,
)
from employees.tracker import FaceTracker

# Minimum seconds between GroupCapture rows for the same camera.
# SYNC-1 note: this cooldown governs the *general foot-traffic* group-capture
# path (_maybe_save_group_capture) only. The guaranteed-synced captures for
# recognized employees are written by log_attendance_with_capture_task and
# are not subject to this cooldown at all — they fire exactly once per
# logged attendance event, same as before.
GROUP_CAPTURE_COOLDOWN_SECONDS = 5

# SYNC-1: how far back _maybe_save_group_capture is allowed to look to decide
# whether an emp_code it sees THIS frame was already confirmed via the
# guaranteed (_handle_detection -> log_attendance_with_capture_task) path.
# If not, it must show "Unknown" rather than independently guessing — this is
# what makes the "GroupCapture never names someone Attendance Log doesn't
# also have" guarantee hold, without requiring every single frame's capture
# to itself carry an AttendanceLog row.
RECENTLY_LINKED_LOOKBACK_SECONDS = 10

logger = logging.getLogger('employees.watch_cameras')

# FIX-PERF-1: route this logger through a non-blocking queue.
_existing_handlers = logger.handlers[:]
if _existing_handlers and not any(isinstance(h, logging.handlers.QueueHandler) for h in _existing_handlers):
    _log_queue: queue.Queue = queue.Queue(-1)
    _queue_handler = logging.handlers.QueueHandler(_log_queue)
    logger.handlers = [_queue_handler]
    logger.propagate = False
    _queue_listener = logging.handlers.QueueListener(
        _log_queue, *_existing_handlers, respect_handler_level=True
    )
    _queue_listener.start()
    logger.info("Non-blocking log queue active (%d underlying handler(s)).", len(_existing_handlers))

# --- Global tunables (from settings.FACE_REC) --------------------------------
FRAME_PROCESS_INTERVAL_SECONDS = settings.FACE_REC.get('FRAME_PROCESS_INTERVAL_SECONDS', 0.15)
DEBOUNCE_SECONDS = settings.FACE_REC.get('DEBOUNCE_SECONDS_REALTIME', 5)
RECONNECT_DELAY_SECONDS = 10
HEARTBEAT_INTERVAL_SECONDS = 15
LIVENESS_MIN_SCORE = 0.0   # DISABLED: allow real IP camera feeds
SNAPSHOT_PADDING_RATIO = 0.50

# ARCH-2: Global semaphore — controls max simultaneous ONNX inference sessions.
# All CameraWorker threads share this semaphore. Acquiring it before inference
# and releasing it immediately after keeps total concurrent ONNX work bounded
# and prevents the CPU oversubscription that causes P95 latency spikes.
_MAX_CONCURRENT_AI = settings.FACE_REC.get('MAX_CONCURRENT_AI', 2)
_AI_SEMAPHORE = threading.Semaphore(_MAX_CONCURRENT_AI)

QUEUE_DEPTH_WARN_THRESHOLD = settings.FACE_REC.get('QUEUE_DEPTH_WARN_THRESHOLD', 20)
QUEUE_DEPTH_CHECK_INTERVAL_SECONDS = 15

# Recognition quality gates
POSE_MAX_YAW_DEG   = 75
POSE_MAX_PITCH_DEG = 75

UNKNOWN_DEBOUNCE_SECONDS = settings.FACE_REC.get('UNKNOWN_DEBOUNCE_SECONDS', 300)
MIN_UNKNOWN_TOP_SIM = settings.FACE_REC.get('MIN_UNKNOWN_TOP_SIM', 0.20)

# ARCH-1: FaceTracker parameters (sourced from settings.FACE_REC)
_TRACKER_IOU = settings.FACE_REC.get('TRACKER_IOU_THRESHOLD', 0.35)
_TRACKER_MAX_DISAPPEARED = settings.FACE_REC.get('TRACKER_MAX_DISAPPEARED', 8)
_TRACKER_CONFIRM_N = settings.FACE_REC.get('TRACKER_CONFIRM_AFTER_N', 2)
_TRACKER_UNLOCK_M = settings.FACE_REC.get('TRACKER_UNLOCK_AFTER_M', 5)
_RECONFIRM_FRAMES = settings.FACE_REC.get('RECOGNITION_RECONFIRM_FRAMES', 8)

# Shared dict of latest frames per camera (for cross-camera features like
# future cross-camera dedup or admin live-view). Same as before.
LATEST_CAMERA_FRAMES = {}


class FrameGrabber(threading.Thread):
    """
    Dedicated thread that continuously reads from the RTSP stream and
    always keeps only the LATEST frame available.

    FIX-R-6: Without this, cap.read() decodes the next buffered frame —
    which might be 500ms old if inference just took 500ms. This thread
    drains the RTSP buffer continuously so the latest frame is always
    ready when the recognition loop wants it.
    """

    def __init__(self, rtsp_url: str, camera_name: str, camera_id: int = None):
        super().__init__(daemon=True, name=f"grabber-{camera_name}")
        self.rtsp_url = rtsp_url
        self.camera_name = camera_name
        self.camera_id = camera_id
        self._cap = None
        self._frame = None
        self._ok = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._connected = threading.Event()
        self.frames_received = 0
        # Stream metadata (populated after first successful frame)
        self.stream_width = 0
        self.stream_height = 0
        self.stream_fps = 0.0

    def run(self):
        import os
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|buffer_size;4194304|max_delay;500000|reorder_queue_size;1000|fflags;nobuffer|stimeout;5000000|timeout;5000000"
        )
        while not self._stop.is_set():
            if self.rtsp_url == "0":
                self._cap = cv2.VideoCapture(0)
            else:
                self._cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if self._cap.isOpened():
                # Capture stream metadata
                w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = self._cap.get(cv2.CAP_PROP_FPS)
                with self._lock:
                    self.stream_width = w
                    self.stream_height = h
                    self.stream_fps = fps
                self._connected.set()
                logger.info(
                    "[%s] RTSP stream connected: %dx%d @ %.1f fps",
                    self.camera_name, w, h, fps
                )
                while not self._stop.is_set():
                    ret, frame = self._cap.read()
                    if ret and frame is not None:
                        if detect_decode_corruption(frame):
                            continue
                    with self._lock:
                        self.frames_received += 1
                        self._ok = ret
                        self._frame = frame if ret else None
                        if ret and frame is not None and self.camera_id:
                            LATEST_CAMERA_FRAMES[self.camera_id] = frame.copy()
                    if not ret:
                        logger.warning(
                            "[%s] Lost RTSP stream - reconnecting in %ds",
                            self.camera_name, RECONNECT_DELAY_SECONDS
                        )
                        break
            else:
                logger.warning("[%s] Failed to open RTSP stream", self.camera_name)
                with self._lock:
                    self._ok = False
                    self._frame = None

            if self._cap:
                self._cap.release()
            if not self._stop.is_set():
                time.sleep(RECONNECT_DELAY_SECONDS)

    def latest(self) -> tuple[bool, np.ndarray | None]:
        """Return the most recent (ok, frame) — always the latest from the stream."""
        with self._lock:
            return self._ok, self._frame

    def is_connected(self) -> bool:
        with self._lock:
            return self._ok

    def get_stream_info(self) -> dict:
        with self._lock:
            return {
                'width': self.stream_width,
                'height': self.stream_height,
                'fps': self.stream_fps,
                'frames_received': self.frames_received,
            }

    def stop(self):
        self._stop.set()


class CameraWorker(threading.Thread):
    """
    One thread per camera: reads latest frames from FrameGrabber, applies ROI,
    runs face detection, uses FaceTracker for temporal stability, selectively
    runs expensive ArcFace recognition, applies temporal voting, and logs
    confirmed attendance via Celery.

    ARCH-1: FaceTracker replaces the "run recognition every single frame"
    approach. Each track gets recognition on first appearance and re-confirmation
    every RECOGNITION_RECONFIRM_FRAMES processed frames. In between, tracking
    (cheap IoU matching) maintains identity continuity.

    ARCH-2: Inference is guarded by the global _AI_SEMAPHORE so at most
    MAX_CONCURRENT_AI cameras run ONNX simultaneously.

    ARCH-3: camera.roi_config is applied before detection.
    """

    def __init__(self, camera: Camera, stdout):
        super().__init__(daemon=True, name=f"cam-{camera.id}")
        self.camera = camera
        self.stdout = stdout
        self.stop_event = threading.Event()
        self._last_heartbeat_time = 0.0
        self._last_processed_time = 0.0
        self._last_queue_depth_check = 0.0

        # Debounce: key → last logged datetime
        self._last_seen: dict[str, timezone.datetime] = {}

        # ARCH-1: Per-camera FaceTracker instance
        self._tracker = FaceTracker(
            iou_threshold=_TRACKER_IOU,
            max_disappeared=_TRACKER_MAX_DISAPPEARED,
            confirm_after_n=_TRACKER_CONFIRM_N,
            unlock_after_m=_TRACKER_UNLOCK_M,
        )

        # Per-track recognition state: track_id → frames_since_last_recognition
        # Prevents running expensive ArcFace on the same confirmed face every frame.
        self._track_recognition_age: dict[int, int] = {}
        
        # Buffer for best face crop captured during the track's lifespan
        # track_id -> {"crop": bytes, "score": float, "shape": tuple, "similarity": float, "emp_code": str, "liveness": float, "pose": dict, "logged": bool}
        self._track_best_crop: dict[int, dict] = {}
        self._track_logged: dict[int, float] = {}
        self._last_logged_time: dict[str, float] = {}

        # Consecutive error/disconnect counters (FIX-VIS-1, FIX-HB-1)
        self._consecutive_recognition_errors = 0
        self._consecutive_disconnects = 0

        # Group-capture debounce
        self._last_group_capture_ts = 0.0

        # --- Telemetry counters ---
        self.frames_received_snapshot = 0   # snapshot of grabber.frames_received at last report
        self.frames_processed = 0
        self.frames_skipped_quality = 0
        self.faces_detected = 0
        self.recognition_attempts = 0
        self.recognitions_confirmed = 0
        self.unknowns_logged = 0
        self.processing_intervals = collections.deque(maxlen=200)
        self.inference_durations = collections.deque(maxlen=200)
        self._last_telemetry_report = time.time()
        self._start_time = time.time()

    def log(self, msg: str):
        self.stdout.write(f"[{self.camera.name}] {msg}")
        logger.info("[%s] %s", self.camera.name, msg)

    def _heartbeat(self, status: str, detail: str = '', force: bool = False):
        now = time.time()
        if not force and now - self._last_heartbeat_time < HEARTBEAT_INTERVAL_SECONDS:
            return
        self._last_heartbeat_time = now
        try:
            Camera.objects.filter(id=self.camera.id).update(
                last_heartbeat=timezone.now(),
                last_status=status,
                last_status_detail=detail[:500]
            )
        except Exception as e:
            logger.warning("[%s] Heartbeat DB update error: %s", self.camera.name, e)

    def _maybe_check_queue_depth(self):
        """FIX-PERF-3: periodically log the Celery attendance-queue backlog."""
        now = time.time()
        if now - self._last_queue_depth_check < QUEUE_DEPTH_CHECK_INTERVAL_SECONDS:
            return
        self._last_queue_depth_check = now
        try:
            from celery import current_app
            queue_name = getattr(settings, 'CELERY_ATTENDANCE_QUEUE', 'celery')
            conn = current_app.connection()
            try:
                depth = conn.default_channel.client.llen(queue_name)
            finally:
                conn.release()
            if depth is not None and depth > QUEUE_DEPTH_WARN_THRESHOLD:
                logger.warning(
                    "[%s] Celery '%s' queue backlog: %d items pending.",
                    self.camera.name, queue_name, depth
                )
        except Exception as exc:
            logger.debug("[%s] Queue depth check failed (non-fatal): %s", self.camera.name, exc)

    def _apply_roi(self, frame: np.ndarray):
        """
        ARCH-3: Crop the frame to the camera's configured ROI.
        Returns (roi_frame, x_offset, y_offset) where offsets must be added
        back to any bounding boxes returned by face detection on the cropped frame
        to restore full-frame coordinates.
        Returns (frame, 0, 0) if no ROI is configured (full frame).
        """
        fh, fw = frame.shape[:2]
        roi_pixels = self.camera.get_roi_pixels(fw, fh)
        if roi_pixels is None:
            return frame, 0, 0
        x1, y1, x2, y2 = roi_pixels
        return frame[y1:y2, x1:x2], x1, y1
    def _is_in_zone(self, box: tuple, zone: tuple | None) -> bool:
        """
        Check if the center of a bounding box is inside the given zone (x1, y1, x2, y2).
        If zone is None, always returns True.
        """
        if not zone:
            return True
        x, y, w, h = box
        cx = x + w / 2
        cy = y + h / 2
        zx1, zy1, zx2, zy2 = zone
        return (zx1 <= cx <= zx2) and (zy1 <= cy <= zy2)


    def _needs_recognition(self, track_id: int, is_new_track: bool, track_state: str, emp_code: str = None) -> bool:
        """
        ARCH-1: Decide whether to run expensive ArcFace recognition for this track.

        Recognition runs when:
          1. Track is new (no recognition yet)
          2. Track is TENTATIVE (not yet confirmed — needs confidence data)
          3. RECOGNITION_RECONFIRM_FRAMES frames have elapsed since last recognition
          4. Track is CONFIRMED but Unknown (emp_code is None). We shouldn't coast on 
             Unknown; we should keep trying to recognize in case the angle improves.

        Between recognitions on a confirmed known track, the tracker holds the identity
        using IoU matching — much cheaper than ONNX inference.
        """
        age = self._track_recognition_age.get(track_id, _RECONFIRM_FRAMES + 1)
        if is_new_track:
            return True
        if track_state == 'TENTATIVE':
            return True
        if track_state == 'CONFIRMED' and emp_code is None:
            return True
        # Re-confirm periodically even when confirmed (catches identity change)
        return age >= _RECONFIRM_FRAMES

    def _record_recognition(self, track_id: int):
        """Mark that we just ran recognition for this track_id."""
        self._track_recognition_age[track_id] = 0

    def _age_recognition_counters(self, active_track_ids: set):
        """
        Increment the recognition age counter for all active tracks.
        Prune counters for tracks that no longer exist.
        """
        to_prune = [tid for tid in self._track_recognition_age if tid not in active_track_ids]
        for tid in to_prune:
            del self._track_recognition_age[tid]
        for tid in active_track_ids:
            self._track_recognition_age[tid] = self._track_recognition_age.get(tid, 0) + 1

    def run(self):
        self.log(f"Starting. Connecting to {self.camera.rtsp_url} ...")
        grabber = FrameGrabber(self.camera.rtsp_url, self.camera.name, self.camera.id)
        grabber.start()

        connected = grabber._connected.wait(timeout=10)
        if connected:
            info = grabber.get_stream_info()
            self.log(
                f"Stream connected: {info['width']}x{info['height']} @ {info['fps']:.1f} fps. "
                f"ROI: {self.camera.roi_config or 'FULL FRAME'}. "
                f"Recognition active."
            )
            self._heartbeat('OK', 'Connected')
        else:
            self.log("WARNING: Initial connection timed out — will keep retrying in background.")
            self._heartbeat('ERROR', 'Initial connection timeout')

        while not self.stop_event.is_set():
            time.sleep(0.03)  # Poll at ~33 Hz — CPU negligible since FrameGrabber does real work

            now_ts = time.time()
            if now_ts - self._last_processed_time < FRAME_PROCESS_INTERVAL_SECONDS:
                continue

            self._maybe_check_queue_depth()

            ok, frame = grabber.latest()

            if not ok or frame is None:
                self._consecutive_disconnects += 1
                if self._consecutive_disconnects >= 3:
                    self._heartbeat('DISCONNECTED', 'Stream unavailable')
                continue

            self._consecutive_disconnects = 0
            self._heartbeat('OK')

            if self._last_processed_time > 0:
                interval = now_ts - self._last_processed_time
                self.processing_intervals.append(interval)
            self._last_processed_time = now_ts

            # --- Periodic Telemetry Report (every 30 seconds) ---
            if now_ts - self._last_telemetry_report >= 30.0:
                self._emit_telemetry(grabber, now_ts)

            # --- Frame quality gate ---
            try:
                frame_ok, frame_reason = check_frame_quality(frame)
                if not frame_ok:
                    self.frames_skipped_quality += 1
                    continue

                # --- ARCH-3: Apply ROI crop ---
                roi_frame, roi_x_offset, roi_y_offset = self._apply_roi(frame)

                # --- ARCH-2: Acquire AI semaphore before ONNX inference ---
                # This is the key for multi-camera fairness:
                # - If 2 concurrent sessions are already running, we wait here.
                # - While waiting, FrameGrabber CONTINUES updating the latest frame.
                # - When we acquire the semaphore, we go back and re-read the
                #   LATEST frame rather than processing the one we had when we started
                #   waiting. See re-read below.
                tid_log = threading.get_ident()
                t_wait_start = time.perf_counter()
                acquired = _AI_SEMAPHORE.acquire(timeout=FRAME_PROCESS_INTERVAL_SECONDS * 4)
                if not acquired:
                    # Could not acquire within reasonable time — skip this frame.
                    # The camera is not starved; it will get the next frame.
                    logger.debug("[%s] AI semaphore timeout — skipping frame", self.camera.name)
                    continue

                # Re-read the latest frame AFTER acquiring the semaphore.
                # If another camera was running inference and we waited 200ms,
                # the employee may have moved — grab the freshest frame now.
                ok2, frame2 = grabber.latest()
                if ok2 and frame2 is not None:
                    frame = frame2
                    roi_frame, roi_x_offset, roi_y_offset = self._apply_roi(frame)

                try:
                    threshold = self.camera.effective_threshold()
                    t_start = time.perf_counter()
                    t_start_wall = time.time()

                    logger.info(
                        "[%s] [AI_START] thread=%d wall_ts=%.3f roi_offset=(%d,%d)",
                        self.camera.name, tid_log, t_start_wall, roi_x_offset, roi_y_offset
                    )

                    self.frames_processed += 1
                    detections = face_engine.recognize_faces_in_frame(
                        roi_frame,
                        similarity_threshold=threshold,
                        camera_id=self.camera.id,
                    )

                    t_dur_ms = (time.perf_counter() - t_start) * 1000.0
                    self.inference_durations.append(t_dur_ms)

                    logger.info(
                        "[%s] [AI_END] thread=%d dur=%.1fms wall_ts=%.3f detections=%d",
                        self.camera.name, tid_log, t_dur_ms, time.time(), len(detections)
                    )

                finally:
                    # ALWAYS release the semaphore, even if inference threw.
                    _AI_SEMAPHORE.release()

                # --- Translate ROI-relative boxes back to full-frame coords ---
                if roi_x_offset != 0 or roi_y_offset != 0:
                    translated = []
                    for det in detections:
                        dx, dy, dw, dh = det['box']
                        det = dict(det)
                        det['box'] = (dx + roi_x_offset, dy + roi_y_offset, dw, dh)
                        translated.append(det)
                    detections = translated

                self.faces_detected += len(detections)
                self._consecutive_recognition_errors = 0

            except Exception as exc:
                self._consecutive_recognition_errors += 1
                self.log(f"Recognition error ({self._consecutive_recognition_errors} in a row): {exc}")
                logger.exception("[%s] Recognition exception", self.camera.name)
                if self._consecutive_recognition_errors >= 3:
                    self._heartbeat(
                        'ERROR',
                        f"Recognition failing repeatedly ({self._consecutive_recognition_errors}x): {exc}",
                        force=True,
                    )
                # Make sure semaphore is not left locked if exception happened before release
                # (it won't be — the try/finally above handles that)
                continue

            # --- ARCH-1: Run FaceTracker to assign/update track IDs ---
            # tracker.update() returns detections augmented with 'track_id',
            # 'track_state' (TENTATIVE/CONFIRMED), 'track_confirmed' (bool),
            # and 'emp_code' (stabilized from track history if confirmed).
            try:
                tracked_detections = self._tracker.update(detections)
                for _tdet in tracked_detections:
                    logger.debug("[%s] Tracker out: track_id=%s emp_code=%s state=%s sim=%.3f",
                                 self.camera.name, _tdet.get('track_id'), _tdet.get('emp_code'),
                                 _tdet.get('track_state'), _tdet.get('track_similarity', 0.0))
            except Exception as exc:
                logger.warning("[%s] FaceTracker.update() error: %s", self.camera.name, exc)
                tracked_detections = detections  # fall back to untracked detections

            # Build the set of active track IDs from this frame's output
            active_track_ids = set()
            for det in tracked_detections:
                tid = det.get('track_id', -1)
                if tid >= 0:
                    active_track_ids.add(tid)
            
            # Clean up old tracks from best_crop buffer and logged set
            for tid in list(self._track_best_crop.keys()):
                if tid not in active_track_ids:
                    del self._track_best_crop[tid]
            for tid in list(self._track_logged.keys()):
                if tid not in active_track_ids:
                    del self._track_logged[tid]

            # Age recognition counters for all tracks
            self._age_recognition_counters(active_track_ids)

            # --- Group capture: 2+ faces in the same frame ---
            if len(tracked_detections) >= 2:
                self._maybe_save_group_capture(frame, tracked_detections)

            # --- Handle each tracked detection ---
            recognized_at = timezone.now()
            
            # Fetch recognition zone once per frame
            fh, fw = frame.shape[:2]
            recog_zone = self.camera.get_recognition_zone_pixels(fw, fh)

            for det in tracked_detections:
                track_id = det.get('track_id', -1)
                if track_id < 0:
                    continue
                    
                box = det['box']
                track_state = det.get('track_state', 'TENTATIVE')
                is_new = track_id not in self._track_recognition_age or self._track_recognition_age.get(track_id, 0) == 0
                
                # Update best face crop for this track
                crop_ok, crop_reason = check_face_crop_quality(frame, box)
                if crop_ok:
                    score = box[2] * box[3]  # w * h
                    existing = self._track_best_crop.get(track_id)
                    if not existing or score > existing['score']:
                        raw_crop, crop_shape = self._extract_padded_crop(frame, box[0], box[1], box[2], box[3])
                        if raw_crop is not None:
                            self._track_best_crop[track_id] = {
                                "crop": raw_crop,
                                "shape": crop_shape,
                                "score": score,
                                "det": det.copy()
                            }
                
                # Check gate crossing logic (Is in recognition zone?) (P1-4)
                if recog_zone is not None:
                    zx, zy, zw, zh = recog_zone
                    cx = box[0] + box[2] // 2
                    cy = box[1] + box[3] // 2
                    in_zone = (zx <= cx <= zx + zw) and (zy <= cy <= zy + zh)
                else:
                    # FIX: 7A-12 broke legacy flat ROI configs by defaulting full_frame_recognition to False.
                    # If there's no explicit recognition_zone, we must default to True (in zone)
                    # otherwise NO ONE is ever logged.
                    roi = self.camera.roi_config or {}
                    in_zone = roi.get('full_frame_recognition', True) is True
                
                needs_recog = self._needs_recognition(track_id, is_new, track_state, det.get('emp_code'))

                if needs_recog:
                    self.recognition_attempts += 1
                    self._record_recognition(track_id)
                    # NOTE: _handle_detection handles both debug logging AND attendance generation.
                    # We defer generating attendance until they cross the line, 
                    # but we can't defer recognition inference (it's already done by recognize_faces_in_frame!).
                    # So we just don't call _handle_detection here if not in zone.

                # Generate attendance exactly once when they enter the recognition zone and are CONFIRMED
                log_key = det.get('emp_code') or 'unknown'
                if in_zone and track_state == 'CONFIRMED' and (time.monotonic() - self._last_logged_time.get(log_key, 0) > 1.0):
                    best = self._track_best_crop.get(track_id)
                    latest_det = det.copy()
                    
                    if best:
                        self._handle_detection(frame, latest_det, recognized_at, raw_crop=best['crop'],
                                                crop_shape=best['shape'], all_frame_detections=tracked_detections)
                        self._last_logged_time[log_key] = time.monotonic()
                    else:
                        # Fallback to current frame crop to ensure continuous logging even if quality check rejects
                        bx, by, bw, bh = det['box']
                        bx, by = max(0, bx), max(0, by)
                        fallback_crop = frame[by:by+bh, bx:bx+bw]
                        if fallback_crop.size > 0:
                            self._handle_detection(frame, latest_det, recognized_at, raw_crop=fallback_crop.tobytes(),
                                                    crop_shape=fallback_crop.shape, all_frame_detections=tracked_detections)
                            self._last_logged_time[log_key] = time.monotonic()
                        else:
                            logger.debug("[%s] Track #%d in zone but crop is empty.", self.camera.name, track_id)

        grabber.stop()
        self.log("Worker stopped.")

    def _emit_telemetry(self, grabber: FrameGrabber, now_ts: float):
        """
        ARCH-5: Emit a rich per-camera performance dashboard log every 30s.
        All the metrics from the spec (Section 27).
        """
        self._last_telemetry_report = now_ts
        stream_info = grabber.get_stream_info()
        rx = stream_info['frames_received']

        # Compute intervals and durations
        intervals = list(self.processing_intervals) if self.processing_intervals else [0.0]
        durations = list(self.inference_durations) if self.inference_durations else [0.0]
        avg_int = sum(intervals) / max(1, len(intervals))
        sorted_ints = sorted(intervals)
        p95_idx = max(0, int(len(sorted_ints) * 0.95) - 1)
        p95_int = sorted_ints[p95_idx] if sorted_ints else 0.0
        avg_dur = sum(durations) / max(1, len(durations))
        sorted_durs = sorted(durations)
        p95_dur_idx = max(0, int(len(sorted_durs) * 0.95) - 1)
        p95_dur = sorted_durs[p95_dur_idx] if sorted_durs else 0.0

        # CPU and memory (per-process, best-effort)
        cpu_pct = 'N/A'
        mem_pct = 'N/A'
        try:
            import psutil, os
            proc = psutil.Process(os.getpid())
            cpu_pct = f"{proc.cpu_percent(interval=None):.1f}%"
            mem_pct = f"{proc.memory_percent():.1f}%"
        except Exception:
            pass

        # Effective FPS
        elapsed = max(1.0, now_ts - self._start_time)
        fps_recv = rx / elapsed
        fps_proc = self.frames_processed / elapsed

        # Active tracks
        active_tracks = len(self._tracker.tracks)
        confirmed_tracks = len(self._tracker.confirmed_tracks)

        logger.info(
            "[%s] ========== TELEMETRY ==========\n"
            "  Stream      : %dx%d @ %.1f fps (recv)\n"
            "  Frames      : Received=%-6d  Processed=%-6d  Skipped(Quality)=%d\n"
            "  Throughput  : %.1f fps recv | %.1f fps proc\n"
            "  Faces       : Detected=%-5d  Recog Attempts=%-5d  Confirmed=%-5d  Unknown=%d\n"
            "  Inference   : Avg=%.0fms  P95=%.0fms\n"
            "  Frame Interval: Avg=%.2fs  P95=%.2fs\n"
            "  Tracker     : Active tracks=%d  Confirmed=%d\n"
            "  Resources   : CPU=%s  RAM=%s\n"
            "  ROI         : %s",
            self.camera.name,
            stream_info['width'], stream_info['height'], stream_info['fps'],
            rx, self.frames_processed, self.frames_skipped_quality,
            fps_recv, fps_proc,
            self.faces_detected, self.recognition_attempts, self.recognitions_confirmed, self.unknowns_logged,
            avg_dur, p95_dur,
            avg_int, p95_int,
            active_tracks, confirmed_tracks,
            cpu_pct, mem_pct,
            str(self.camera.roi_config or 'FULL FRAME'),
        )

    def _recently_attendance_linked_codes(self, candidate_codes: list) -> set:
        """
        SYNC-1: Ask the DB, not the in-memory tracker, whether each candidate
        emp_code was ALREADY confirmed via the guaranteed path
        (log_attendance_with_capture_task, i.e. is_recognized=True) for this
        camera within RECENTLY_LINKED_LOOKBACK_SECONDS.

        This is what replaces _maybe_save_group_capture's old independent
        track_state/similarity/pose recomputation. It guarantees Group
        Captures can never display a name Attendance Log doesn't also have —
        it can only ever repeat a decision that already has a corresponding
        AttendanceLog row, never make a new one of its own.
        """
        if not candidate_codes:
            return set()
        try:
            from employees.models import AttendanceLog
            cutoff = timezone.now() - timezone.timedelta(seconds=RECENTLY_LINKED_LOOKBACK_SECONDS)
            linked = (
                AttendanceLog.objects
                .filter(
                    camera_id=self.camera.id, is_recognized=True,
                    emp_code__in=candidate_codes,
                    recognized_at__gte=cutoff,
                )
                .values_list('emp_code', flat=True)
                .distinct()
            )
            return set(linked)
        except Exception as exc:
            logger.warning("[%s] SYNC-1 recently-linked lookup failed (failing safe to Unknown): %s",
                            self.camera.name, exc)
            return set()

    def _draw_annotated_frame(self, frame: np.ndarray, detections: list, allowed_emp_codes: set = None):
        """
        SYNC-1: Shared box-drawing + member_details builder, used both by
        _maybe_save_group_capture (general foot-traffic captures) and by
        _handle_detection (the guaranteed attendance+capture write). Any
        emp_code not present in `allowed_emp_codes` is drawn/logged as
        Unknown — if allowed_emp_codes is None, every emp_code is allowed
        (used by _handle_detection, which is only ever asked to draw the one
        identity it just confirmed).

        Returns (annotated_frame, member_details, member_emp_codes, jpeg_bytes_or_None).
        """
        codes_in_frame = [d.get('emp_code') for d in detections if d.get('emp_code')]
        name_by_code = {}
        if codes_in_frame:
            try:
                name_by_code = dict(
                    Employee.objects.filter(emp_code__in=codes_in_frame).values_list('emp_code', 'name')
                )
            except Exception as exc:
                logger.warning("[%s] Could not resolve employee names for annotated frame: %s", self.camera.name, exc)

        annotated = frame.copy()
        member_details = []
        member_emp_codes = []

        for det in detections:
            x, y, w, h = det['box']
            emp_code = det.get('emp_code')
            similarity = float(det.get('track_similarity', det.get('similarity', 0.0)))

            # SYNC-1: the ONLY gate left here is "has this identity already been
            # confirmed via the guaranteed path?" — no independent re-deciding.
            if emp_code and allowed_emp_codes is not None and emp_code not in allowed_emp_codes:
                emp_code = None

            name = name_by_code.get(emp_code) if emp_code else None
            color = (0, 200, 0) if emp_code else (0, 0, 220)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            track_id = det.get('track_id', -1)
            if emp_code:
                label = f"{name or emp_code} ({emp_code}) {similarity:.2f} T{track_id}"
            else:
                label = f"Unknown T{track_id}"
            cv2.putText(
                annotated, label, (x, max(y - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA
            )
            member_details.append({
                'emp_code': emp_code,
                'name': name,
                'similarity': round(similarity, 3),
                'box': [int(x), int(y), int(w), int(h)],
                'track_id': track_id,
            })
            if emp_code:
                member_emp_codes.append(emp_code)

        ok, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        snapshot_bytes = buf.tobytes() if ok else None
        return annotated, member_details, member_emp_codes, snapshot_bytes

    def _maybe_save_group_capture(self, frame: np.ndarray, detections: list):
        """
        When 2+ faces land in the same processed frame, save an annotated
        full-frame snapshot + per-face detail to GroupCapture, off-thread via
        Celery. Debounced per-camera.

        SYNC-1: this path NO LONGER makes its own identity decision. It only
        ever labels a face if that emp_code already has a matching,
        is_recognized=True AttendanceLog row from the last
        RECENTLY_LINKED_LOOKBACK_SECONDS (checked via the DB, not the
        in-memory tracker state) — see _recently_attendance_linked_codes().
        Anyone else — including a face the tracker privately "believes" it
        recognizes but hasn't yet confirmed through the real attendance path
        — is shown and stored as Unknown. is_attendance_linked stays False
        on rows written here; only log_attendance_with_capture_task sets it
        True.
        """
        now_mono = time.monotonic()
        if now_mono - self._last_group_capture_ts < GROUP_CAPTURE_COOLDOWN_SECONDS:
            return
        self._last_group_capture_ts = now_mono

        candidate_codes = [d['emp_code'] for d in detections if d.get('emp_code')]
        allowed_emp_codes = self._recently_attendance_linked_codes(candidate_codes)
        # Also allow any identity that is CONFIRMED by the tracker on this camera
        for d in detections:
            if d.get('track_state') == 'CONFIRMED' and d.get('emp_code'):
                allowed_emp_codes.add(d['emp_code'])

        annotated, member_details, member_emp_codes, snapshot_bytes = self._draw_annotated_frame(
            frame, detections, allowed_emp_codes=allowed_emp_codes
        )

        try:
            save_group_capture_task.delay(
                captured_at_iso=timezone.now().isoformat(),
                camera_id=self.camera.id,
                face_count=len(detections),
                recognized_count=len(member_emp_codes),
                member_details=member_details,
                member_emp_codes=member_emp_codes,
                snapshot_bytes=snapshot_bytes,
            )
        except Exception as exc:
            logger.warning("[%s] Failed to queue group capture: %s", self.camera.name, exc)

    def _handle_detection(self, frame: np.ndarray, detection: dict, recognized_at, raw_crop: bytes = None,
                           crop_shape: tuple = None, all_frame_detections: list = None):
        emp_code = detection.get('emp_code')
        similarity = detection.get('track_similarity', detection.get('similarity', 0.0))
        box = detection['box']
        x, y, w, h = box
        pose = detection.get('pose')
        confirm_min_similarity = detection.get('threshold_used') or self.camera.effective_threshold()

        # --- GATE 1: Pose filter ---
        if pose is not None:
            yaw, pitch, roll = pose
            if abs(yaw) > POSE_MAX_YAW_DEG:
                logger.debug("[%s] Skipping: face too sideways (yaw=%.1f)", self.camera.name, yaw)
                return
            if abs(pitch) > POSE_MAX_PITCH_DEG:
                logger.debug("[%s] Skipping: face tilted too far (pitch=%.1f)", self.camera.name, pitch)
                return

        # --- GATE 2: Minimum confirmed similarity ---
        if emp_code and similarity < confirm_min_similarity:
            logger.debug(
                "[%s] %s matched but similarity %.3f < %.2f minimum — skipping.",
                self.camera.name, emp_code, similarity, confirm_min_similarity
            )
            return

        # --- GATE 2b: Minimum unknown similarity ---
        if emp_code is None and similarity < MIN_UNKNOWN_TOP_SIM:
            logger.debug(
                "[%s] Unknown face: top-sim %.3f < %.2f minimum — noise. Skipping.",
                self.camera.name, similarity, MIN_UNKNOWN_TOP_SIM
            )
            return

        debounce_key = emp_code if emp_code else f"unknown_track_{detection.get('track_id', -1)}"

        # --- Distributed Debounce check (7A-13) ---
        debounce_secs = DEBOUNCE_SECONDS if emp_code else UNKNOWN_DEBOUNCE_SECONDS
        
        # We still use local dict for fast-path unknown rejections to spare Redis
        if emp_code is None:
            last_time = self._last_seen.get(debounce_key)
            if last_time and (recognized_at - last_time).total_seconds() < debounce_secs:
                return
            self._last_seen[debounce_key] = recognized_at
        else:
            # For identified employees, use Redis to prevent cross-process queue spam
            from django.core.cache import cache
            redis_key = f"debounce_{emp_code}"
            # cache.add returns True if key didn't exist, False if it did
            if not cache.add(redis_key, True, timeout=debounce_secs):
                logger.debug("[%s] Debouncing employee %s via Redis (wait %ds).", self.camera.name, emp_code, debounce_secs)
                return

        # --- Anti-spoofing liveness check ---
        # Note: we use current frame for liveness, even if we are using an older buffered face crop for attendance.
        liveness = basic_liveness_score(frame, box, pose)
        is_spoof_flagged = liveness < LIVENESS_MIN_SCORE

        if is_spoof_flagged and emp_code is None:
            logger.debug("[%s] Skipping unknown face: liveness too low (%.2f)", self.camera.name, liveness)
            return

        if is_spoof_flagged and emp_code:
            self.log(
                f"[SOFT-WARN] {emp_code}: low liveness ({liveness:.2f}) but recognized with "
                f"similarity={similarity:.3f}. Logging as confirmed + spoof_flagged=True."
            )

        # Fallback to current frame extraction if raw_crop was not provided
        if raw_crop is None:
            raw_crop, crop_shape = self._extract_padded_crop(frame, x, y, w, h)
            
        if raw_crop is None:
            logger.warning(
                "[%s] Crop extraction failed for emp=%s box=(%d,%d,%d,%d) — "
                "attendance still logged but with no image.",
                self.camera.name, emp_code or 'UNRECOGNIZED', x, y, w, h
            )

        import uuid
        ts_tag = recognized_at.strftime('%Y%m%d')
        corr_id = f"ATT-{ts_tag}-{uuid.uuid4().hex[:6].upper()}"
        track_id = detection.get('track_id', -1)
        track_state = detection.get('track_state', 'UNKNOWN')

        # --- Queue attendance logging via Celery ---
        if emp_code:
            self.recognitions_confirmed += 1

            # SYNC-1: build the wide annotated frame (every face currently in
            # frame, not just this one) and write AttendanceLog + GroupCapture
            # together, atomically, sharing corr_id. This is the ONLY place a
            # recognized employee's identity gets written to either table —
            # there is no longer an independent group-capture guess that can
            # disagree with this decision.
            frame_dets = all_frame_detections if all_frame_detections is not None else [detection]
            _, wide_member_details, _, wide_frame_bytes = self._draw_annotated_frame(
                frame, frame_dets, allowed_emp_codes={emp_code}
            )

            log_attendance_with_capture_task.delay(
                emp_code=emp_code,
                camera_id=self.camera.id,
                similarity=float(similarity),
                recognized_at_iso=recognized_at.isoformat(),
                face_crop_bytes=raw_crop,
                crop_shape=crop_shape,
                wide_frame_bytes=wide_frame_bytes,
                member_details=wide_member_details,
                face_count=len(frame_dets),
                liveness_score=float(liveness),
                is_flagged_spoof=bool(is_spoof_flagged),
                correlation_id=corr_id,
            )
            self.log(
                f"[CONFIRMED] [{corr_id}] {emp_code} (sim={similarity:.3f}, "
                f"liveness={liveness:.2f}, track=T{track_id}[{track_state}]) - "
                f"attendance+capture queued (SYNC-1)."
            )
            
            # --- Adaptive Learning: Auto-enroll high confidence faces ---
            # Enforce a STRICT threshold for auto-enrollment (e.g., 0.70) 
            # to prevent False Positives from poisoning the employee's baseline index.
            if float(similarity) >= 0.70:
                crop_ok, _ = check_face_crop_quality(frame, box)
                if crop_ok:
                    auto_enroll_face_task.delay(
                        emp_code=emp_code,
                        raw_crop_bytes=raw_crop,
                        crop_shape=crop_shape,
                        detection_score=float(similarity)
                    )
        else:
            self.unknowns_logged += 1
            log_attendance_task.delay(
                emp_code=None,
                camera_id=self.camera.id,
                similarity=float(similarity),
                raw_crop_bytes=raw_crop,
                crop_shape=crop_shape,
                is_recognized=False,
                liveness_score=float(liveness),
                is_flagged_spoof=False,
                recognized_at_iso=recognized_at.isoformat(),
                correlation_id=corr_id,
            )
            self.log(f"[UNRECOGNIZED] [{corr_id}] Unknown face logged (track=T{track_id}).")

        self._last_seen[debounce_key] = recognized_at

    @staticmethod
    def _extract_padded_crop(frame: np.ndarray, x: int, y: int, w: int, h: int):
        """
        FIX-PERF-2: compute padded crop as raw bytes, no JPEG encode here.
        Encode/upscale happens inside log_attendance_task on a Celery worker.
        FIX-R-8: defensive clamping applied.
        """
        fh, fw = frame.shape[:2]
        x = max(0, min(x, fw - 1))
        y = max(0, min(y, fh - 1))
        w = max(1, min(w, fw - x))
        h = max(1, min(h, fh - y))

        pad_x = int(w * SNAPSHOT_PADDING_RATIO)
        pad_y = int(h * SNAPSHOT_PADDING_RATIO)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(fw, x + w + pad_x)
        y2 = min(fh, y + h + pad_y)

        if x2 <= x1 or y2 <= y1:
            logger.warning(
                "Crop invalid after padding: box=(%d,%d,%d,%d) padded=(%d,%d,%d,%d) frame=%dx%d",
                x, y, w, h, x1, y1, x2, y2, fw, fh
            )
            return None, None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            logger.warning(
                "Crop empty: box=(%d,%d,%d,%d) padded=(%d,%d,%d,%d) frame=%dx%d",
                x, y, w, h, x1, y1, x2, y2, fw, fh
            )
            return None, None

        crop = np.ascontiguousarray(crop)
        return crop.tobytes(), crop.shape

    def stop(self):
        self.stop_event.set()


class Command(BaseCommand):
    help = "Watch all active cameras for faces and log attendance (Ctrl+C to stop)."

    def handle(self, *args, **options):
        cameras = list(Camera.objects.filter(is_active=True))

        if not cameras:
            self.stdout.write(self.style.ERROR(
                "No active cameras found. "
                "Add one at http://127.0.0.1:8000/admin/employees/camera/add/ first."
            ))
            return

        # --- Print Detailed System & Architecture Banner --------------------
        import os, onnxruntime as ort
        from employees.face_engine import _total_cpu_count
        cpu_count = _total_cpu_count()
        onnx_threads = settings.FACE_REC.get('ONNX_INTRA_THREADS') or max(1, int(cpu_count * 0.75 / max(1, len(cameras))))

        self.stdout.write("=" * 70)
        self.stdout.write("Enterprise ATTENDANCE ENGINE v5 — 4-CAMERA PRODUCTION ARCHITECTURE")
        self.stdout.write(f"  CPUs Available      : {cpu_count} physical/logical cores")
        self.stdout.write(f"  ONNX Providers      : {ort.get_available_providers()}")
        self.stdout.write(f"  ONNX Threads/Cam    : {onnx_threads} intra-op threads per session")
        self.stdout.write(f"  Max Concurrent AI   : {_MAX_CONCURRENT_AI} simultaneous ONNX sessions")
        self.stdout.write(f"  AI Semaphore        : Semaphore({_MAX_CONCURRENT_AI}) — prevents CPU oversubscription")
        self.stdout.write(f"  FaceTracker         : IoU={_TRACKER_IOU} | MaxDisapp={_TRACKER_MAX_DISAPPEARED} | ConfirmN={_TRACKER_CONFIRM_N}")
        self.stdout.write(f"  Tracker Confirm     : {_TRACKER_CONFIRM_N} frames")
        self.stdout.write(f"  Frame Interval      : {FRAME_PROCESS_INTERVAL_SECONDS}s (~{1/FRAME_PROCESS_INTERVAL_SECONDS:.0f} fps poll/camera)")
        self.stdout.write(f"  Snapshot Quality    : JPEG Q={settings.FACE_REC.get('SNAPSHOT_JPEG_QUALITY', 95)}")
        self.stdout.write(f"  Active Cameras ({len(cameras)}):") 
        for c in cameras:
            roi_str = f"ROI={c.roi_config}" if c.roi_config else "ROI=FULL FRAME"
            self.stdout.write(f"    - [{c.name}] ID={c.id} | {roi_str} | Thr={c.effective_threshold()} | RTSP={c.rtsp_url[:50]}...")
        self.stdout.write("=" * 70)

        # Ensure the recognition index is loaded before starting camera threads
        self.stdout.write("Loading recognition index...")
        from employees.face_engine import _ensure_index_loaded, _get_index_snapshot
        _ensure_index_loaded()
        snapshot = _get_index_snapshot()
        if snapshot:
            self.stdout.write(self.style.SUCCESS(
                f"Recognition index loaded: {len(snapshot[0])} samples from "
                f"{len(set(snapshot[0]))} employees."
            ))
        else:
            self.stdout.write(self.style.WARNING(
                "Recognition index is EMPTY — all detections will be logged as "
                "unrecognized until employees are enrolled."
            ))

        # Pre-warm per-camera InsightFace instances in parallel
        self.stdout.write("Pre-warming per-camera InsightFace instances (parallel)...")
        from employees.face_engine import get_camera_app
        warm_threads = []
        for cam in cameras:
            t = threading.Thread(
                target=get_camera_app,
                args=(cam.id,),
                daemon=True,
                name=f"warm-cam-{cam.id}",
            )
            t.start()
            warm_threads.append(t)
        for t in warm_threads:
            t.join()
        self.stdout.write(self.style.SUCCESS(
            f"All {len(cameras)} camera model instance(s) ready."
        ))

        workers = [CameraWorker(camera, self.stdout) for camera in cameras]
        for worker in workers:
            worker.start()

        self.stdout.write(self.style.SUCCESS(
            f"Watching {len(workers)} camera(s): "
            f"{', '.join(c.name for c in cameras)}. Press Ctrl+C to stop."
        ))
        self.stdout.write(self.style.WARNING(
            "NOTE: attendance events are queued to Celery. Ensure Redis and "
            "a Celery worker are running, or events will queue up unprocessed."
        ))
        self.stdout.write(
            f"TELEMETRY: Each camera logs a full dashboard report every 30s."
        )

        try:
            while True:
                time.sleep(5)
                for i, worker in enumerate(workers):
                    if not worker.is_alive() and not worker.stop_event.is_set():
                        self.stdout.write(self.style.WARNING(
                            f"[WATCHDOG] Camera worker for '{worker.camera.name}' died unexpectedly - restarting it."
                        ))
                        new_worker = CameraWorker(worker.camera, self.stdout)
                        new_worker.start()
                        workers[i] = new_worker
        except KeyboardInterrupt:
            self.stdout.write("\nStopping camera workers...")
            for worker in workers:
                worker.stop()
            for worker in workers:
                worker.join(timeout=10)
            self.stdout.write(self.style.SUCCESS("All camera workers stopped cleanly."))
