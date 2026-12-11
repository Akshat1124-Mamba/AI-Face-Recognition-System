"""
tasks.py
--------
Celery background tasks for the Enterprise Face Recognition Attendance System.

CHANGES in this version vs Phase 2:
  - log_attendance_task: accepts recognized_at_iso (ISO timestamp string) for
    the actual recognition time, eliminating clock drift from Celery queue lag.
  - log_attendance_task: accepts liveness_score and is_flagged_spoof fields.
  - log_attendance_task: snapshot_bytes size is validated before Redis enqueue
    to prevent memory exhaustion from very large images.
  - log_attendance_task: direction logic improved — uses recognized_at (not
    timestamp) for the "last log today" query so queue-delayed events
    are handled correctly.
  - retrain_recognizer_task: rebuilds index only for active employees/samples.
  - Added cleanup_old_snapshots_task: scheduled cleanup of old snapshot images.
  - Added save_group_capture_task (2026-08-04): this task was being called by
    watch_cameras.py via .delay() but was never actually defined in this file,
    so Celery discarded every group-capture message with
    "Received unregistered task of type 'employees.tasks.save_group_capture_task'".
    Implemented to match the GroupCapture model exactly, using the same
    snapshot write-verify + raw-write self-heal pattern as log_attendance_task.
  - debug_env_task: fixed 'Object of type WindowsPath is not JSON serializable'
    by returning str(MEDIA_ROOT) instead of the raw pathlib.Path object.
  - FIX (2026-08-04, second pass): the previous edit RENAMED the single
    MAX_SNAPSHOT_BYTES constant to MAX_GROUP_SNAPSHOT_BYTES instead of
    keeping both. That deleted MAX_SNAPSHOT_BYTES entirely, which
    log_attendance_task and save_group_capture_task still referenced —
    causing a NameError on every single task run (both attendance logging
    AND group captures were completely broken as a result, not just the
    500KB-vs-2MB sizing issue). Both constants now coexist:
      - MAX_SNAPSHOT_BYTES (500 KB)       -> used only by log_attendance_task
      - MAX_GROUP_SNAPSHOT_BYTES (2 MB)   -> used only by save_group_capture_task
    Double-check after deploying that no other reference to either name was
    missed anywhere else in this file.
"""
import logging
import os
from datetime import datetime

import cv2
import numpy as np
from celery import shared_task
from django.core.files.base import ContentFile
from django.db import transaction
from django.utils import timezone

logger = logging.getLogger('employees.tasks')

# Maximum snapshot sizes to pass through Redis — prevents memory exhaustion.
# Snapshots larger than the relevant limit are discarded (the row is still created).
#
# TWO separate constants are required — do not merge/rename either of these
# again without keeping both names intact, since both are referenced in
# different task functions below.
MAX_SNAPSHOT_BYTES = 3 * 1024 * 1024        # 3 MB   — single-face crop (log_attendance_task)
MAX_GROUP_SNAPSHOT_BYTES = 3 * 1024 * 1024   # 3 MB   — full annotated multi-face frame (save_group_capture_task)


SNAPSHOT_UPSCALE_MAX_DIM = 640


def _get_snapshot_jpeg_quality() -> int:
    """Read JPEG quality from settings at call time (allows hot reload without restarting)."""
    try:
        from django.conf import settings as dj_settings
        return int(dj_settings.FACE_REC.get('SNAPSHOT_JPEG_QUALITY', 95))
    except Exception:
        return 95


def _encode_raw_crop(raw_crop_bytes, crop_shape):
    """
    Reconstruct the raw BGR crop sent from watch_cameras.py (crop.tobytes() +
    crop.shape) and encode it to JPEG here, on the Celery worker thread.
    Returns encoded JPEG bytes, or None on any failure.
    """
    if not raw_crop_bytes or not crop_shape:
        return None
    try:
        arr = np.frombuffer(raw_crop_bytes, dtype=np.uint8)
        crop = arr.reshape(crop_shape)
    except Exception as exc:
        logger.warning("Failed to reconstruct raw crop (shape=%s): %s", crop_shape, exc)
        return None

    try:
        h, w = crop.shape[:2]
        longest = max(h, w)

        # Apply a subtle unsharp mask sharpening filter to clarify small face details
        blurred = cv2.GaussianBlur(crop, (0, 0), 2.0)
        crop = cv2.addWeighted(crop, 1.3, blurred, -0.3, 0)

        if 0 < longest < SNAPSHOT_UPSCALE_MAX_DIM:
            scale = SNAPSHOT_UPSCALE_MAX_DIM / float(longest)
            scale = min(scale, 2.0)  # Capped at 2.0x upscale to prevent heavy pixelation
            crop = cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

        jpeg_q = _get_snapshot_jpeg_quality()
        ok, buf = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
        if not ok:
            logger.warning("cv2.imencode failed for crop shape=%s", crop_shape)
            return None
        return buf.tobytes()
    except Exception as exc:
        logger.warning("Failed to encode raw crop (shape=%s): %s", crop_shape, exc)
        return None


@shared_task(bind=True, max_retries=3, default_retry_delay=5)
def log_attendance_task(
    self,
    emp_code,
    camera_id,
    similarity,
    raw_crop_bytes=None,
    crop_shape=None,
    snapshot_bytes=None,
    is_recognized=True,
    liveness_score=None,
    is_flagged_spoof=False,
    recognized_at_iso=None,
    correlation_id=None,
):
    """
    Write one AttendanceLog row (and its snapshot) to the database.

    Called from watch_cameras.py via .delay() so a slow disk or DB write
    never blocks the recognition loop.

    correlation_id: optional trace ID (ATT-YYYYMMDD-XXXX) generated by
        watch_cameras at detection time so the same event can be tracked
        across camera log, Celery worker log, and the DB row.
    recognized_at_iso: ISO-format string of the actual recognition time.
        If omitted, falls back to DB write time (now).

    IN/OUT direction is decided here under select_for_update() -- atomic across
    cameras. Two cameras seeing the same employee within the same second cannot
    both log 'IN'. (Same logic as Phase 2, preserved.)
    """
    from employees.models import AttendanceLog, Camera, Employee

    # Resolve actual image bytes to save: prefer the new raw-crop path (what
    # watch_cameras.py actually sends), falling back to a pre-encoded
    # snapshot_bytes if that's what was passed instead.
    if raw_crop_bytes is not None:
        snapshot_bytes = _encode_raw_crop(raw_crop_bytes, crop_shape)

    # Parse actual recognition time
    recognized_at = None
    if recognized_at_iso:
        try:
            dt = datetime.fromisoformat(recognized_at_iso)
            tz = timezone.get_current_timezone()
            if timezone.is_naive(dt):
                recognized_at = timezone.make_aware(dt, tz)
            else:
                recognized_at = timezone.localtime(dt, tz)
        except (ValueError, TypeError):
            recognized_at = None

    try:
        with transaction.atomic():
            employee = None
            if emp_code:
                # Lock employee first for strict serialization (P0-2)
                employee = Employee.objects.select_for_update().filter(emp_code=emp_code).first()

            if correlation_id:
                from employees.models import AttendanceLog
                existing = AttendanceLog.objects.filter(correlation_id=correlation_id).first()
                if existing:
                    logger.info("Idempotent skip: AttendanceLog with correlation_id=%s already exists.", correlation_id)
                    return existing.id

            camera = Camera.objects.get(id=camera_id) if camera_id else None

            # --- Direction logic -------------------------------------------
            direction = None
            if employee:
                log_date = (recognized_at or timezone.now()).date()
                last_log = (
                    AttendanceLog.objects
                    .select_for_update()
                    .filter(employee=employee, recognized_at__date=log_date)
                    .order_by('-recognized_at')
                    .first()
                )
                if last_log is None:
                    last_log = (
                        AttendanceLog.objects
                        .select_for_update()
                        .filter(employee=employee, timestamp__date=log_date, recognized_at__isnull=True)
                        .order_by('-timestamp')
                        .first()
                    )

                camera_direction = camera.direction if camera else None
                if camera_direction in (AttendanceLog.IN, AttendanceLog.OUT):
                    direction = camera_direction
                else:
                    direction = (
                        AttendanceLog.OUT
                        if (last_log and last_log.direction == AttendanceLog.IN)
                        else AttendanceLog.IN
                    )

                if camera_direction not in (AttendanceLog.IN, AttendanceLog.OUT):
                    from django.conf import settings
                    cooldown_seconds = getattr(settings, 'FACE_REC', {}).get('CROSS_CAMERA_COOLDOWN_SECONDS', 60)

                    if last_log is not None:
                        last_event_time = last_log.recognized_at or last_log.timestamp
                        reference_time = recognized_at or timezone.now()
                        gap = (reference_time - last_event_time).total_seconds()
                        if 0 <= gap < cooldown_seconds and last_log.camera_id != camera_id:
                            logger.info(
                                "Cross-camera duplicate suppressed: emp=%s already logged by "
                                "camera=%s %.1fs ago (direction=%s); camera=%s skipped "
                                "(cooldown=%ds).",
                                emp_code, last_log.camera_id, gap, last_log.direction,
                                camera_id, cooldown_seconds,
                            )
                            return last_log.id

            log_entry = AttendanceLog(
                employee=employee,
                camera=camera,
                direction=direction,
                recognized_at=recognized_at,
                confidence_score=similarity,
                is_recognized=is_recognized,
                liveness_score=liveness_score,
                is_flagged_spoof=is_flagged_spoof,
                correlation_id=correlation_id,
                # FIX: see identical comment in log_attendance_with_capture_task — the
                # AttendanceLog.save() override the backfill command's docstring refers to
                # does not exist, so this was never actually being set on new rows.
                emp_code=employee.emp_code if employee else None,
                emp_name=employee.name if employee else None,
            )

            if snapshot_bytes:
                if isinstance(snapshot_bytes, str):
                    import base64
                    try:
                        if snapshot_bytes.startswith('data:image'):
                            snapshot_bytes = base64.b64decode(snapshot_bytes.split(',', 1)[1])
                        else:
                            snapshot_bytes = base64.b64decode(snapshot_bytes)
                    except Exception:
                        try:
                            snapshot_bytes = snapshot_bytes.encode('latin1')
                        except Exception:
                            snapshot_bytes = None
                elif isinstance(snapshot_bytes, dict) and '$bytes' in snapshot_bytes:
                    import base64
                    try:
                        snapshot_bytes = base64.b64decode(snapshot_bytes['$bytes'])
                    except Exception:
                        snapshot_bytes = None

            if snapshot_bytes and len(snapshot_bytes) <= MAX_SNAPSHOT_BYTES:
                try:
                    prefix = emp_code if emp_code else 'unrecognized'
                    ts = (recognized_at or timezone.now()).strftime('%Y%m%d_%H%M%S')
                    file_name = f"{prefix}_{ts}.jpg"
                    log_entry.snapshot_image.save(file_name, ContentFile(snapshot_bytes), save=False)

                    try:
                        saved_path = log_entry.snapshot_image.path
                    except Exception:
                        saved_path = None

                    if saved_path and not os.path.exists(saved_path):
                        logger.warning(
                            "Snapshot write verification FAILED for emp=%s — "
                            "storage.save() reported success but file is missing "
                            "at %s. Retrying with raw write.",
                            emp_code, saved_path,
                        )
                        try:
                            os.makedirs(os.path.dirname(saved_path), exist_ok=True)
                            with open(saved_path, 'wb') as fh:
                                fh.write(snapshot_bytes)
                                fh.flush()
                                os.fsync(fh.fileno())
                            if os.path.exists(saved_path):
                                logger.info(
                                    "Snapshot retry write succeeded for emp=%s at %s.",
                                    emp_code, saved_path,
                                )
                            else:
                                logger.error(
                                    "Snapshot retry write STILL missing for emp=%s at %s "
                                    "— filesystem/driver issue likely, not an application bug.",
                                    emp_code, saved_path,
                                )
                        except Exception as write_exc:
                            logger.error(
                                "Snapshot retry write raised an exception for emp=%s at %s: %s",
                                emp_code, saved_path, write_exc,
                            )
                except Exception as file_exc:
                    logger.error("Disk I/O exception while saving snapshot for emp=%s: %s", emp_code, file_exc)
            elif snapshot_bytes and len(snapshot_bytes) > MAX_SNAPSHOT_BYTES:
                logger.warning(
                    "Snapshot for emp=%s exceeds size limit (%d bytes) — discarding image, keeping log.",
                    emp_code, len(snapshot_bytes)
                )

            log_entry.save()

        cam_name = ''
        try:
            cam_name = Camera.objects.get(id=camera_id).name if camera_id else ''
        except Exception:
            pass

        cid_tag = f" [{correlation_id}]" if correlation_id else ""
        logger.info(
            "Attendance logged%s: emp=%s cam=%s(%s) dir=%s sim=%.3f at=%s spoof=%s",
            cid_tag, emp_code,
            cam_name or '?', camera_id,
            direction, similarity,
            recognized_at.isoformat() if recognized_at else 'N/A',
            is_flagged_spoof,
        )
        return log_entry.id

    except Exception as exc:
        logger.exception("Failed to log attendance for emp=%s: %s", emp_code, exc)
        raise self.retry(exc=exc)


@shared_task(bind=True, max_retries=3, default_retry_delay=5)
def save_group_capture_task(
    self,
    captured_at_iso,
    camera_id,
    face_count,
    recognized_count,
    member_details,
    member_emp_codes,
    snapshot_bytes,
):
    """
    Write one GroupCapture row (and its annotated group photo) to the database.
    Uses MAX_GROUP_SNAPSHOT_BYTES (2 MB), not MAX_SNAPSHOT_BYTES, because full
    annotated multi-face frames run much larger than single-face crops.
    """
    from employees.models import Camera, Employee, GroupCapture

    captured_at = timezone.now()
    if captured_at_iso:
        try:
            dt = datetime.fromisoformat(captured_at_iso)
            tz = timezone.get_current_timezone()
            captured_at = timezone.make_aware(dt, tz) if timezone.is_naive(dt) else timezone.localtime(dt, tz)
        except (ValueError, TypeError):
            captured_at = timezone.now()

    try:
        camera = Camera.objects.filter(id=camera_id).first() if camera_id else None

        capture = GroupCapture(
            captured_at=captured_at,
            camera=camera,
            face_count=face_count or 0,
            recognized_count=recognized_count or 0,
            member_details=member_details or [],
        )

        if snapshot_bytes and len(snapshot_bytes) <= MAX_GROUP_SNAPSHOT_BYTES:
            ts = captured_at.strftime('%Y%m%d_%H%M%S')
            file_name = f"group_{ts}_{camera_id}.jpg"
            capture.snapshot_image.save(file_name, ContentFile(snapshot_bytes), save=False)

            try:
                saved_path = capture.snapshot_image.path
            except Exception:
                saved_path = None

            if saved_path and not os.path.exists(saved_path):
                logger.warning(
                    "Group capture snapshot write verification FAILED — "
                    "storage.save() reported success but file is missing at %s. "
                    "Retrying with raw write.",
                    saved_path,
                )
                try:
                    os.makedirs(os.path.dirname(saved_path), exist_ok=True)
                    with open(saved_path, 'wb') as fh:
                        fh.write(snapshot_bytes)
                        fh.flush()
                        os.fsync(fh.fileno())
                    if os.path.exists(saved_path):
                        logger.info("Group capture retry write succeeded at %s.", saved_path)
                    else:
                        logger.error(
                            "Group capture retry write STILL missing at %s "
                            "— filesystem/driver issue likely, not an application bug.",
                            saved_path,
                        )
                except Exception as write_exc:
                    logger.error(
                        "Group capture retry write raised an exception at %s: %s",
                        saved_path, write_exc,
                    )
        elif snapshot_bytes and len(snapshot_bytes) > MAX_GROUP_SNAPSHOT_BYTES:
            logger.warning(
                "Group capture snapshot exceeds size limit (%d bytes) — discarding image, keeping row.",
                len(snapshot_bytes)
            )

        capture.save()

        if member_emp_codes:
            employees = Employee.objects.filter(emp_code__in=member_emp_codes)
            capture.members.set(employees)

        logger.info(
            "Group capture saved: id=%d camera=%s faces=%d recognized=%d",
            capture.id, camera_id, face_count, recognized_count,
        )
        return capture.id

    except Exception as exc:
        logger.exception("Failed to save group capture for camera=%s: %s", camera_id, exc)
        raise self.retry(exc=exc)


def _save_image_field_verified(field, file_name: str, image_bytes: bytes, context: str) -> None:
    """
    Shared write-then-verify-then-raw-retry pattern (SYNC-1 helper).
    Used by log_attendance_with_capture_task so the combined write gets the
    same self-healing behavior log_attendance_task / save_group_capture_task
    already have, without duplicating the block a third time.
    """
    try:
        field.save(file_name, ContentFile(image_bytes), save=False)
        try:
            saved_path = field.path
        except Exception:
            saved_path = None

        if saved_path and not os.path.exists(saved_path):
            logger.warning(
                "%s snapshot write verification FAILED — storage.save() reported "
                "success but file is missing at %s. Retrying with raw write.",
                context, saved_path,
            )
            try:
                os.makedirs(os.path.dirname(saved_path), exist_ok=True)
                with open(saved_path, 'wb') as fh:
                    fh.write(image_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
                if os.path.exists(saved_path):
                    logger.info("%s retry write succeeded at %s.", context, saved_path)
                else:
                    logger.error(
                        "%s retry write STILL missing at %s — filesystem/driver issue likely.",
                        context, saved_path,
                    )
            except Exception as write_exc:
                logger.error("%s retry write raised an exception at %s: %s", context, saved_path, write_exc)
    except Exception as exc:
        logger.error("Disk I/O exception while saving %s snapshot: %s", context, exc)


@shared_task(bind=True, max_retries=3, default_retry_delay=5)
def log_attendance_with_capture_task(
    self,
    emp_code,
    camera_id,
    similarity,
    recognized_at_iso,
    face_crop_bytes=None,
    crop_shape=None,
    wide_frame_bytes=None,
    member_details=None,
    face_count=0,
    liveness_score=None,
    is_flagged_spoof=False,
    correlation_id=None,
):
    """
    SYNC-1: The single write path for a RECOGNIZED employee event.

    Writes exactly one AttendanceLog row and exactly one GroupCapture row,
    in the same DB transaction, sharing the same correlation_id, with the
    AttendanceLog FK-linked to the GroupCapture it was written with.

    This replaces the old pattern of watch_cameras.py calling
    log_attendance_task and (independently, on a different cadence, with its
    own separately-recomputed identity decision) save_group_capture_task /
    _maybe_save_group_capture for the recognized case. Because both rows now
    come from one function call and one transaction, an AttendanceLog row
    with is_recognized=True is GUARANTEED to have a matching GroupCapture —
    there is no second code path left that could disagree with this one.

    Unrecognized (emp_code=None) events still go through the plain
    log_attendance_task — there is no identity to keep in sync for those.
    """
    from employees.models import AttendanceLog, Camera, Employee, GroupCapture

    recognized_at = None
    if recognized_at_iso:
        try:
            dt = datetime.fromisoformat(recognized_at_iso)
            tz = timezone.get_current_timezone()
            recognized_at = timezone.make_aware(dt, tz) if timezone.is_naive(dt) else timezone.localtime(dt, tz)
        except (ValueError, TypeError):
            recognized_at = None
    recognized_at = recognized_at or timezone.now()

    try:
        with transaction.atomic():
            employee = None
            if emp_code:
                # Lock employee first for strict serialization (P0-2)
                employee = Employee.objects.select_for_update().filter(emp_code=emp_code).first()

            if correlation_id:
                from employees.models import AttendanceLog
                existing = AttendanceLog.objects.filter(correlation_id=correlation_id).first()
                if existing:
                    logger.info("Idempotent skip: AttendanceLog+Capture with correlation_id=%s already exists.", correlation_id)
                    return existing.id, existing.group_capture_id if existing.group_capture else None

            camera = Camera.objects.filter(id=camera_id).first() if camera_id else None

            # --- GroupCapture (wide frame, all faces in it) ------------------
            capture = GroupCapture(
                captured_at=recognized_at,
                camera=camera,
                face_count=face_count or (1 if emp_code else 0),
                recognized_count=1 if emp_code else 0,
                member_details=member_details or [],
                correlation_id=correlation_id,
                is_attendance_linked=True,
            )
            if wide_frame_bytes and len(wide_frame_bytes) <= MAX_GROUP_SNAPSHOT_BYTES:
                ts = recognized_at.strftime('%Y%m%d_%H%M%S')
                _save_image_field_verified(
                    capture.snapshot_image, f"group_{ts}_{camera_id}_{correlation_id}.jpg",
                    wide_frame_bytes, "Group capture (SYNC-1)",
                )
            elif wide_frame_bytes:
                logger.warning(
                    "SYNC-1 group capture snapshot exceeds size limit (%d bytes) — "
                    "discarding image, keeping row.", len(wide_frame_bytes)
                )
            capture.save()
            if employee:
                capture.members.add(employee)

            # --- Direction logic (IN/OUT) — identical to log_attendance_task ---
            direction = None
            log_date = recognized_at.date()
            last_log = (
                AttendanceLog.objects
                .select_for_update()
                .filter(employee=employee, recognized_at__date=log_date)
                .order_by('-recognized_at')
                .first()
            )
            camera_direction = camera.direction if camera else None
            if camera_direction in (AttendanceLog.IN, AttendanceLog.OUT):
                direction = camera_direction
            else:
                direction = (
                    AttendanceLog.OUT
                    if (last_log and last_log.direction == AttendanceLog.IN)
                    else AttendanceLog.IN
                )

            # --- AttendanceLog (tight face crop, FK'd to the capture above) ---
            log_entry = AttendanceLog(
                employee=employee,
                camera=camera,
                direction=direction,
                recognized_at=recognized_at,
                confidence_score=similarity,
                is_recognized=True,
                liveness_score=liveness_score,
                is_flagged_spoof=is_flagged_spoof,
                correlation_id=correlation_id,
                group_capture=capture,
                # FIX (found while building SYNC-1's tests): backfill_attendance_emp_fields.py's
                # docstring claims "new rows are populated automatically going forward (see
                # AttendanceLog.save())" but no such save() override exists anywhere in
                # models.py — every row written since migration 0006 has had emp_code/emp_name
                # silently NULL. Populated explicitly here since it's also required for
                # _recently_attendance_linked_codes()'s emp_code lookup to find anything.
                emp_code=employee.emp_code if employee else None,
                emp_name=employee.name if employee else None,
            )
            if face_crop_bytes is not None:
                snapshot_bytes = _encode_raw_crop(face_crop_bytes, crop_shape)
                if snapshot_bytes and len(snapshot_bytes) <= MAX_SNAPSHOT_BYTES:
                    ts = recognized_at.strftime('%Y%m%d_%H%M%S')
                    _save_image_field_verified(
                        log_entry.snapshot_image, f"{emp_code}_{ts}.jpg",
                        snapshot_bytes, "Attendance (SYNC-1)",
                    )
                elif snapshot_bytes:
                    logger.warning(
                        "SYNC-1 attendance snapshot for emp=%s exceeds size limit "
                        "(%d bytes) — discarding image, keeping log.", emp_code, len(snapshot_bytes)
                    )
            log_entry.save()

        logger.info(
            "SYNC-1: Attendance+Capture logged [%s]: emp=%s cam=%s dir=%s sim=%.3f "
            "attendance_id=%s capture_id=%s",
            correlation_id, emp_code, camera.name if camera else '?', direction, similarity,
            log_entry.id, capture.id,
        )
        return log_entry.id, capture.id

    except Exception as exc:
        logger.exception("SYNC-1: Failed to log attendance+capture for emp=%s: %s", emp_code, exc)
        raise self.retry(exc=exc)


@shared_task(bind=True, max_retries=2)
def retrain_recognizer_task(self):
    """Rebuild the face-matching index from all active enrolled samples."""
    import redis
    from django.conf import settings
    from redis.exceptions import LockError
    
    # Use existing Redis infrastructure for a robust lock (P1-1)
    try:
        redis_client = redis.from_url(settings.CELERY_BROKER_URL)
        lock = redis_client.lock("retrain_recognizer_lock", timeout=300, blocking_timeout=5)
        acquired = lock.acquire(blocking=False)
        if not acquired:
            logger.info("retrain_recognizer_task: Index rebuild already in progress. Skipping.")
            return False
            
        try:
            from employees.face_engine import train_recognizer
            result = train_recognizer()
            logger.info("retrain_recognizer_task: completed, success=%s", result)
            return result
        except Exception as exc:
            logger.exception("retrain_recognizer_task failed: %s", exc)
            raise self.retry(exc=exc)
        finally:
            try:
                lock.release()
            except LockError:
                # Lock expired naturally or owned by someone else, safe to ignore
                pass
    except redis.RedisError as e:
        logger.error(f"Redis connection error during lock acquisition: {e}")
        return False


@shared_task
def camera_heartbeat_task(camera_id: int, status: str, detail: str = ''):
    """Record camera health status."""
    from employees.models import Camera
    Camera.objects.filter(id=camera_id).update(
        last_heartbeat=timezone.now(),
        last_status=status,
        last_status_detail=detail[:500]
    )


@shared_task
def cleanup_old_snapshots_task(days_to_keep: int = 90):
    """Delete snapshot images older than `days_to_keep` days."""
    import os
    from django.utils import timezone as tz
    from datetime import timedelta
    from employees.models import AttendanceLog

    cutoff = tz.now() - timedelta(days=days_to_keep)
    old_logs = AttendanceLog.objects.filter(
        timestamp__lt=cutoff,
        snapshot_image__isnull=False,
    ).exclude(snapshot_image='')

    deleted_count = 0
    for log in old_logs.iterator(chunk_size=500):
        try:
            if log.snapshot_image and os.path.exists(log.snapshot_image.path):
                os.remove(log.snapshot_image.path)
            log.snapshot_image = ''
            log.save(update_fields=['snapshot_image'])
            deleted_count += 1
        except Exception as exc:
            logger.warning("Failed to delete snapshot for log #%d: %s", log.pk, exc)

    logger.info("cleanup_old_snapshots_task: deleted %d snapshot images older than %d days.",
                deleted_count, days_to_keep)
    return deleted_count


@shared_task
def debug_env_task():
    """One-off diagnostic task."""
    from django.conf import settings

    path = os.path.join(str(settings.MEDIA_ROOT), 'attendance_snapshots', '_debug_test.txt')
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write('hello from debug_env_task')
        write_result = f"wrote OK to {path}"
    except Exception as e:
        write_result = f"FAILED: {e}"

    return {
        'MEDIA_ROOT': str(settings.MEDIA_ROOT),
        'cwd': os.getcwd(),
        'settings_module': os.environ.get('DJANGO_SETTINGS_MODULE'),
        'test_write': write_result,
    }


@shared_task(bind=True, max_retries=2)
def auto_enroll_face_task(self, emp_code, raw_crop_bytes, crop_shape, detection_score):
    """
    Adaptive Face Learning (Continuous Auto-Enrollment).
    Saves high-confidence recognitions as new FaceSamples and prunes old ones
    to maintain a rolling window of recent appearances.
    """
    from employees.models import Employee, FaceSample
    from django.core.files.base import ContentFile
    from django.utils import timezone

    if not emp_code or not raw_crop_bytes:
        return

    try:
        with transaction.atomic():
            employee = Employee.objects.select_for_update().get(emp_code=emp_code)

            # Check how many recent auto-enrolled samples we've added today
            # to avoid flooding the DB if they stand in front of the camera.
            today = timezone.now().date()
            recent_count = FaceSample.objects.filter(
                employee=employee,
                created_at__date=today,
            ).count()

            if recent_count >= 2:
                # Already auto-enrolled enough times today
                return

            snapshot_bytes = _encode_raw_crop(raw_crop_bytes, crop_shape)
            if not snapshot_bytes:
                return

            # Create new sample (Quarantined)
            sample = FaceSample(
                employee=employee,
                is_active=False,  # P0 Hardening: Auto-enrolled samples must be explicitly approved to prevent gallery poisoning
                quality_score=detection_score,
                pose_yaw=0.0,
                pose_pitch=0.0,
            )
            filename = f"{emp_code}_auto_{timezone.now().strftime('%Y%m%d%H%M%S')}.jpg"
            sample.image.save(filename, ContentFile(snapshot_bytes), save=True)

            # Enforce max 15 samples per employee (including inactive quarantine samples to prevent bloat)
            all_samples = FaceSample.objects.filter(employee=employee).order_by('-created_at')
            if all_samples.count() > 15:
                # Keep the newest 15, archive the rest
                excess = all_samples[15:]
                for s in excess:
                    s.is_active = False
                    s.save(update_fields=['is_active'])

            logger.info("Auto-enrolled new QUARANTINED FaceSample for %s (score=%.2f). Requires admin approval.", emp_code, detection_score)

    except Employee.DoesNotExist:
        return
    except Exception as exc:
        logger.exception("Failed to auto-enroll face for %s", emp_code)

@shared_task
def auto_verify_reenrollments_task():
    """Runs the verify_reenrollments management command to flag still-failing employees."""
    from django.core.management import call_command
    call_command('verify_reenrollments')

@shared_task
def auto_verify_reenrollments_recent_task():
    """Runs the verify_reenrollments command frequently for newly enrolled employees."""
    from django.core.management import call_command
    call_command('verify_reenrollments', '--hours', 48)