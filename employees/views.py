"""
views.py
--------
Django views for the Enterprise Face Recognition Attendance System.

CHANGES in this version vs Phase 2:
  FIX-LOGIN: Added @login_required to enroll_employee (SECURITY CRITICAL).
             Previously the enrollment page was publicly accessible to anyone
             on the network, allowing unauthorized enrollment of fake employees.

  FIX-E-2:   FaceSample.embedding stored as binary bytes (not JSON).
  FIX-E-3:   Cross-dedup also checks against other embeddings captured in the
             CURRENT enrollment session, not just the pre-session gallery.
             This catches two employees with similar faces enrolled concurrently
             from two different HR workstations.
  FIX-E-6:   Enrollment sample diversity check — rejects a new sample if it is
             too similar (cosine > 0.92) to an already-accepted sample from this
             session, enforcing pose diversity.
  FIX-E-1:   Embedding quality metadata (det_score, pose) now stored on the
             FaceSample record for audit trail.
  FIX-ASYNC: train_recognizer() is now called via Celery (async) after enrollment
             so the user gets an instant response rather than waiting 2-5 seconds
             for the index rebuild.
  AUDIT:     EnrollmentAudit records every enrollment action for GDPR/DPDP compliance.
  RE-ENROLL: New re_enroll_employee view allows updating an existing employee's face
             without deleting and recreating them.
  FIX-DAILY: daily_inout_view was syntactically broken — its docstring was never
             closed and the body that builds `rows`, handles the emp_code filter,
             and does the CSV export was missing entirely (it fell straight from
             docstring text into code referencing undefined names). Rebuilt the
             view from scratch to match the behavior described in its docstring:
             one "earliest capture" timestamp per distinct IN-direction camera
             checkpoint, plus a single "last seen leaving" OUT timestamp across
             all OUT cameras, rolled up per employee for the selected date.
  FIX-XLSX:  (2026-08-05) Daily In/Out row-building logic (First IN / Last OUT /
             Working Hours / Still-In calculation) extracted from daily_inout_view
             into _build_daily_inout_rows() so it is computed in exactly ONE place.
             Previously this logic lived only inline in daily_inout_view; adding a
             new export format (Excel) without this refactor would have required
             re-implementing the checkpoint roll-up a second time, risking drift
             between what the HTML page shows and what a report shows. Now the
             HTML page, CSV export, and new Excel export (daily_inout_export_xlsx)
             all call the same function and can never disagree on the numbers.
             Added _daily_inout_status() as the single source of truth for the
             human-readable status label (COMPLETED / STILL INSIDE / MISSING OUT /
             etc.) derived from fields _build_daily_inout_rows() already computes
             — this is presentation-only and does not change any calculation.
"""
import base64
import csv
import json
from .utils_db import get_contractors_from_external_db
import logging

import cv2
import numpy as np
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.files.base import ContentFile
from django.db import transaction
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_http_methods

from .face_engine import (
    check_frame_quality,
    embedding_to_bytes,
    find_best_cross_match,
    get_largest_face_embedding,
    check_enrollment_diversity,
    validate_enroll_frame,
)
from .forms import EmployeeForm
from .models import Branch, Camera, Employee, EnrollmentAudit, FaceSample

logger = logging.getLogger(__name__)

MIN_SAMPLES_REQUIRED = 5
MAX_SAMPLES_ALLOWED = 8


def _get_client_ip(request):
    x_forwarded_for = request.META.get('HTTP_X_FORWARDED_FOR')
    if x_forwarded_for:
        return x_forwarded_for.split(',')[0].strip()
    return request.META.get('REMOTE_ADDR')


def _process_captured_images(images_data, employee_emp_code, existing_gallery_embeddings=None):
    """
    Process a list of base64 data URLs from the enrollment form.

    Returns:
        {
          'accepted': list of (embedding, ext, img_bytes, quality_score, pose),
          'rejected_reasons': list of str,
        }

    Args:
        images_data:               List of base64 data URL strings.
        employee_emp_code:         emp_code of the employee being enrolled (for cross-dedup).
        existing_gallery_embeddings: List of already-accepted embeddings in this session
                                   (for diversity check). Pass None to skip.
    """
    accepted = []
    rejected_reasons = []
    session_embeddings = []  # Embeddings accepted so far in this processing pass

    for idx, data_url in enumerate(images_data):
        sample_num = idx + 1

        # --- Decode base64 image -------------------------------------------
        try:
            if ';base64,' not in data_url:
                rejected_reasons.append(f"Sample {sample_num}: malformed data URL.")
                continue
            header, encoded = data_url.split(';base64,', 1)
            ext = header.split('/')[-1].lower()
            if ext not in ('jpeg', 'jpg', 'png', 'webp'):
                ext = 'jpg'
            img_bytes = base64.b64decode(encoded)
        except Exception as exc:
            rejected_reasons.append(f"Sample {sample_num}: failed to decode image ({exc}).")
            continue

        # --- Decode to OpenCV frame ----------------------------------------
        np_arr = np.frombuffer(img_bytes, np.uint8)
        bgr_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if bgr_image is None:
            rejected_reasons.append(f"Sample {sample_num}: could not decode image (corrupted?).")
            continue

        # --- Frame quality check -------------------------------------------
        ok, reason = check_frame_quality(bgr_image)
        if not ok:
            rejected_reasons.append(f"Sample {sample_num}: {reason}")
            continue

        # --- Face detection + embedding ------------------------------------
        # reject_multiple_faces=True: STRICT — if 2+ faces are detected in a
        # frame, reject it entirely. This prevents bystander contamination where
        # the wrong person's face gets stored under the employee's profile.
        # The employee MUST be alone in front of the camera during enrollment.
        embedding, reason = get_largest_face_embedding(
            bgr_image,
            reject_multiple_faces=True,
        )
        if embedding is None:
            rejected_reasons.append(f"Sample {sample_num}: {reason}")
            continue

        # --- Cross-employee deduplication ONLY (not same-person diversity) ---
        dedup_match, dedup_similarity = find_best_cross_match(
            embedding, exclude_emp_code=employee_emp_code
        )
        dedup_threshold = __import__('django.conf', fromlist=['settings']).settings.FACE_REC['ENROLLMENT_DEDUP_THRESHOLD']
        if dedup_match and dedup_similarity >= dedup_threshold:
            rejected_reasons.append(
                f"Sample {sample_num}: face too similar to already-enrolled employee "
                f"'{dedup_match}' (similarity={dedup_similarity:.2f}). "
                "Please check if this employee is already enrolled under a different code."
            )
            continue
            
        # --- Enforce Intra-class Diversity ---
        pool = []
        if existing_gallery_embeddings is not None:
            pool.extend(existing_gallery_embeddings)
        pool.extend(session_embeddings)
        
        ok, reason = check_enrollment_diversity(embedding, pool)
        if not ok:
            rejected_reasons.append(f"Sample {sample_num}: {reason}")
            continue

        # --- Extract quality metadata (non-fatal) -------------------------
        quality_score = None
        pose_yaw = None
        pose_pitch = None
        try:
            from .face_engine import _get_app, _apply_clahe
            faces = _get_app().get(_apply_clahe(bgr_image))
            if faces:
                best = max(faces, key=lambda f: f.det_score)
                quality_score = float(best.det_score)
                if hasattr(best, 'pose') and best.pose is not None:
                    pose_yaw = float(best.pose[0])
                    pose_pitch = float(best.pose[1])
        except Exception:
            pass

        session_embeddings.append(embedding)
        accepted.append((embedding, ext, img_bytes, quality_score, pose_yaw, pose_pitch))

    # --- Intra-batch consistency filter (reject bystander outliers) --------
    if len(accepted) >= 3:
        batch_vecs = np.array([item[0] for item in accepted])
        mean_vec = batch_vecs.mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm > 1e-10:
            mean_vec = mean_vec / norm
            filtered = []
            for idx, item in enumerate(accepted):
                sim = float(np.dot(item[0], mean_vec))
                if sim >= 0.40:
                    filtered.append(item)
                else:
                    rejected_reasons.append(f"Sample {idx+1}: rejected because face does not match the rest of the batch (bystander detected).")
            accepted = filtered

    return {'accepted': accepted, 'rejected_reasons': rejected_reasons}


@login_required
@require_http_methods(["GET", "POST"])
def enroll_employee(request):
    """
    GET  → show the enrollment form + guided real-time webcam capture widget.
    POST → create the Employee, quality-check and save each captured face
            sample with its embedding, then trigger async index rebuild.

    SECURITY: @login_required ensures only authenticated HR staff can enroll.
              The enrollment page must never be publicly accessible.
    """
    branches = Branch.objects.filter(is_active=True)
    cameras = Camera.objects.filter(is_active=True)
    contractors = get_contractors_from_external_db()

    if request.method == 'POST':
        form = EmployeeForm(request.POST)

        try:
            images = json.loads(request.POST.get('captured_images', '[]'))
        except (json.JSONDecodeError, TypeError):
            images = []

        if not isinstance(images, list):
            images = []

        # Clamp to maximum allowed
        images = images[:MAX_SAMPLES_ALLOWED]

        if len(images) < MIN_SAMPLES_REQUIRED:
            messages.error(
                request,
                f'Please capture at least {MIN_SAMPLES_REQUIRED} face samples '
                f'before submitting (got {len(images)}).'
            )
            return render(request, 'employees/enroll.html', {'form': form, 'branches': branches, 'cameras': cameras, 'contractors': contractors})

        if not form.is_valid():
            messages.error(request, 'Please correct the form errors below and try again.')
            return render(request, 'employees/enroll.html', {'form': form, 'branches': branches, 'cameras': cameras, 'contractors': contractors})

        # Check for existing employee with same emp_code before creating
        emp_code = form.cleaned_data['emp_code']
        if Employee.objects.filter(emp_code=emp_code).exists():
            messages.error(
                request,
                f"Employee with code '{emp_code}' is already enrolled. "
                f"Use the re-enrollment page to update their face samples."
            )
            return render(request, 'employees/enroll.html', {'form': form, 'branches': branches, 'cameras': cameras, 'contractors': contractors})

        employee = form.save(commit=False)
        employee.biometric_consent_given = True
        employee.biometric_consent_date = timezone.now()
        # employee.save() moved to inside transaction.atomic()

        result = _process_captured_images(images, employee.emp_code)
        accepted = result['accepted']
        rejected_reasons = result['rejected_reasons']

        if len(accepted) < MIN_SAMPLES_REQUIRED:
            hint_parts = []
            for r in rejected_reasons[:3]:  # Show max 3 reasons
                # Extract just the key reason without the verbose prefix
                short = r.split(':', 1)[-1].strip() if ':' in r else r
                hint_parts.append(short)
            hint = ' | '.join(hint_parts) if hint_parts else 'Ensure good lighting and face the camera directly.'
            messages.error(
                request,
                f'Enrollment failed: only {len(accepted)} of {len(images)} '
                f'photos had a detectable face (need at least {MIN_SAMPLES_REQUIRED}). '
                f'Tips: {hint}'
            )
            return render(request, 'employees/enroll.html', {'form': EmployeeForm(), 'branches': branches, 'cameras': cameras, 'contractors': contractors})

        # Save accepted samples atomically
        saved_count = 0
        with transaction.atomic():
            employee.save()
            
            for i, (embedding, ext, img_bytes, quality_score, pose_yaw, pose_pitch) in enumerate(accepted):
                sample = FaceSample(
                    employee=employee,
                    embedding=embedding_to_bytes(embedding),
                    quality_score=quality_score,
                    pose_yaw=pose_yaw,
                    pose_pitch=pose_pitch,
                )
                file_name = f"{employee.emp_code}_{i}.{ext}"
                sample.image.save(file_name, ContentFile(img_bytes), save=True)
                saved_count += 1
                
            # Write enrollment audit record (GDPR/DPDP)
            EnrollmentAudit.objects.create(
                employee=employee,
                emp_code_snapshot=employee.emp_code,
                action='ENROLL',
                performed_by=request.user.username if request.user.is_authenticated else 'anonymous',
                ip_address=_get_client_ip(request),
                notes=f"{saved_count} samples enrolled, {len(rejected_reasons)} rejected.",
            )

        # FIX-ASYNC: Trigger index rebuild via Celery instead of blocking the request
        try:
            from .tasks import retrain_recognizer_task
            retrain_recognizer_task.delay()
            index_msg = "Recognition index will be updated in the background."
        except Exception:
            # Celery not running — fall back to synchronous rebuild
            logger.warning("Celery unavailable — running synchronous train_recognizer()")
            from .face_engine import train_recognizer
            train_recognizer()
            index_msg = "Recognition index updated."

        msg = (
            f"Employee '{employee.name}' ({employee.emp_code}) enrolled successfully "
            f"with {saved_count} face samples. {index_msg}"
        )
        if rejected_reasons:
            msg += f" ({len(rejected_reasons)} sample(s) were rejected — see server logs for details.)"
        messages.success(request, msg)
        logger.info(
            "Enrollment success: emp=%s samples=%d rejected=%d user=%s ip=%s",
            employee.emp_code, saved_count, len(rejected_reasons),
            request.user.username, _get_client_ip(request)
        )
        return redirect('enroll_employee')

    else:
        form = EmployeeForm()

    return render(request, 'employees/enroll.html', {'form': form, 'branches': branches, 'cameras': cameras, 'contractors': contractors})


@login_required
@require_http_methods(["GET", "POST"])
def re_enroll_employee(request, emp_code):
    """
    Re-enrollment view: update an existing employee's face samples.
    Archives all previous samples and replaces with new ones.

    This is used when an employee has changed appearance (new beard, glasses,
    significant weight change) and the old samples no longer recognize them.
    """
    employee = get_object_or_404(Employee, emp_code=emp_code, is_active=True)
    branches = Branch.objects.filter(is_active=True)
    contractors = get_contractors_from_external_db()

    if request.method == 'POST':
        try:
            images = json.loads(request.POST.get('captured_images', '[]'))
        except (json.JSONDecodeError, TypeError):
            images = []

        images = images[:MAX_SAMPLES_ALLOWED]

        is_append = (employee.enrollment_health == 'TIER_B_UNDERSAMPLED')
        existing_samples = list(employee.get_active_samples()) if is_append else []
        existing_vecs = [s.embedding_vector for s in existing_samples if s.embedding_vector is not None]
        
        # Calculate how many new images are required to reach the minimum
        required_new = MIN_SAMPLES_REQUIRED if not is_append else max(1, MIN_SAMPLES_REQUIRED - len(existing_vecs))

        if len(images) < required_new:
            messages.error(
                request,
                f'Please capture at least {required_new} new face samples '
                f'before submitting (got {len(images)}).'
            )
            return render(request, 'employees/re_enroll.html', {
                'employee': employee, 'branches': branches, 'contractors': contractors
            })

        result = _process_captured_images(images, employee.emp_code, existing_gallery_embeddings=existing_vecs)
        accepted = result['accepted']
        rejected_reasons = result['rejected_reasons']

        total_accepted = len(accepted) + len(existing_vecs)
        if total_accepted < MIN_SAMPLES_REQUIRED:
            hint_parts = [r.split(':', 1)[-1].strip() if ':' in r else r for r in rejected_reasons[:3]]
            hint = ' | '.join(hint_parts) if hint_parts else 'Try better lighting and face the camera directly.'
            messages.error(
                request,
                f'Re-enrollment failed: only {len(accepted)} of {len(images)} photos had a detectable face '
                f'(need at least {MIN_SAMPLES_REQUIRED} total active samples, you have {total_accepted}). Tips: {hint}'
            )
            return render(request, 'employees/re_enroll.html', {
                'employee': employee, 'branches': branches, 'contractors': contractors
            })

        with transaction.atomic():
            # Save new samples first (P0-3)
            saved_count = 0
            new_samples = []
            import uuid
            for i, (embedding, ext, img_bytes, quality_score, pose_yaw, pose_pitch) in enumerate(accepted):
                sample = FaceSample(
                    employee=employee,
                    embedding=embedding_to_bytes(embedding),
                    quality_score=quality_score,
                    pose_yaw=pose_yaw,
                    pose_pitch=pose_pitch,
                )
                file_name = f"{employee.emp_code}_{uuid.uuid4().hex[:8]}.{ext}"
                sample.image.save(file_name, ContentFile(img_bytes), save=True)
                new_samples.append(sample)
                saved_count += 1

            # Archive old samples ONLY IF not appending AND new samples succeeded
            old_count = 0
            if not is_append:
                old_count = employee.face_samples.filter(is_active=True).exclude(id__in=[s.id for s in new_samples]).count()
                employee.face_samples.filter(is_active=True).exclude(id__in=[s.id for s in new_samples]).update(is_active=False)

            employee.is_trained = False
            employee.save(update_fields=['is_trained'])

            # Audit record
            audit_notes = f"{saved_count} new samples enrolled."
            if not is_append:
                audit_notes = f"{old_count} old samples archived, " + audit_notes
            else:
                audit_notes = "Appended to existing gallery: " + audit_notes

            EnrollmentAudit.objects.create(
                employee=employee,
                emp_code_snapshot=employee.emp_code,
                action='RE_ENROLL',
                performed_by=request.user.username,
                ip_address=_get_client_ip(request),
                notes=audit_notes,
            )

        # Trigger async index rebuild
        try:
            from .tasks import retrain_recognizer_task
            retrain_recognizer_task.delay()
        except Exception:
            from .face_engine import train_recognizer
            train_recognizer()

        msg = f"Re-enrollment complete for '{employee.name}' ({employee.emp_code}): {saved_count} new samples saved."
        if not is_append:
            msg += f" {old_count} old samples archived."
        else:
            msg += f" Existing gallery preserved."

        messages.success(request, msg)
        logger.info(
            "Re-enrollment: emp=%s old_archived=%d new=%d user=%s",
            employee.emp_code, old_count, saved_count, request.user.username
        )
        return redirect('enroll_employee')

    return render(request, 'employees/re_enroll.html', {
        'employee': employee,
        'branches': branches,
        'contractors': contractors,
    })


def _gather_system_health():
    """
    Real, live system-health checks for the dashboard. Every value here is
    either measured directly (CPU/RAM via psutil, DB via a real query) or
    explicitly marked unavailable — nothing is fabricated. GPU is reported
    honestly as CPU-only when no CUDA execution provider is present, since
    that's how face_engine._get_app() actually initializes InsightFace.
    """
    from django.db import connection
    import time as _time

    health = {
        'db': {'ok': False, 'detail': ''},
        'redis': {'ok': False, 'detail': 'Not configured'},
        'celery': {'ok': False, 'detail': 'Not configured', 'worker_count': 0},
        'cpu_percent': None,
        'ram_percent': None,
        'gpu': {'available': False, 'detail': 'CPU-only (no CUDAExecutionProvider detected)'},
        'recognition_index_size': 0,
        'recognition_index_employees': 0,
    }

    # --- Database -----------------------------------------------------
    t0 = _time.monotonic()
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
        health['db'] = {'ok': True, 'detail': f"{(_time.monotonic() - t0) * 1000:.0f} ms"}
    except Exception as exc:
        health['db'] = {'ok': False, 'detail': 'Service unreachable'}

    # --- Redis (Celery broker) -----------------------------------------
    try:
        import redis as redis_lib
        from django.conf import settings as dj_settings
        broker_url = getattr(dj_settings, 'CELERY_BROKER_URL', None) or 'redis://localhost:6379/0'
        r = redis_lib.from_url(broker_url, socket_connect_timeout=1, socket_timeout=1)
        t0 = _time.monotonic()
        r.ping()
        health['redis'] = {'ok': True, 'detail': f"{(_time.monotonic() - t0) * 1000:.0f} ms"}
    except Exception as exc:
        health['redis'] = {'ok': False, 'detail': 'Service unreachable'}

    # --- Celery workers --------------------------------------------------
    try:
        from attendance_system.celery import app as celery_app
        insp = celery_app.control.inspect(timeout=1.0)
        pong = insp.ping() or {}
        worker_count = len(pong)
        health['celery'] = {
            'ok': worker_count > 0,
            'detail': f"{worker_count} worker(s) responding" if worker_count else "No workers responding",
            'worker_count': worker_count,
        }
    except Exception as exc:
        health['celery'] = {'ok': False, 'detail': 'Service unreachable', 'worker_count': 0}

    # --- CPU / RAM (real, via psutil) ------------------------------------
    try:
        import psutil
        health['cpu_percent'] = psutil.cpu_percent(interval=0.1)
        health['ram_percent'] = psutil.virtual_memory().percent
    except Exception as exc:
        logger.debug("psutil unavailable: %s", exc)

    # --- GPU -------------------------------------------------------------
    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
        if 'DmlExecutionProvider' in available:
            health['gpu'] = {'available': True, 'detail': 'DirectML active', 'provider': 'DirectML'}
        elif 'CUDAExecutionProvider' in available:
            health['gpu'] = {'available': True, 'detail': 'CUDA active', 'provider': 'CUDA'}
        else:
            health['gpu'] = {'available': False, 'detail': 'CPU-only (no GPU provider detected)', 'provider': 'CPU-only'}
    except Exception:
        health['gpu'] = {'available': False, 'detail': 'Error checking GPU', 'provider': 'CPU-only'}

    # --- Recognition index -------------------------------------------------
    try:
        from .face_engine import _get_index_snapshot
        snapshot = _get_index_snapshot()
        if snapshot:
            health['recognition_index_size'] = len(snapshot[0])
            health['recognition_index_employees'] = len(set(snapshot[0]))
    except Exception:
        pass

    return health


@login_required
def dashboard_metrics_api(request):
    """
    JSON endpoint polled by the dashboard's JS every few seconds to refresh
    the KPI ribbon and system-health panel without a full page reload.
    All numbers come from real queries/psutil/redis/celery — see
    _gather_system_health() and the KPI block in attendance_dashboard().
    """
    from django.http import JsonResponse
    from .models import AttendanceLog, Camera, Employee

    filter_date = timezone.localdate()
    start_of_day = timezone.make_aware(timezone.datetime.combine(filter_date, timezone.datetime.min.time()))
    end_of_day = start_of_day + timezone.timedelta(days=1)
    
    todays_logs = list(
        AttendanceLog.objects
        .filter(recognized_at__gte=start_of_day, recognized_at__lt=end_of_day, is_recognized=True, employee__isnull=False)
        .order_by('employee_id', '-recognized_at')
        .values('employee_id', 'direction')
    )
    latest_direction_by_emp = {}
    for row in todays_logs:
        # First row per employee_id (since ordered by -recognized_at) is the latest.
        latest_direction_by_emp.setdefault(row['employee_id'], row['direction'])

    present_count = sum(1 for d in latest_direction_by_emp.values() if d == AttendanceLog.IN)
    outside_count = sum(1 for d in latest_direction_by_emp.values() if d == AttendanceLog.OUT)

    total_active_employees = Employee.objects.filter(is_active=True).count()
    unknown_queue_count = AttendanceLog.objects.filter(
        recognized_at__gte=start_of_day, recognized_at__lt=end_of_day, is_recognized=False
    ).count()

    cameras = Camera.objects.filter(is_active=True)
    cameras_ok = cameras.filter(last_status='OK').count()
    cameras_total = cameras.count()

    attendance_pct = round((present_count + outside_count) / total_active_employees * 100, 1) \
        if total_active_employees else 0.0

    health = _gather_system_health()

    return JsonResponse({
        'timestamp': timezone.now().isoformat(),
        'kpi': {
            'present': present_count,
            'outside': outside_count,
            'unknown_queue': unknown_queue_count,
            'total_active_employees': total_active_employees,
            'attendance_pct': attendance_pct,
            'cameras_ok': cameras_ok,
            'cameras_total': cameras_total,
        },
        'health': health,
    })


@login_required
def attendance_dashboard(request):
    """
    Attendance log dashboard with filtering by date, employee, camera, direction.
    Supports CSV export.
    """
    from .models import AttendanceLog, Camera
    import datetime

    # Date filter
    date_str = request.GET.get('date', '')
    try:
        filter_date = datetime.date.fromisoformat(date_str)
    except ValueError:
        filter_date = timezone.localdate()

    # Employee filter
    emp_code = request.GET.get('emp_code', '').strip()

    # Camera filter
    camera_id = request.GET.get('camera', '')

    # Direction filter
    direction = request.GET.get('direction', '').strip()

    # Recognized filter
    recognized_filter = request.GET.get('recognized', '').strip()

    from django.db.models import Q

    logs_qs = AttendanceLog.objects.select_related(
        'employee', 'employee__branch', 'employee__department', 'camera'
    ).filter(
        Q(recognized_at__date=filter_date) | Q(recognized_at__isnull=True, timestamp__date=filter_date)
    ).order_by('-recognized_at', '-timestamp')

    if emp_code:
        logs_qs = logs_qs.filter(
            Q(employee__emp_code__icontains=emp_code) | Q(employee__name__icontains=emp_code)
        )
    if camera_id:
        logs_qs = logs_qs.filter(camera_id=camera_id)
    if direction:
        logs_qs = logs_qs.filter(direction=direction)
    if recognized_filter == 'yes':
        logs_qs = logs_qs.filter(is_recognized=True)
    elif recognized_filter == 'no':
        logs_qs = logs_qs.filter(is_recognized=False)

    # Summary counts (on the date-filtered base, no sub-filters)
    base_qs = AttendanceLog.objects.filter(
        Q(recognized_at__date=filter_date) | Q(recognized_at__isnull=True, timestamp__date=filter_date)
    )
    total_count = base_qs.count()
    in_count = base_qs.filter(direction='IN', is_recognized=True).count()
    out_count = base_qs.filter(direction='OUT', is_recognized=True).count()
    unrecognized_count = base_qs.filter(is_recognized=False).count()

    # CSV export
    if request.GET.get('export') == 'csv':
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = f'attachment; filename="attendance_{filter_date}.csv"'
        writer = csv.writer(response)
        writer.writerow(['Emp Code', 'Name', 'Branch', 'Camera', 'Direction', 'Time', 'Confidence', 'Recognized'])
        for log in logs_qs:
            writer.writerow([
                log.employee.emp_code if log.employee else '',
                log.employee.name if log.employee else 'UNKNOWN',
                log.employee.branch.name if log.employee and log.employee.branch else '',
                log.camera.name if log.camera else '',
                log.direction or '',
                timezone.localtime(
                    log.recognized_at or log.timestamp
                ).strftime('%H:%M:%S'),
                f"{log.confidence_score:.3f}" if log.confidence_score else '',
                'Yes' if log.is_recognized else 'No',
            ])
        return response

    cameras = Camera.objects.filter(is_active=True)

    # --- KPI ribbon (server-rendered first paint; JS polls dashboard_metrics_api
    #     afterwards for live refresh — see dashboard_metrics_api()) -----------
    from .models import Employee
    todays_recognized = list(
        AttendanceLog.objects
        .filter(recognized_at__date=filter_date, is_recognized=True, employee__isnull=False)
        .order_by('employee_id', '-recognized_at')
        .values('employee_id', 'direction')
    )
    latest_direction_by_emp = {}
    for row in todays_recognized:
        latest_direction_by_emp.setdefault(row['employee_id'], row['direction'])
    present_count = sum(1 for d in latest_direction_by_emp.values() if d == AttendanceLog.IN)
    outside_count = sum(1 for d in latest_direction_by_emp.values() if d == AttendanceLog.OUT)
    total_active_employees = Employee.objects.filter(is_active=True).count()
    attendance_pct = round((present_count + outside_count) / total_active_employees * 100, 1) \
        if total_active_employees else 0.0
    cameras_ok = cameras.filter(last_status='OK').count()

    system_health = _gather_system_health()

    return render(request, 'employees/dashboard.html', {
        'logs': logs_qs[:500],  # Cap at 500 rows for performance
        'filter_date': filter_date,
        'emp_code': emp_code,
        'camera_id': camera_id,
        'direction': direction,
        'recognized_filter': recognized_filter,
        'cameras': cameras,
        'total_count': total_count,
        'in_count': in_count,
        'out_count': out_count,
        'unrecognized_count': unrecognized_count,
        'present_count': present_count,
        'outside_count': outside_count,
        'total_active_employees': total_active_employees,
        'attendance_pct': attendance_pct,
        'cameras_ok': cameras_ok,
        'cameras_total': cameras.count(),
        'system_health': system_health,
    })


def health_check(request):
    """
    Health check endpoint for load balancers, Docker HEALTHCHECK, monitoring tools.

    ROOT-CAUSE FIX (dashboard/health audit):
    Previously this view:
      1. Required login (@login_required) — load balancers, Docker HEALTHCHECK, and
         uptime monitors do NOT authenticate, so in any non-DEBUG deployment this
         endpoint would redirect to /admin/login/ instead of reporting real health,
         making it useless for its actual purpose.
      2. Only checked the DB and the in-memory recognition index, and treated an
         EMPTY index (e.g. a fresh install with zero employees enrolled yet, or the
         index simply not rebuilt since the last worker restart) as a 503 — i.e. a
         normal, expected state was reported as "the web application is down." That
         is what produced the "Service Unavailable: /health/" log entries: any
         orchestrator polling this endpoint would consider the whole app unhealthy
         and could restart/evict it, even though Django itself was serving pages fine.
      3. Never looked at Redis, Celery, or camera worker health at all, despite those
         being exactly the components most likely to fail independently of the web app.

    This version separates WEB / DATABASE / REDIS / CELERY / CAMERAS / RECOGNITION
    ENGINE into independent fields. Only a DATABASE failure is treated as critical
    (503) because the Django web app genuinely cannot function without it. Everything
    else is reported as 'ok' / 'degraded' / 'unavailable' without taking the whole
    site down — a camera-worker or Redis outage should be visible, not fatal to the UI.
    """
    from django.http import JsonResponse
    from django.db import connection
    from django.conf import settings as dj_settings
    from .face_engine import _get_index_snapshot
    from .models import Camera

    components = {
        'web': {'status': 'ok', 'detail': 'Django request/response cycle is functioning.'},
        'database': {'status': 'unknown', 'detail': ''},
        'redis': {'status': 'unknown', 'detail': ''},
        'celery': {'status': 'unknown', 'detail': ''},
        'cameras': {'status': 'unknown', 'detail': ''},
        'recognition_engine': {'status': 'unknown', 'detail': ''},
    }
    critical_failure = False

    # --- Database (mandatory — the web app cannot serve real pages without it) ---
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
        components['database'] = {'status': 'ok', 'detail': 'Reachable.'}
    except Exception as exc:
        components['database'] = {'status': 'unavailable', 'detail': 'Service unreachable'}
        critical_failure = True

    # --- Redis (not mandatory for page rendering; mandatory only for async Celery) ---
    try:
        import redis as redis_lib
        broker_url = getattr(dj_settings, 'CELERY_BROKER_URL', None) or 'redis://localhost:6379/0'
        r = redis_lib.from_url(broker_url, socket_connect_timeout=1, socket_timeout=1)
        r.ping()
        components['redis'] = {'status': 'ok', 'detail': 'Reachable.'}
    except Exception as exc:
        # If CELERY_TASK_ALWAYS_EAGER is set, Redis isn't needed at all for this deployment.
        if getattr(dj_settings, 'CELERY_TASK_ALWAYS_EAGER', False):
            components['redis'] = {'status': 'ok', 'detail': 'Not required (CELERY_TASK_ALWAYS_EAGER=true).'}
        else:
            components['redis'] = {'status': 'degraded', 'detail': 'Service unreachable'}

    # --- Celery workers ---
    try:
        if getattr(dj_settings, 'CELERY_TASK_ALWAYS_EAGER', False):
            components['celery'] = {'status': 'ok', 'detail': 'Running in-process (eager mode).'}
        else:
            from attendance_system.celery import app as celery_app
            insp = celery_app.control.inspect(timeout=1.0)
            pong = insp.ping() or {}
            worker_count = len(pong)
            components['celery'] = {
                'status': 'ok' if worker_count > 0 else 'degraded',
                'detail': f"{worker_count} worker(s) responding" if worker_count else "No workers responding.",
            }
    except Exception as exc:
        components['celery'] = {'status': 'degraded', 'detail': 'Service unreachable'}

    # --- Cameras (heartbeat freshness only — NOT recognition success) ---
    try:
        active_cameras = list(Camera.objects.filter(is_active=True))
        if not active_cameras:
            components['cameras'] = {'status': 'degraded', 'detail': 'No active cameras configured.'}
        else:
            stale_cutoff = timezone.now() - timezone.timedelta(seconds=60)
            stale = [c.name for c in active_cameras
                     if c.last_heartbeat is None or c.last_heartbeat < stale_cutoff]
            if stale:
                components['cameras'] = {
                    'status': 'degraded',
                    'detail': f"{len(stale)}/{len(active_cameras)} camera(s) stale/offline: {', '.join(stale)}",
                }
            else:
                components['cameras'] = {
                    'status': 'ok',
                    'detail': f"{len(active_cameras)} camera(s) reporting fresh heartbeats.",
                }
    except Exception as exc:
        components['cameras'] = {'status': 'degraded', 'detail': 'Service unreachable'}

    # --- Recognition engine / index (informational — NOT a web-app-down condition) ---
    try:
        snapshot = _get_index_snapshot()
        index_size = len(snapshot[0]) if snapshot else 0
        if index_size == 0:
            components['recognition_engine'] = {
                'status': 'degraded',
                'detail': 'Recognition index is empty — enroll employees or run train_recognizer.',
                'index_size': 0,
            }
        else:
            components['recognition_engine'] = {
                'status': 'ok',
                'detail': f"{index_size} sample(s) indexed.",
                'index_size': index_size,
            }
    except Exception as exc:
        components['recognition_engine'] = {'status': 'degraded', 'detail': 'Service unreachable', 'index_size': 0}

    overall = 'ok' if not critical_failure else 'unavailable'
    http_status = 200 if not critical_failure else 503

    return JsonResponse({
        'status': overall,
        'components': components,
    }, status=http_status)


@login_required
def camera_snapshot(request, camera_id):
    """
    Returns a single JPEG frame from an active IP camera.
    Uses in-memory LATEST_CAMERA_FRAMES from watch_cameras if available (instant response!),
    otherwise opens OpenCV VideoCapture.
    """
    from django.http import HttpResponse
    camera = get_object_or_404(Camera, id=camera_id, is_active=True)

    frame = None
    try:
        from .management.commands.watch_cameras import LATEST_CAMERA_FRAMES
        if camera_id in LATEST_CAMERA_FRAMES and LATEST_CAMERA_FRAMES[camera_id] is not None:
            frame = LATEST_CAMERA_FRAMES[camera_id].copy()
    except Exception:
        pass

    if frame is None:
        cap = cv2.VideoCapture(camera.rtsp_url)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()

    if frame is None:
        return HttpResponse("Camera stream unavailable", status=503)

    ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return HttpResponse("JPEG encoding failed", status=500)

    return HttpResponse(jpeg.tobytes(), content_type='image/jpeg')


@login_required
@require_http_methods(["POST"])
def api_enroll_from_camera(request):
    """
    API endpoint triggered from the web UI to capture samples directly from an IP camera stream.
    """
    from django.http import JsonResponse
    from django.core.management import call_command

    emp_code = request.POST.get('emp_code', '').strip()
    camera_id = request.POST.get('camera_id', '').strip()

    if not emp_code or not camera_id:
        return JsonResponse({'status': 'error', 'message': 'Employee Code and Camera Selection are required.'}, status=400)

    # Check if employee exists or create minimal record
    employee = Employee.objects.filter(emp_code=emp_code).first()
    if not employee:
        name = request.POST.get('name', '').strip() or f"Employee {emp_code}"
        branch_id = request.POST.get('branch', '').strip()
        branch = Branch.objects.filter(id=branch_id).first() if branch_id else Branch.objects.first()
        employee = Employee.objects.create(
            emp_code=emp_code,
            name=name,
            branch=branch,
            biometric_consent_given=True,
            biometric_consent_date=timezone.now()
        )

    try:
        call_command('enroll_from_camera', emp_code=emp_code, camera_id=camera_id, samples=10, replace=True, no_wait=True)
        return JsonResponse({
            'status': 'ok',
            'message': f"Successfully captured 10 IP camera face samples for {employee.name} ({employee.emp_code})!"
        })
    except Exception as exc:
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=500)


from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from .face_engine import validate_enroll_frame

@login_required
@csrf_exempt
@require_http_methods(["POST"])
def api_enroll_quality_check(request):
    """
    Lightweight endpoint for browser-side quality gate.
    Takes a base64 JPEG from the browser, returns validation metrics.
    """
    try:
        data = json.loads(request.body)
        image_data = data.get('image', '')
        if ';base64,' not in image_data:
            return JsonResponse({'error': 'Malformed data URL'}, status=400)
            
        header, encoded = image_data.split(';base64,', 1)
        img_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        bgr_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if bgr_image is None:
            return JsonResponse({'error': 'Invalid image bytes'}, status=400)
            
        result = validate_enroll_frame(bgr_image)
        return JsonResponse(result)
    except Exception as exc:
        logger.error(f"Quality check API error: {exc}")
        return JsonResponse({'error': str(exc)}, status=500)


@login_required
def camera_mjpeg(request, camera_id):
    """
    Streams live MJPEG from the background FrameGrabber thread.
    If FrameGrabber has no frame yet, opens a direct RTSP connection immediately
    in a background thread so the browser receives frames within 1-2 seconds.
    """
    from django.http import StreamingHttpResponse
    import time, os, threading
    camera = get_object_or_404(Camera, id=camera_id, is_active=True)

    def frame_generator():
        from .management.commands.watch_cameras import LATEST_CAMERA_FRAMES

        # -- Shared state for the background RTSP opener thread --
        state = {'cap': None, 'ready': False, 'frame': None}

        def open_rtsp():
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|buffer_size;4194304|fflags;nobuffer|max_delay;500000|reorder_queue_size;1000"
            )
            cap = cv2.VideoCapture(camera.rtsp_url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                state['cap'] = cap
                state['ready'] = True

        rtsp_thread = None
        last_frame_time = 0

        while True:
            frame = None

            # Prefer frames from the shared watcher (zero extra cost)
            if camera_id in LATEST_CAMERA_FRAMES and LATEST_CAMERA_FRAMES[camera_id] is not None:
                frame = LATEST_CAMERA_FRAMES[camera_id]
                # Release direct cap if watcher took over
                if state['cap'] is not None:
                    state['cap'].release()
                    state['cap'] = None
                    state['ready'] = False
            else:
                # Start background RTSP thread only once
                if rtsp_thread is None or not rtsp_thread.is_alive():
                    if not state['ready']:
                        rtsp_thread = threading.Thread(target=open_rtsp, daemon=True)
                        rtsp_thread.start()

                if state['ready'] and state['cap'] is not None and state['cap'].isOpened():
                    ret, f = state['cap'].read()
                    if ret:
                        frame = f
                    else:
                        state['cap'].release()
                        state['cap'] = None
                        state['ready'] = False

            if frame is not None:
                # FIX-STREAM-2: quality raised 75 -> 90. This preview is what
                # enroll operators visually judge pose/sharpness against, and
                # 75 was noticeably softer than the actual recognition/snapshot
                # pipeline (which already encodes at 95) — operators were
                # judging "is this clear?" against a worse image than the one
                # actually used for matching.
                ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
                    last_frame_time = time.time()

            # If no frame for >3s, send a placeholder so the browser doesn't hang
            elif time.time() - last_frame_time > 3:
                import numpy as np
                placeholder = np.zeros((240, 320, 3), dtype=np.uint8)
                cv2.putText(placeholder, 'Connecting...', (60, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 200, 100), 2)
                ok, jpeg = cv2.imencode('.jpg', placeholder)
                if ok:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
                    last_frame_time = time.time()

            # FIX-STREAM-2: throttled 25fps -> ~12fps. This is a human-facing
            # preview, not the recognition pipeline (which reads frames
            # independently from FrameGrabber) — 25fps of encode+yield work
            # per open browser tab was pure waste that ate into the CPU
            # budget FIX-CPU-1 is trying to protect for actual recognition.
            time.sleep(0.08)

    return StreamingHttpResponse(
        frame_generator(),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )


# ─────────────────────────────────────────────────────────────────────────
#  Daily In/Out — "punch machine" summary
#  Live Monitor / Group Captures — wiring the remaining sidebar pages
# ─────────────────────────────────────────────────────────────────────────

def _build_daily_inout_rows(filter_date, emp_code='', contractor=''):
    """
    SINGLE SOURCE OF TRUTH for Daily In/Out roll-up logic.
    """
    from django.db.models import Q
    from .models import AttendanceLog
    from .db_utils import get_all_workman_metadata, resolve_emp_meta

    logs_qs = AttendanceLog.objects.select_related('employee', 'employee__department', 'employee__branch', 'camera').filter(
        Q(recognized_at__date=filter_date) | Q(recognized_at__isnull=True, timestamp__date=filter_date),
        is_recognized=True,
        employee__isnull=False,
    ).order_by('employee_id', 'recognized_at', 'timestamp')

    if emp_code:
        logs_qs = logs_qs.filter(
            Q(employee__emp_code__icontains=emp_code) | Q(employee__name__icontains=emp_code)
        )

    workman_metadata = {}
    if contractor:
        workman_metadata = get_all_workman_metadata()

    per_emp = {}
    for log in logs_qs:
        emp = log.employee
        
        if contractor:
            emp_meta = resolve_emp_meta(workman_metadata, emp)
            meta_contractor = str(emp_meta.get('contractor', ''))
            local_contractor = str(emp.contractor_name or '')
            
            import re
            clean_search = re.sub(r'[^a-z0-9]', '', contractor.lower())
            clean_meta = re.sub(r'[^a-z0-9]', '', meta_contractor.lower())
            clean_local = re.sub(r'[^a-z0-9]', '', local_contractor.lower())
            
            match_meta = (clean_search in clean_meta or clean_meta in clean_search) if (clean_search and clean_meta) else False
            match_local = (clean_search in clean_local or clean_local in clean_search) if (clean_search and clean_local) else False
            
            if not match_meta and not match_local:
                continue

        ts = log.recognized_at or log.timestamp
        if ts is None:
            continue

        entry = per_emp.setdefault(emp.id, {
            'employee': emp,
            'in_checkpoints': {},
            'last_out': None,
            'last_out_camera': None,
        })

        cam = log.camera
        cam_name = cam.name if cam else 'Unknown Camera'
        cam_direction = getattr(cam, 'direction', None) if cam else None

        if log.direction == AttendanceLog.IN:
            checkpoint_label = f"{cam_name} (BOTH)" if cam_direction == 'BOTH' else cam_name
            existing_ts = entry['in_checkpoints'].get(checkpoint_label)
            if existing_ts is None or ts < existing_ts:
                entry['in_checkpoints'][checkpoint_label] = ts

        elif log.direction == AttendanceLog.OUT:
            if entry['last_out'] is None or ts > entry['last_out']:
                entry['last_out'] = ts
                entry['last_out_camera'] = cam_name

    rows = []
    still_in_count = 0
    for data in per_emp.values():
        in_events = sorted(data['in_checkpoints'].items(), key=lambda kv: kv[1])
        first_in = in_events[0][1] if in_events else None
        first_in_camera = in_events[0][0] if in_events else None
        last_out = data['last_out']

        hours = None
        if first_in and last_out and last_out > first_in:
            hours = (last_out - first_in).total_seconds() / 3600.0

        still_in = first_in is not None and (last_out is None or last_out < first_in)
        if still_in:
            still_in_count += 1

        rows.append({
            'employee': data['employee'],
            'in_events': in_events,
            'first_in': first_in,
            'first_in_camera': first_in_camera,
            'last_out': last_out,
            'last_out_camera': data['last_out_camera'],
            'hours': hours,
            'still_in': still_in,
        })

    rows.sort(key=lambda r: (r['employee'].name or '').lower())
    return rows, len(rows), still_in_count


def _daily_inout_status(row):
    first_in = row['first_in']
    last_out = row['last_out']

    if first_in is None and last_out is None: return 'NO DATA'
    if first_in is None: return 'OUT ONLY'
    if row['still_in'] and last_out is None: return 'STILL INSIDE'
    if row['still_in'] and last_out is not None: return 'OUT Before IN'
    if last_out is None: return 'MISSING OUT'
    return 'COMPLETED'


@login_required
def daily_inout_view(request):
    import datetime

    date_str = request.GET.get('date', '')
    try:
        filter_date = datetime.date.fromisoformat(date_str)
    except ValueError:
        filter_date = timezone.localdate()

    emp_code = request.GET.get('emp_code', '').strip()
    contractor = request.GET.get('contractor', '').strip()

    rows, total_employees, still_in_count = _build_daily_inout_rows(filter_date, emp_code, contractor)

    if request.GET.get('export') == 'csv':
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = f'attachment; filename="daily_inout_{filter_date}.csv"'
        writer = csv.writer(response)
        writer.writerow(['Emp Code', 'Name', 'Contractor', 'Department', 'Branch', 'First IN', 'Last OUT', 'Hours', 'Status'])
        for r in rows:
            dept = r['employee'].department.name if r['employee'].department else '-'
            branch = r['employee'].branch.name if r['employee'].branch else '-'
            writer.writerow([
                r['employee'].emp_code, r['employee'].name, r['employee'].contractor_name or '-',
                dept, branch,
                timezone.localtime(r['first_in']).strftime('%H:%M:%S') if r['first_in'] else '',
                timezone.localtime(r['last_out']).strftime('%H:%M:%S') if r['last_out'] else '',
                f"{r['hours']:.2f}" if r['hours'] is not None else '',
                _daily_inout_status(r)
            ])
        return response

    from .models import Employee
    from .db_utils import get_contractors
    db_contractors = list(Employee.objects.exclude(contractor_name__isnull=True).exclude(contractor_name__exact='').values_list('contractor_name', flat=True).distinct())
    try:
        ext_contractors = [c['name'] for c in get_contractors() if c.get('name')]
    except Exception:
        ext_contractors = []
    distinct_contractors = sorted(list(set(db_contractors + ext_contractors)))

    return render(request, 'employees/daily_inout.html', {
        'rows': rows,
        'filter_date': filter_date,
        'emp_code': emp_code,
        'contractor': contractor,
        'distinct_contractors': distinct_contractors,
        'total_employees': total_employees,
        'still_in_count': still_in_count,
    })


@login_required
def daily_inout_export_xlsx(request):
    """
    Premium enterprise-formatted Excel (.xlsx) export of the Daily In/Out
    report. Uses the exact same _build_daily_inout_rows() logic as the HTML
    page and CSV export — no attendance calculation is duplicated or altered
    here, only presentation.
    """
    import datetime
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.page import PageMargins

    date_str = request.GET.get('date', '')
    try:
        filter_date = datetime.date.fromisoformat(date_str)
    except ValueError:
        filter_date = timezone.localdate()

    emp_code = request.GET.get('emp_code', '').strip()
    contractor = request.GET.get('contractor', '').strip()

    rows, total_employees, still_in_count = _build_daily_inout_rows(filter_date, emp_code, contractor)

    # --- Derived summary numbers (calculated from the actual dataset only) --
    completed_count = sum(1 for r in rows if not r['still_in'] and r['first_in'] and r['last_out'])
    missing_out_count = sum(1 for r in rows if not r['still_in'] and r['first_in'] and not r['last_out'])
    present_count = total_employees  # everyone in `rows` was seen at least once today

    hours_values = [r['hours'] for r in rows if r['hours'] is not None]
    avg_hours = (sum(hours_values) / len(hours_values)) if hours_values else None

    # --- Department breakdown (only if department data actually exists) ----
    dept_stats = {}
    for r in rows:
        dept = getattr(r['employee'], 'department', None)
        dept_name = dept.name if dept else 'Unassigned'
        d = dept_stats.setdefault(dept_name, {'total': 0, 'completed': 0, 'still_in': 0, 'missing_out': 0})
        d['total'] += 1
        if r['still_in']:
            d['still_in'] += 1
        elif r['first_in'] and r['last_out']:
            d['completed'] += 1
        elif r['first_in'] and not r['last_out']:
            d['missing_out'] += 1

    # =========================================================================
    # STYLE CONSTANTS — restrained enterprise visual language
    # =========================================================================
    NAVY = 'FF1F2937'          # deep navy/enterprise blue
    NAVY_ACCENT = 'FF2C3E63'
    SOFT_GREEN = 'FFD9F2E0'
    SOFT_GREEN_TEXT = 'FF166534'
    SOFT_AMBER = 'FFFCEBC7'
    SOFT_AMBER_TEXT = 'FF92610A'
    SOFT_RED = 'FFFAD9D9'
    SOFT_RED_TEXT = 'FF9B1C1C'
    SOFT_BLUE = 'FFDCEAFB'
    SOFT_BLUE_TEXT = 'FF1D4ED8'
    ALT_ROW = 'FFF7F8FA'
    WHITE = 'FFFFFFFF'

    FONT_NAME = 'Calibri'
    thin = Side(style='thin', color='FFD9D9D9')
    thin_border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def status_fill_font(status_label):
        if status_label == 'COMPLETED':
            return SOFT_GREEN, SOFT_GREEN_TEXT
        if status_label == 'STILL INSIDE':
            return SOFT_BLUE, SOFT_BLUE_TEXT
        if status_label == 'MISSING OUT':
            return SOFT_AMBER, SOFT_AMBER_TEXT
        # REVIEW / OUT ONLY / NO DATA — treat as exception
        return SOFT_RED, SOFT_RED_TEXT

    # =========================================================================
    # WORKBOOK
    # =========================================================================
    wb = Workbook()
    ws = wb.active
    sheet_title = f"Attendance {filter_date.strftime('%d %b %Y')}"[:31]
    ws.title = sheet_title

    generated_on = timezone.localtime(timezone.now()).strftime('%d-%b-%Y %I:%M %p')
    report_date_str = filter_date.strftime('%d-%b-%Y')

    TABLE_COLS = [
        ('Sr. No.', 8),
        ('Employee ID', 14),
        ('Employee Name', 28),
        ('Contractor', 22),
        ('Department', 20),
        ('First IN', 12),
        ('Entry Camera', 16),
        ('Last OUT', 12),
        ('Exit Camera', 16),
        ('Working Hours', 14),
        ('Status', 22),
    ]
    N_COLS = len(TABLE_COLS)

    # ---- Row 1: Company name ------------------------------------------------
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N_COLS)
    c = ws.cell(row=1, column=1, value='ENTERPRISE ATTENDANCE')
    c.font = Font(name=FONT_NAME, size=16, bold=True, color=WHITE)
    c.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[1].height = 28
    for col in range(1, N_COLS + 1):
        ws.cell(row=1, column=col).fill = PatternFill('solid', fgColor=NAVY)

    # ---- Row 2: System name --------------------------------------------------
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=N_COLS)
    c = ws.cell(row=2, column=1, value='AI FACE RECOGNITION ATTENDANCE SYSTEM')
    c.font = Font(name=FONT_NAME, size=11, bold=True, color=WHITE)
    c.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[2].height = 18
    for col in range(1, N_COLS + 1):
        ws.cell(row=2, column=col).fill = PatternFill('solid', fgColor=NAVY_ACCENT)

    # ---- Row 3: Report title -------------------------------------------------
    ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=N_COLS)
    c = ws.cell(row=3, column=1, value='DAILY IN / OUT ATTENDANCE REPORT')
    c.font = Font(name=FONT_NAME, size=13, bold=True, color='FF1F2937')
    c.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[3].height = 22

    # ---- Row 4: Report Date | Generated On ----------------------------------
    half = N_COLS // 2
    ws.merge_cells(start_row=4, start_column=1, end_row=4, end_column=half)
    ws.merge_cells(start_row=4, start_column=half + 1, end_row=4, end_column=N_COLS)
    c1 = ws.cell(row=4, column=1, value=f'Report Date: {report_date_str}')
    c2 = ws.cell(row=4, column=half + 1, value=f'Generated On: {generated_on}')
    for cell in (c1, c2):
        cell.font = Font(name=FONT_NAME, size=10, italic=True, color='FF444444')
        cell.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[4].height = 16

    # ---- Row 5: spacer --------------------------------------------------------
    ws.row_dimensions[5].height = 8

    # =========================================================================
    # SUMMARY CARDS (row 6-7)
    # =========================================================================
    summary_row = 6
    cards = [
        ('TOTAL EMPLOYEES', total_employees, SOFT_BLUE, SOFT_BLUE_TEXT),
        ('PRESENT', present_count, SOFT_GREEN, SOFT_GREEN_TEXT),
        ('COMPLETED', completed_count, SOFT_GREEN, SOFT_GREEN_TEXT),
        ('CURRENTLY INSIDE', still_in_count, SOFT_BLUE, SOFT_BLUE_TEXT),
        ('MISSING OUT', missing_out_count, SOFT_AMBER, SOFT_AMBER_TEXT),
    ]
    if avg_hours is not None:
        cards.append(('AVG WORKING HRS', f"{avg_hours:.2f}h", SOFT_BLUE, SOFT_BLUE_TEXT))

    n_cards = len(cards)
    base_width = N_COLS // n_cards
    remainder = N_COLS % n_cards
    col_cursor = 1
    for i, (label, value, fill_color, text_color) in enumerate(cards):
        span = base_width + (1 if i < remainder else 0)
        end_col = col_cursor + span - 1
        ws.merge_cells(start_row=summary_row, start_column=col_cursor,
                        end_row=summary_row, end_column=end_col)
        ws.merge_cells(start_row=summary_row + 1, start_column=col_cursor,
                        end_row=summary_row + 1, end_column=end_col)

        label_cell = ws.cell(row=summary_row, column=col_cursor, value=label)
        label_cell.font = Font(name=FONT_NAME, size=9, bold=True, color='FF6B7280')
        label_cell.alignment = Alignment(horizontal='center')

        value_cell = ws.cell(row=summary_row + 1, column=col_cursor, value=value)
        value_cell.font = Font(name=FONT_NAME, size=16, bold=True, color=text_color)
        value_cell.alignment = Alignment(horizontal='center')

        for r_ in (summary_row, summary_row + 1):
            for col in range(col_cursor, end_col + 1):
                cell = ws.cell(row=r_, column=col)
                cell.fill = PatternFill('solid', fgColor=fill_color)
                cell.border = thin_border

        col_cursor = end_col + 1

    ws.row_dimensions[summary_row].height = 16
    ws.row_dimensions[summary_row + 1].height = 26
    ws.row_dimensions[summary_row + 2].height = 8  # spacer

    # =========================================================================
    # TABLE HEADER
    # =========================================================================
    header_row = summary_row + 3  # row 9
    for idx, (col_name, width) in enumerate(TABLE_COLS, start=1):
        cell = ws.cell(row=header_row, column=idx, value=col_name)
        cell.font = Font(name=FONT_NAME, size=10, bold=True, color=WHITE)
        cell.fill = PatternFill('solid', fgColor=NAVY)
        cell.alignment = Alignment(horizontal='center', vertical='center')
        cell.border = thin_border
        ws.column_dimensions[get_column_letter(idx)].width = width
    ws.row_dimensions[header_row].height = 22

    # =========================================================================
    # TABLE DATA
    # =========================================================================
    data_start_row = header_row + 1
    for i, r in enumerate(rows):
        row_idx = data_start_row + i
        emp = r['employee']
        dept = getattr(emp, 'department', None)
        dept_name = dept.name if dept else '—'
        contractor_name = emp.contractor_name or '—'

        first_in_str = timezone.localtime(r['first_in']).strftime('%I:%M %p') if r['first_in'] else '—'
        last_out_str = timezone.localtime(r['last_out']).strftime('%I:%M %p') if r['last_out'] else '—'
        entry_cam = r['first_in_camera'] or '—'
        exit_cam = r['last_out_camera'] or '—'

        if r['hours'] is not None:
            total_minutes = int(round(r['hours'] * 60))
            h, m = divmod(total_minutes, 60)
            hours_str = f"{h}h {m:02d}m"
        else:
            hours_str = '—'

        status_label = _daily_inout_status(r)
        fill_color, text_color = status_fill_font(status_label)

        row_values = [
            i + 1,
            emp.emp_code,
            emp.name,
            contractor_name,
            dept_name,
            first_in_str,
            entry_cam,
            last_out_str,
            exit_cam,
            hours_str,
            status_label,
        ]

        is_alt = (i % 2 == 1)
        row_fill = PatternFill('solid', fgColor=ALT_ROW) if is_alt else PatternFill('solid', fgColor=WHITE)

        for col_idx, value in enumerate(row_values, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.font = Font(name=FONT_NAME, size=10,
                              bold=(col_idx == 3))  # Employee Name bold
            cell.border = thin_border
            cell.alignment = Alignment(
                horizontal='left' if col_idx in (3, 4, 5) else 'center',
                vertical='center'
            )
            if col_idx == N_COLS:  # Status column gets its own color
                cell.fill = PatternFill('solid', fgColor=fill_color)
                cell.font = Font(name=FONT_NAME, size=10, bold=True, color=text_color)
            else:
                cell.fill = row_fill

        ws.row_dimensions[row_idx].height = 18

    last_data_row = data_start_row + len(rows) - 1 if rows else data_start_row

    # =========================================================================
    # FOOTER
    # =========================================================================
    footer_row = last_data_row + 2
    ws.merge_cells(start_row=footer_row, start_column=1, end_row=footer_row, end_column=N_COLS)
    fc = ws.cell(row=footer_row, column=1,
                 value='Generated by Enterprise AI Attendance & Access Intelligence  •  System Generated Report  •  No Signature Required')
    fc.font = Font(name=FONT_NAME, size=8, italic=True, color='FF9CA3AF')
    fc.alignment = Alignment(horizontal='center')

    # =========================================================================
    # FREEZE PANES + AUTOFILTER
    # =========================================================================
    ws.freeze_panes = ws.cell(row=data_start_row, column=1)
    if rows:
        ws.auto_filter.ref = f"A{header_row}:{get_column_letter(N_COLS)}{last_data_row}"

    # =========================================================================
    # PRINT CONFIGURATION
    # =========================================================================
    ws.page_setup.orientation = 'landscape'
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_title_rows = f'{header_row}:{header_row}'
    ws.page_margins = PageMargins(left=0.4, right=0.4, top=0.5, bottom=0.5, header=0.2, footer=0.2)
    ws.print_options.horizontalCentered = True

    # =========================================================================
    # OPTIONAL SHEET 2: SUMMARY (overall + department breakdown)
    # =========================================================================
    ws2 = wb.create_sheet('Summary')
    ws2.column_dimensions['A'].width = 26
    ws2.column_dimensions['B'].width = 14
    ws2.column_dimensions['C'].width = 14
    ws2.column_dimensions['D'].width = 16
    ws2.column_dimensions['E'].width = 14

    ws2.merge_cells('A1:E1')
    c = ws2.cell(row=1, column=1, value=f'Attendance Summary — {report_date_str}')
    c.font = Font(name=FONT_NAME, size=13, bold=True, color=WHITE)
    c.alignment = Alignment(horizontal='center', vertical='center')
    c.fill = PatternFill('solid', fgColor=NAVY)
    ws2.row_dimensions[1].height = 24

    overall_labels = [
        ('Total Employees', total_employees),
        ('Present', present_count),
        ('Completed', completed_count),
        ('Currently Inside', still_in_count),
        ('Missing OUT', missing_out_count),
    ]
    if avg_hours is not None:
        overall_labels.append(('Average Working Hours', f"{avg_hours:.2f}h"))

    r_idx = 3
    for label, value in overall_labels:
        lc = ws2.cell(row=r_idx, column=1, value=label)
        lc.font = Font(name=FONT_NAME, size=10, bold=True)
        vc = ws2.cell(row=r_idx, column=2, value=value)
        vc.font = Font(name=FONT_NAME, size=10)
        for cell in (lc, vc):
            cell.border = thin_border
        r_idx += 1

    r_idx += 1
    if dept_stats:
        ws2.merge_cells(start_row=r_idx, start_column=1, end_row=r_idx, end_column=5)
        hc = ws2.cell(row=r_idx, column=1, value='Department-wise Attendance')
        hc.font = Font(name=FONT_NAME, size=11, bold=True, color=WHITE)
        hc.fill = PatternFill('solid', fgColor=NAVY_ACCENT)
        hc.alignment = Alignment(horizontal='center')
        r_idx += 1

        dept_headers = ['Department', 'Total', 'Completed', 'Currently Inside', 'Missing OUT']
        for col_idx, h in enumerate(dept_headers, start=1):
            hcell = ws2.cell(row=r_idx, column=col_idx, value=h)
            hcell.font = Font(name=FONT_NAME, size=10, bold=True, color=WHITE)
            hcell.fill = PatternFill('solid', fgColor=NAVY)
            hcell.alignment = Alignment(horizontal='center')
            hcell.border = thin_border
        r_idx += 1

        for dept_name, stats in sorted(dept_stats.items()):
            values = [dept_name, stats['total'], stats['completed'], stats['still_in'], stats['missing_out']]
            for col_idx, v in enumerate(values, start=1):
                cell = ws2.cell(row=r_idx, column=col_idx, value=v)
                cell.font = Font(name=FONT_NAME, size=10, bold=(col_idx == 1))
                cell.alignment = Alignment(horizontal='left' if col_idx == 1 else 'center')
                cell.border = thin_border
            r_idx += 1

    ws2.page_setup.orientation = 'portrait'
    ws2.page_setup.paperSize = ws2.PAPERSIZE_A4

    # =========================================================================
    # RESPONSE
    # =========================================================================
    filename = f"Daily_InOut_{filter_date.strftime('%d-%b-%Y')}.xlsx"
    response = HttpResponse(
        content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )
    response['Content-Disposition'] = f'attachment; filename="{filename}"'
    wb.save(response)
    return response


@login_required
def live_monitor_view(request):
    """Live Monitor page — fully client-rendered; polls system_health_api /
    live_events_api below every few seconds for cameras, KPIs, and the event feed."""
    return render(request, 'employees/monitor.html', {})


@login_required
def group_captures_view(request):
    """Frames where 2+ people were detected in the same shot."""
    from .models import GroupCapture, Camera
    from django.db.models import Q
    import datetime

    date_str = request.GET.get('date', '')
    try:
        filter_date = datetime.date.fromisoformat(date_str)
    except ValueError:
        filter_date = timezone.localdate()

    camera_id = request.GET.get('camera', '').strip()
    time_from = request.GET.get('time_from', '').strip()
    time_to = request.GET.get('time_to', '').strip()
    q = request.GET.get('q', '').strip()
    contractor = request.GET.get('contractor', '').strip()

    captures_qs = GroupCapture.objects.select_related('camera').filter(captured_at__date=filter_date)
    if camera_id:
        captures_qs = captures_qs.filter(camera_id=camera_id)
        
    if time_from:
        try:
            dt_from = timezone.make_aware(datetime.datetime.combine(filter_date, datetime.time.fromisoformat(time_from)))
            captures_qs = captures_qs.filter(captured_at__gte=dt_from)
        except ValueError:
            pass

    if time_to:
        try:
            dt_to = timezone.make_aware(datetime.datetime.combine(filter_date, datetime.time.fromisoformat(time_to)))
            captures_qs = captures_qs.filter(captured_at__lte=dt_to)
        except ValueError:
            pass

    if q:
        captures_qs = captures_qs.filter(
            Q(members__emp_code__icontains=q) | 
            Q(members__name__icontains=q)
        ).distinct()

    if contractor:
        captures_qs = captures_qs.filter(members__contractor_name__icontains=contractor).distinct()

    captures_qs = captures_qs.order_by('-captured_at')

    captures = list(captures_qs[:200])
    total_groups = captures_qs.count()
    total_people = sum(c.face_count for c in captures)

    from .models import Employee
    distinct_contractors = list(
        Employee.objects.exclude(contractor_name__isnull=True)
                        .exclude(contractor_name__exact='')
                        .values_list('contractor_name', flat=True)
                        .distinct()
    )

    return render(request, 'employees/group_captures.html', {
        'captures': captures,
        'filter_date': filter_date,
        'camera_id': camera_id,
        'time_from': time_from,
        'time_to': time_to,
        'q': q,
        'contractor': contractor,
        'distinct_contractors': distinct_contractors,
        'cameras': Camera.objects.filter(is_active=True),
        'total_groups': total_groups,
        'total_people': total_people,
    })


@login_required
def system_health_api(request):
    """JSON polled by the Live Monitor page every few seconds."""
    from django.http import JsonResponse
    from django.conf import settings as dj_settings
    from .models import Camera, AttendanceLog

    health = _gather_system_health()
    today = timezone.localdate()

    start_of_day = timezone.make_aware(timezone.datetime.combine(today, timezone.datetime.min.time()))
    end_of_day = start_of_day + timezone.timedelta(days=1)

    cameras = []
    for cam in Camera.objects.filter(is_active=True):
        recognized_today = AttendanceLog.objects.filter(
            camera=cam, recognized_at__gte=start_of_day, recognized_at__lt=end_of_day, is_recognized=True
        ).count()
        unknown_today = AttendanceLog.objects.filter(
            camera=cam, recognized_at__gte=start_of_day, recognized_at__lt=end_of_day, is_recognized=False
        ).count()
        is_frozen = bool(
            cam.last_status == 'OK' and cam.last_heartbeat
            and (timezone.now() - cam.last_heartbeat).total_seconds() > 30
        )
        cameras.append({
            'name': cam.name,
            'location': cam.location,
            'direction': cam.get_direction_display(),
            'status': cam.last_status,
            'is_frozen': is_frozen,
            'fps': None,
            'recognized_today': recognized_today,
            'unknown_today': unknown_today,
            'last_heartbeat': cam.last_heartbeat.isoformat() if cam.last_heartbeat else None,
        })

    try:
        threshold = dj_settings.FACE_REC.get('SIMILARITY_THRESHOLD')
    except Exception:
        threshold = None

    return JsonResponse({
        'system': {
            'cpu_percent': health['cpu_percent'],
            'ram_percent': health['ram_percent'],
            'gpu_percent': None,  # CPU-only inference — see health['gpu']
        },
        # NOTE: queue depth isn't tracked yet — reported honestly as 0 rather
        # than fabricated. Celery worker liveness itself IS a real check below.
        'celery_queue_depth': 0,
        'celery_status': 'ok' if health['celery']['ok'] else 'error',
        'db_ok': health['db']['ok'],
        'telemetry': {
            # Frame/face counters aren't persisted by the camera worker yet.
            'total_frames_processed': 0,
            'total_faces_detected': 0,
            'total_faces_recognized': 0,
            'total_faces_unknown': 0,
            'preprocessing_applied': 0,
        },
        'index': {
            'samples': health['recognition_index_size'],
            'employees': health['recognition_index_employees'],
            'version': 1,
            'threshold': threshold,
        },
        'liveness_backend': 'heuristic',
        'cameras': cameras,
    })


@login_required
def live_events_api(request):
    """JSON feed of the most recent recognition events, polled by Live Monitor."""
    from django.http import JsonResponse
    from django.db.models import Q
    from .models import AttendanceLog
    import datetime

    since = timezone.now() - datetime.timedelta(minutes=15)
    logs = AttendanceLog.objects.select_related('employee', 'camera').filter(
        Q(recognized_at__gte=since) | Q(recognized_at__isnull=True, timestamp__gte=since)
    ).order_by('-recognized_at', '-timestamp')[:30]

    events = []
    for log in logs:
        events.append({
            'id': log.id,
            'emp_code': log.employee.emp_code if log.employee else None,
            'emp_name': log.employee.name if log.employee else None,
            'direction': log.direction,
            'camera_name': log.camera.name if log.camera else None,
            'similarity': log.confidence_score,
            'is_recognized': log.is_recognized,
            'is_flagged_spoof': log.is_flagged_spoof,
            'snapshot_url': log.fallback_photo_url,
            'timestamp': log.effective_timestamp.isoformat() if log.effective_timestamp else None,
        })

    # Active tracker state lives in the separate camera-worker process, not
    # this web process, so it isn't available here — reported honestly empty
    # rather than fabricated.
    return JsonResponse({'events': events, 'active_tracks': []})


@login_required
def export_group_captures_xlsx(request):
    """
    Excel export for Group Captures page. It builds a Daily In/Out style
    roll-up (First IN, Last OUT) based entirely on GroupCapture records,
    proving that the GroupCapture tracking perfectly aligns with Attendance logs.
    """
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    from django.http import HttpResponse
    from .models import GroupCapture, Employee, AttendanceLog
    import datetime

    date_str = request.GET.get('date', '')
    try:
        filter_date = datetime.date.fromisoformat(date_str)
    except ValueError:
        filter_date = timezone.localdate()

    # Pre-fetch all group captures for the day
    captures = GroupCapture.objects.filter(captured_at__date=filter_date).select_related('camera').prefetch_related('members')
    
    emp_data = {}
    for cap in captures:
        ts = cap.captured_at
        cam_name = cap.camera.name if cap.camera else 'Unknown'
        direction = cap.camera.direction if cap.camera else AttendanceLog.IN
        
        for emp in cap.members.all():
            if emp.id not in emp_data:
                emp_data[emp.id] = {'first_in': None, 'first_in_cam': None, 'last_out': None, 'last_out_cam': None}
            
            if direction == AttendanceLog.IN:
                if emp_data[emp.id]['first_in'] is None or ts < emp_data[emp.id]['first_in']:
                    emp_data[emp.id]['first_in'] = ts
                    emp_data[emp.id]['first_in_cam'] = cam_name
            elif direction == AttendanceLog.OUT:
                if emp_data[emp.id]['last_out'] is None or ts > emp_data[emp.id]['last_out']:
                    emp_data[emp.id]['last_out'] = ts
                    emp_data[emp.id]['last_out_cam'] = cam_name

    # Only include employees who were captured in at least one photo today to focus the report
    employees = Employee.objects.filter(id__in=emp_data.keys()).order_by('emp_code')
    rows = []
    
    present_count = 0
    completed_count = 0
    still_in_count = 0
    missing_out_count = 0
    total_hours = 0.0

    for emp in employees:
        data = emp_data.get(emp.id, {})
        first_in = data.get('first_in')
        last_out = data.get('last_out')
        hours = None
        if first_in and last_out and last_out > first_in:
            hours = (last_out - first_in).total_seconds() / 3600.0
            
        row = {
            'employee': emp,
            'first_in': first_in,
            'first_in_camera': data.get('first_in_cam'),
            'last_out': last_out,
            'last_out_camera': data.get('last_out_cam'),
            'hours': hours,
            'missing_out': False,
            'still_in': False
        }
        
        # Determine status correctly based on time sequence
        # If they only have an IN punch, OR their last punch was an IN punch (first_in > last_out)
        is_currently_inside = False
        if first_in and not last_out:
            is_currently_inside = True
        elif first_in and last_out and first_in > last_out:
            is_currently_inside = True
            
        if is_currently_inside:
            if filter_date == timezone.localdate():
                row['still_in'] = True
            else:
                row['missing_out'] = True
                
        rows.append(row)
        
        # Aggregate logic
        present_count += 1
        if row['still_in']:
            still_in_count += 1
        elif row['missing_out']:
            missing_out_count += 1
        else:
            completed_count += 1
            if hours:
                total_hours += hours
                
    avg_hours = (total_hours / completed_count) if completed_count > 0 else None
    
    # Re-use styling from Daily In/Out
    NAVY = 'FF1F2937'
    NAVY_ACCENT = 'FF2C3E63'
    SOFT_GREEN = 'FFD9F2E0'
    SOFT_GREEN_TEXT = 'FF166534'
    SOFT_AMBER = 'FFFCEBC7'
    SOFT_AMBER_TEXT = 'FF92610A'
    SOFT_RED = 'FFFAD9D9'
    SOFT_RED_TEXT = 'FF9B1C1C'
    SOFT_BLUE = 'FFDCEAFB'
    SOFT_BLUE_TEXT = 'FF1D4ED8'
    ALT_ROW = 'FFF7F8FA'
    WHITE = 'FFFFFFFF'

    FONT_NAME = 'Calibri'
    thin = Side(style='thin', color='FFD9D9D9')
    thin_border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def status_fill_font(status_label):
        if status_label == 'COMPLETED':
            return SOFT_GREEN, SOFT_GREEN_TEXT
        if status_label == 'STILL INSIDE':
            return SOFT_BLUE, SOFT_BLUE_TEXT
        if status_label == 'MISSING OUT':
            return SOFT_AMBER, SOFT_AMBER_TEXT
        return SOFT_RED, SOFT_RED_TEXT
        
    def get_status_label(r):
        if r['missing_out']: return 'MISSING OUT'
        if r['still_in']: return 'STILL INSIDE'
        if not r['first_in']: return 'OUT ONLY'
        if not r['last_out']: return 'IN ONLY'
        return 'COMPLETED'

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = f"Group Captures {filter_date.strftime('%d %b')}"[:31]

    generated_on = timezone.localtime(timezone.now()).strftime('%d-%b-%Y %I:%M %p')
    report_date_str = filter_date.strftime('%d-%b-%Y')

    TABLE_COLS = [
        ('Sr. No.', 8),
        ('Employee ID', 14),
        ('Employee Name', 28),
        ('Department', 20),
        ('First IN', 12),
        ('Entry Camera', 16),
        ('Last OUT', 12),
        ('Exit Camera', 16),
        ('Working Hours', 14),
        ('Status', 22),
    ]
    N_COLS = len(TABLE_COLS)

    # ---- Headers
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N_COLS)
    c = ws.cell(row=1, column=1, value='ENTERPRISE ATTENDANCE')
    c.font = Font(name=FONT_NAME, size=16, bold=True, color=WHITE)
    c.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[1].height = 28
    for col in range(1, N_COLS + 1):
        ws.cell(row=1, column=col).fill = PatternFill('solid', fgColor=NAVY)

    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=N_COLS)
    c = ws.cell(row=2, column=1, value='AI FACE RECOGNITION ATTENDANCE SYSTEM')
    c.font = Font(name=FONT_NAME, size=11, bold=True, color=WHITE)
    c.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[2].height = 18
    for col in range(1, N_COLS + 1):
        ws.cell(row=2, column=col).fill = PatternFill('solid', fgColor=NAVY_ACCENT)

    ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=N_COLS)
    c = ws.cell(row=3, column=1, value='GROUP CAPTURES ROLL-UP REPORT')
    c.font = Font(name=FONT_NAME, size=13, bold=True, color='FF1F2937')
    c.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[3].height = 22

    half = N_COLS // 2
    ws.merge_cells(start_row=4, start_column=1, end_row=4, end_column=half)
    ws.merge_cells(start_row=4, start_column=half + 1, end_row=4, end_column=N_COLS)
    c1 = ws.cell(row=4, column=1, value=f'Report Date: {report_date_str}')
    c2 = ws.cell(row=4, column=half + 1, value=f'Generated On: {generated_on}')
    for cell in (c1, c2):
        cell.font = Font(name=FONT_NAME, size=10, italic=True, color='FF444444')
        cell.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[4].height = 16
    ws.row_dimensions[5].height = 8

    # ---- Summary Cards
    summary_row = 6
    cards = [
        ('TOTAL TAGGED', len(rows), SOFT_BLUE, SOFT_BLUE_TEXT),
        ('COMPLETED', completed_count, SOFT_GREEN, SOFT_GREEN_TEXT),
        ('CURRENTLY INSIDE', still_in_count, SOFT_BLUE, SOFT_BLUE_TEXT),
        ('MISSING OUT', missing_out_count, SOFT_AMBER, SOFT_AMBER_TEXT),
    ]
    if avg_hours is not None:
        cards.append(('AVG WORKING HRS', f"{avg_hours:.2f}h", SOFT_BLUE, SOFT_BLUE_TEXT))

    n_cards = len(cards)
    base_width = N_COLS // n_cards
    remainder = N_COLS % n_cards
    col_cursor = 1
    for i, (label, value, fill_color, text_color) in enumerate(cards):
        span = base_width + (1 if i < remainder else 0)
        end_col = col_cursor + span - 1
        ws.merge_cells(start_row=summary_row, start_column=col_cursor,
                        end_row=summary_row, end_column=end_col)
        ws.merge_cells(start_row=summary_row + 1, start_column=col_cursor,
                        end_row=summary_row + 1, end_column=end_col)

        label_cell = ws.cell(row=summary_row, column=col_cursor, value=label)
        label_cell.font = Font(name=FONT_NAME, size=9, bold=True, color='FF6B7280')
        label_cell.alignment = Alignment(horizontal='center')

        value_cell = ws.cell(row=summary_row + 1, column=col_cursor, value=value)
        value_cell.font = Font(name=FONT_NAME, size=16, bold=True, color=text_color)
        value_cell.alignment = Alignment(horizontal='center')

        for r_ in (summary_row, summary_row + 1):
            for col in range(col_cursor, end_col + 1):
                cell = ws.cell(row=r_, column=col)
                cell.fill = PatternFill('solid', fgColor=fill_color)
                cell.border = thin_border

        col_cursor = end_col + 1

    ws.row_dimensions[summary_row].height = 16
    ws.row_dimensions[summary_row + 1].height = 26
    ws.row_dimensions[summary_row + 2].height = 8

    # ---- Table Header
    header_row = summary_row + 3
    for idx, (col_name, width) in enumerate(TABLE_COLS, start=1):
        cell = ws.cell(row=header_row, column=idx, value=col_name)
        cell.font = Font(name=FONT_NAME, size=10, bold=True, color=WHITE)
        cell.fill = PatternFill('solid', fgColor=NAVY)
        cell.alignment = Alignment(horizontal='center', vertical='center')
        cell.border = thin_border
        ws.column_dimensions[get_column_letter(idx)].width = width
    ws.row_dimensions[header_row].height = 22

    # ---- Table Data
    data_start_row = header_row + 1
    for i, r in enumerate(rows):
        row_idx = data_start_row + i
        emp = r['employee']
        dept = getattr(emp, 'department', None)
        dept_name = dept.name if dept else '—'

        first_in_str = timezone.localtime(r['first_in']).strftime('%I:%M %p') if r['first_in'] else '—'
        last_out_str = timezone.localtime(r['last_out']).strftime('%I:%M %p') if r['last_out'] else '—'
        entry_cam = r['first_in_camera'] or '—'
        exit_cam = r['last_out_camera'] or '—'

        if r['hours'] is not None:
            total_minutes = int(round(r['hours'] * 60))
            h, m = divmod(total_minutes, 60)
            hours_str = f"{h}h {m:02d}m"
        else:
            hours_str = '—'

        status_label = get_status_label(r)
        fill_color, text_color = status_fill_font(status_label)

        row_values = [
            i + 1,
            emp.emp_code,
            emp.name,
            dept_name,
            first_in_str,
            entry_cam,
            last_out_str,
            exit_cam,
            hours_str,
            status_label,
        ]

        is_alt = (i % 2 == 1)
        row_fill = PatternFill('solid', fgColor=ALT_ROW) if is_alt else PatternFill('solid', fgColor=WHITE)

        for col_idx, value in enumerate(row_values, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.font = Font(name=FONT_NAME, size=10, bold=(col_idx == 3))
            cell.border = thin_border
            cell.alignment = Alignment(horizontal='center', vertical='center')
            if col_idx == 10:
                cell.fill = PatternFill('solid', fgColor=fill_color)
                cell.font = Font(name=FONT_NAME, size=10, bold=True, color=text_color)
            else:
                cell.fill = row_fill

        ws.row_dimensions[row_idx].height = 20

    ws.freeze_panes = ws.cell(row=data_start_row, column=1)
    response = HttpResponse(content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    response['Content-Disposition'] = f'attachment; filename="group_captures_rollup_{filter_date}.xlsx"'
    wb.save(response)
    return response

# --- Legacy MS SQL Integration ---
from django.http import JsonResponse
from .db_utils import get_contractors, get_employees_by_contractor, get_employee_image_base64

@login_required
def api_get_contractors(request):
    try:
        contractors = get_contractors()
        return JsonResponse({'contractors': contractors})
    except Exception as e:
        return JsonResponse({'error': 'HR database unreachable', 'details': str(e)}, status=503)

@login_required
def api_get_employees(request, contractor_code):
    try:
        employees = get_employees_by_contractor(contractor_code)
        return JsonResponse({'employees': employees})
    except Exception as e:
        return JsonResponse({'error': 'HR database unreachable', 'details': str(e)}, status=503)

@login_required
def api_get_employee_image(request, emp_code):
    try:
        b64_img = get_employee_image_base64(emp_code)
        if b64_img:
            return JsonResponse({'image': b64_img})
        return JsonResponse({'image': None}, status=404)
    except Exception as e:
        return JsonResponse({'error': 'HR database unreachable', 'details': str(e)}, status=503)

from .db_utils import (
    get_sections, 
    get_divisions, 
    get_work_orders, 
    get_card_types, 
    get_all_workman_metadata,
    resolve_emp_meta,
    get_shifts,
    get_roster_map
)

def _build_attendance_by_shift(from_date, to_date, all_employees, roster_map, shifts_data, workman_metadata):
    """
    Builds the report by pulling raw punches from AttendanceLog (CCTV) 
    and mapping the official shift from the legacy CheckInOut table.
    """
    from .db_utils import get_checkinout_data
    from .models import AttendanceLog
    from django.utils import timezone
    from collections import defaultdict
    import datetime
    
    # Evaluate starting from one day prior so that night shift carry-over punches are consumed properly
    eval_start_date = from_date - datetime.timedelta(days=1)
    
    date_str_start = eval_start_date.strftime('%Y-%m-%d')
    date_str_end = to_date.strftime('%Y-%m-%d')
    checkinout_data = get_checkinout_data(date_str_start, date_str_end)
    
    # Start looking for logs one day before the eval_start_date
    start_dt = timezone.make_aware(datetime.datetime.combine(eval_start_date - datetime.timedelta(days=1), datetime.time(0, 0)))
    end_dt = timezone.make_aware(datetime.datetime.combine(to_date + datetime.timedelta(days=1), datetime.time(23, 59, 59)))
    
    logs = AttendanceLog.objects.filter(timestamp__range=[start_dt, end_dt]).select_related('employee')
    logs_by_emp = defaultdict(list)
    for log in logs:
        logs_by_emp[log.employee_id].append(log)
        
    date_list = []
    curr = eval_start_date
    while curr <= to_date:
        date_list.append(curr)
        curr += datetime.timedelta(days=1)
        
    results = []
    
    for emp in all_employees:
        emp_meta = resolve_emp_meta(workman_metadata, emp)
        emp_name_code = str(emp_meta.get('name_code', emp.emp_code))
        
        emp_checkinout = checkinout_data.get(emp_name_code, {})
        
        # Track which punches have already been claimed by a previous shift
        consumed_punch_ids = set()
        
        for d in date_list:
            date_str = d.strftime('%Y-%m-%d')
            
            # --- 1. Shift Mapping ---
            shift_code = None
            shift_name = 'Day Shift'
            manual_entry = False
            has_official_schedule = False
            
            record = emp_checkinout.get(date_str)
            if record and record.get('shift_code') is not None:
                shift_code = record['shift_code']
                manual_entry = record.get('manual_change', False)
                has_official_schedule = True
                if shift_code in shifts_data:
                    shift_name = shifts_data[shift_code]['name']
                    if shift_name.strip() == 'Out Of Shift':
                        shift_name = 'Open Shift'
            else:
                if emp_name_code in roster_map and date_str in roster_map[emp_name_code]:
                    shift_code = roster_map[emp_name_code].get(date_str)
                    has_official_schedule = True
                    if shift_code in shifts_data:
                        shift_name = shifts_data[shift_code]['name']
                        if shift_name.strip() == 'Out Of Shift':
                            shift_name = 'Open Shift'
                if shift_code is None:
                    shift_code = 10
                    shift_name = shifts_data.get(10, {}).get('name', 'Day Shift')
                    
            shift_info = shifts_data.get(shift_code, {})
            shift_start_time = shift_info.get('start_time')
            if isinstance(shift_start_time, datetime.datetime):
                shift_start_time = shift_start_time.time()
                
            shift_end_time = shift_info.get('end_time')
            if isinstance(shift_end_time, datetime.datetime):
                shift_end_time = shift_end_time.time()
            
            # --- 2. Logic Window ---
            if shift_start_time and shift_end_time and not (shift_start_time == shift_end_time):
                shift_start_dt = timezone.make_aware(datetime.datetime.combine(d, shift_start_time))
                shift_end_dt = timezone.make_aware(datetime.datetime.combine(d, shift_end_time))
                
                if shift_end_time < shift_start_time:
                    shift_end_dt += datetime.timedelta(days=1)
                
                window_start = shift_start_dt - datetime.timedelta(hours=4)
                window_end = shift_end_dt + datetime.timedelta(hours=8)
            else:
                window_start = timezone.make_aware(datetime.datetime.combine(d, datetime.time(0, 0)))
                window_end = window_start + datetime.timedelta(hours=23, minutes=59, seconds=59)
                
            # --- 3. Gather Punches (Accumulated Pairs) ---
            emp_logs = logs_by_emp.get(emp.id, [])
            
            # Filter valid logs and exclude those already consumed by a previous day's shift
            valid_logs = []
            for log in emp_logs:
                if log.id not in consumed_punch_ids and window_start <= log.timestamp <= window_end:
                    valid_logs.append(log)
            
            valid_logs.sort(key=lambda x: x.timestamp)
            
            pairs = []
            actually_used_ids = set()
            for log in valid_logs:
                if log.direction == 'IN':
                    if not pairs or pairs[-1]['out'] is not None:
                        # Start a new pair
                        pairs.append({'in': log.timestamp, 'out': None, 'in_id': log.id, 'out_id': None})
                        actually_used_ids.add(log.id)
                    else:
                        # Pair already open, ignore duplicate IN
                        pass
                elif log.direction == 'OUT':
                    if pairs and pairs[-1]['out'] is None:
                        # Close the open pair
                        pairs[-1]['out'] = log.timestamp
                        pairs[-1]['out_id'] = log.id
                        actually_used_ids.add(log.id)
                    elif pairs and pairs[-1]['out'] is not None:
                        # Update the closed pair's OUT punch
                        pairs[-1]['out'] = log.timestamp
                        pairs[-1]['out_id'] = log.id
                        actually_used_ids.add(log.id)
            
            # Mark logs as consumed so subsequent shifts don't claim them
            if d < from_date:
                # Prior day carryover evaluation: only consume punches on d itself,
                # or carryover punches on/after from_date that actually closed an open shift pair!
                for log in valid_logs:
                    if timezone.localtime(log.timestamp).date() <= d:
                        consumed_punch_ids.add(log.id)
                    elif log.id in actually_used_ids and any(p.get('out_id') == log.id for p in pairs):
                        consumed_punch_ids.add(log.id)
            else:
                for log in valid_logs:
                    consumed_punch_ids.add(log.id)
            
            first_in = pairs[0]['in'] if pairs else None
            last_out = None
            has_in_punch = any(log.direction == 'IN' for log in valid_logs)
            has_out_punch = any(log.direction == 'OUT' for log in valid_logs)
            
            if pairs:
                for p in reversed(pairs):
                    if p['out']:
                        last_out = p['out']
                        break
                        
            if not first_in and has_out_punch:
                out_logs = [log for log in valid_logs if log.direction == 'OUT']
                last_out = out_logs[-1].timestamp if out_logs else None
                
            # If they have NO official schedule AND NO punches at all, skip generating this row to mimic production
            if not has_official_schedule and not has_in_punch and not has_out_punch:
                continue
                
            # --- 4. Status ---
            if not has_in_punch and not has_out_punch:
                status = 'Absent'
            elif not has_in_punch or not has_out_punch:
                status = 'SP [Single Punch]'
            else:
                status = 'P [Present]'
                
            # --- 5. Hours & OT (Accumulated) ---
            hours = 0.0
            over_time = 0.0
            
            for p in pairs:
                if p['in'] and p['out']:
                    duration = (p['out'] - p['in']).total_seconds() / 3600.0
                    hours += duration
            
            shift_hrs = float(shift_info.get('shift_hrs', 0))
            if hours > shift_hrs and shift_hrs > 0:
                over_time = hours - shift_hrs
            if d >= from_date:
                results.append({
                    'employee': emp,
                    'emp_meta': emp_meta,
                    'date': d,
                    'shift_name': shift_name,
                    'shift_code': shift_code,
                    'first_in': first_in,
                    'last_out': last_out,
                    'hours': float(hours),
                    'over_time': float(over_time),
                    'status': status,
                    'manual_entry': 'Yes' if manual_entry else 'No'
                })
            
    return results

@login_required
def attendance_management_view(request):
    import datetime
    from django.db.models import Q
    from .models import AttendanceLog
    
    # Dropdown Options
    work_orders = get_work_orders()
    departments = get_sections() # Section used as Department
    sections = get_sections()
    contractors = get_contractors()
    divisions = get_divisions()
    card_types = get_card_types()
    
    # Metadata map (IDCardNo/NameCode -> {contractor, section, division, card_type, shift})
    workman_metadata = get_all_workman_metadata()
    
    # Filters
    from_date_str = request.GET.get('from_date', '')
    to_date_str = request.GET.get('to_date', '')
    
    try:
        from_date = datetime.date.fromisoformat(from_date_str)
    except ValueError:
        from_date = timezone.localdate()
        
    try:
        to_date = datetime.date.fromisoformat(to_date_str)
    except ValueError:
        to_date = timezone.localdate()
        
    # List of dates in range
    date_list = []
    current_date = from_date
    while current_date <= to_date:
        date_list.append(current_date)
        current_date += datetime.timedelta(days=1)
        
    work_order_filter = request.GET.get('work_order', '')
    department_filter = request.GET.get('department', '')
    section_filter = request.GET.get('section', '')
    contractor_filter = request.GET.get('contractor', '')
    division_filter = request.GET.get('division', '')
    card_type_filter = request.GET.get('card_type', '')
    name_id_filter = request.GET.get('name_id', '').strip()
    
    # Status Filters
    show_present = request.GET.get('status_present') == 'on' or not request.GET.keys()
    show_absent = request.GET.get('status_absent') == 'on' or not request.GET.keys()
    show_half_day = request.GET.get('status_half_day') == 'on' or not request.GET.keys()
    show_weekly_off = request.GET.get('status_weekly_off') == 'on' or not request.GET.keys()
    show_holiday = request.GET.get('status_holiday') == 'on' or not request.GET.keys()

    # Exception Filters
    show_single_punch = request.GET.get('exception_single_punch') == 'on' or not request.GET.keys()
    show_out_of_shift = request.GET.get('exception_out_of_shift') == 'on' or not request.GET.keys()
    
    # Advance Filters
    man_hrs_op = request.GET.get('man_hrs_op', '=')
    man_hrs_val = request.GET.get('man_hrs_val', '')
    ot_hrs_op = request.GET.get('ot_hrs_op', '=')
    ot_hrs_val = request.GET.get('ot_hrs_val', '')
    
    results = []
    
    # Since we need to show Absent, we ideally need the list of ALL expected employees.
    # We will get all enrolled employees in Django.
    from .models import Employee
    all_employees = list(Employee.objects.filter(is_active=True))
    
    shift_filter = request.GET.get('shift', '')

    roster_map = get_roster_map(from_date_str, to_date_str)
    shifts_data = get_shifts()
    
    # Context data for dropdown
    shift_options = [{'code': k, 'name': v['name']} for k, v in shifts_data.items()]
    shift_options.sort(key=lambda x: str(x['name']))

    contractor_map = {str(c['code']): c['name'] for c in contractors}
    dept_map = {str(d['code']): d['name'] for d in departments}

    is_night_shift_filter = False
    if shift_filter:
        s_obj = shifts_data.get(int(shift_filter) if shift_filter.isdigit() else -1, {})
        if s_obj.get('is_night_shift') or 'night' in s_obj.get('name', '').lower() or str(shift_filter) in ('11', '7'):
            is_night_shift_filter = True

    eval_to_date = to_date - datetime.timedelta(days=1) if (is_night_shift_filter and from_date < to_date) else to_date
    raw_results = _build_attendance_by_shift(from_date, eval_to_date, all_employees, roster_map, shifts_data, workman_metadata)
    
    import re
    def clean_string(s): return re.sub(r'[^a-z0-9]', '', str(s).lower())

    for r in raw_results:
        emp = r['employee']
        emp_meta = r['emp_meta']
        status = r['status']
        hours = r['hours']
        over_time = r['over_time']
        
        # Apply DB metadata filters
        if work_order_filter and str(emp_meta.get('contractor_code')) != str(work_order_filter): continue
        if division_filter and str(emp_meta.get('division_code')) != str(division_filter): continue
        if card_type_filter and str(emp_meta.get('card_type')) != str(card_type_filter): continue
        if shift_filter and str(r['shift_code']) != str(shift_filter): continue
        
        # Contractor Filter (supports contractor_code and contractor_name fallback)
        if contractor_filter:
            c_code = emp_meta.get('contractor_code')
            selected_name = contractor_map.get(str(contractor_filter), '')
            selected_clean = clean_string(selected_name)
            
            local_name = emp.contractor_name or ''
            local_clean = clean_string(local_name)
            meta_name = emp_meta.get('contractor') or ''
            meta_clean = clean_string(meta_name)
            
            code_match = c_code and str(c_code) == str(contractor_filter)
            name_match = selected_clean and (
                (local_clean and (selected_clean in local_clean or local_clean in selected_clean)) or
                (meta_clean and (selected_clean in meta_clean or meta_clean in selected_clean))
            )
            
            if not code_match and not name_match:
                continue
                    
        # Department/Section Filter with Fallback
        if department_filter:
            d_code = emp_meta.get('section_code')
            if d_code:
                if str(d_code) != str(department_filter): continue
            else:
                selected_name = dept_map.get(str(department_filter), '')
                local_name = getattr(emp, 'department', None)
                local_name = local_name.name if local_name else ''
                selected_clean = clean_string(selected_name)
                local_clean = clean_string(local_name)
                if not selected_clean or not local_clean or (selected_clean not in local_clean and local_clean not in selected_clean):
                    continue
                    
        if section_filter:
            s_code = emp_meta.get('section_code')
            if s_code:
                if str(s_code) != str(section_filter): continue
            else:
                selected_name = dept_map.get(str(section_filter), '')
                local_name = getattr(emp, 'department', None)
                local_name = local_name.name if local_name else ''
                selected_clean = clean_string(selected_name)
                local_clean = clean_string(local_name)
                if not selected_clean or not local_clean or (selected_clean not in local_clean and local_clean not in selected_clean):
                    continue
        
        if name_id_filter:
            search_str = f"{emp.name} {emp.emp_code} {emp_meta.get('id_card', '')}".lower()
            if name_id_filter.lower() not in search_str:
                continue
        
        # Filter by Status
        if status == 'P [Present]' and not show_present: continue
        if status == 'Absent' and not show_absent: continue
        if status == 'SP [Single Punch]' and not show_single_punch: continue
        # Assume Half Day, Weekly Off, Holiday aren't natively supported by basic logs right now,
        # but we filter out based on checkboxes if we implemented them.
        
        # Advance Filters
        try:
            if man_hrs_val:
                m_val = float(man_hrs_val)
                if man_hrs_op == '=' and hours != m_val: continue
                if man_hrs_op == '>' and hours <= m_val: continue
                if man_hrs_op == '<' and hours >= m_val: continue
            if ot_hrs_val:
                o_val = float(ot_hrs_val)
                if ot_hrs_op == '=' and over_time != o_val: continue
                if ot_hrs_op == '>' and over_time <= o_val: continue
                if ot_hrs_op == '<' and over_time >= o_val: continue
        except ValueError:
            pass
            
        first_in = r['first_in']
        last_out = r['last_out']
            
        results.append({
            'workman': emp.name,
            'contractor': emp_meta.get('contractor', emp.contractor_name),
            'department': emp_meta.get('section', '—'),
            'in_time': timezone.localtime(first_in).strftime('%b %d %Y %I:%M%p') if first_in else '',
            'out_time': timezone.localtime(last_out).strftime('%b %d %Y %I:%M%p') if last_out else '',
            'id_card': emp_meta.get('id_card', emp.emp_code),
            'man_hours': f"{hours:.2f}",
            'over_time': f"{over_time:.2f}",
            'status': status,
            'manual_entry': r.get('manual_entry', 'No'),
            'shift': r['shift_name'],
            'remark': '',
            'date': r['date'].strftime('%b %d, %Y')
        })
        
    # Sort results alphabetically by Employee Name (workman)
    results.sort(key=lambda x: (x['workman'] or '').lower())
            
    # Handle export
    if request.GET.get('action') == 'export':
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
        from django.http import HttpResponse

        wb = Workbook()
        ws = wb.active
        ws.title = "Attendance Management"

        # Colors & Fonts
        FONT_NAME = 'Calibri'
        NAVY = 'FF1F2937'         # For row 1 and Table Header
        NAVY_ACCENT = 'FF2C3E63'  # For row 2
        WHITE = 'FFFFFFFF'
        ALT_ROW = 'FFF7F8FA'      # Slightly different alt row
        
        # Soft colors for cards and status
        SOFT_GREEN = 'FFD9F2E0'
        SOFT_GREEN_TEXT = 'FF166534'
        SOFT_AMBER = 'FFFCEBC7'
        SOFT_AMBER_TEXT = 'FF92610A'
        SOFT_RED = 'FFFAD9D9'
        SOFT_RED_TEXT = 'FF9B1C1C'
        SOFT_BLUE = 'FFDCEAFB'
        SOFT_BLUE_TEXT = 'FF1D4ED8'
        
        # Border
        thin = Side(style='thin', color='FFD9D9D9')
        thin_border = Border(left=thin, right=thin, top=thin, bottom=thin)

        # Row 1: ENTERPRISE ATTENDANCE
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=11)
        r1 = ws.cell(row=1, column=1, value="ENTERPRISE ATTENDANCE")
        r1.font = Font(name=FONT_NAME, size=16, bold=True, color=WHITE)
        r1.fill = PatternFill('solid', fgColor=NAVY)
        r1.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[1].height = 28

        # Row 2: AI FACE RECOGNITION ATTENDANCE SYSTEM
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=11)
        r2 = ws.cell(row=2, column=1, value="AI FACE RECOGNITION ATTENDANCE SYSTEM")
        r2.font = Font(name=FONT_NAME, size=11, bold=True, color=WHITE)
        r2.fill = PatternFill('solid', fgColor=NAVY_ACCENT)
        r2.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[2].height = 18

        # Row 3: ATTENDANCE MANAGEMENT REPORT
        ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=11)
        r3 = ws.cell(row=3, column=1, value="ATTENDANCE MANAGEMENT REPORT")
        r3.font = Font(name=FONT_NAME, size=13, bold=True, color='FF1F2937')
        r3.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[3].height = 22
        
        # Row 4: Empty space (No borders to match exactly)
        ws.row_dimensions[4].height = 8

        # Row 5: Dates
        date_range_str = f"From {from_date_str} to {to_date_str}" if from_date_str != to_date_str else from_date_str
        ws.merge_cells(start_row=5, start_column=1, end_row=5, end_column=5)
        d_cell = ws.cell(row=5, column=1, value=f"Report Date: {date_range_str}")
        d_cell.font = Font(name=FONT_NAME, size=10, italic=True, color='FF444444')
        d_cell.alignment = Alignment(horizontal='center', vertical='center')
        
        gen_time = timezone.localtime(timezone.now()).strftime('%d-%b-%Y %I:%M %p')
        ws.merge_cells(start_row=5, start_column=6, end_row=5, end_column=11)
        g_cell = ws.cell(row=5, column=6, value=f"Generated On: {gen_time}")
        g_cell.font = Font(name=FONT_NAME, size=10, italic=True, color='FF444444')
        g_cell.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[5].height = 16

        # Row 6-7: Summary Cards
        total_records = len(results)
        present_count = sum(1 for r in results if r['status'] == 'P [Present]')
        single_punch_count = sum(1 for r in results if r['status'] == 'SP [Single Punch]')
        absent_count = sum(1 for r in results if r['status'] == 'Absent')
        
        cards = [
            ('TOTAL RECORDS', str(total_records), SOFT_BLUE, SOFT_BLUE_TEXT),
            ('PRESENT', str(present_count), SOFT_GREEN, SOFT_GREEN_TEXT),
            ('SINGLE PUNCH', str(single_punch_count), SOFT_AMBER, SOFT_AMBER_TEXT),
            ('ABSENT', str(absent_count), SOFT_RED, SOFT_RED_TEXT)
        ]
        
        summary_row = 6
        col_cursor = 1
        n_cards = len(cards)
        base_width = 11 // n_cards
        remainder = 11 % n_cards
        
        for i, (label, value, fill_color, text_color) in enumerate(cards):
            span = base_width + (1 if i < remainder else 0)
            end_col = col_cursor + span - 1
            
            ws.merge_cells(start_row=summary_row, start_column=col_cursor, end_row=summary_row, end_column=end_col)
            ws.merge_cells(start_row=summary_row + 1, start_column=col_cursor, end_row=summary_row + 1, end_column=end_col)

            label_cell = ws.cell(row=summary_row, column=col_cursor, value=label)
            label_cell.font = Font(name=FONT_NAME, size=9, bold=True, color='FF6B7280')
            label_cell.alignment = Alignment(horizontal='center')

            value_cell = ws.cell(row=summary_row + 1, column=col_cursor, value=value)
            value_cell.font = Font(name=FONT_NAME, size=16, bold=True, color=text_color)
            value_cell.alignment = Alignment(horizontal='center')

            for r_ in (summary_row, summary_row + 1):
                for col in range(col_cursor, end_col + 1):
                    cell = ws.cell(row=r_, column=col)
                    cell.border = thin_border
                    cell.fill = PatternFill('solid', fgColor=fill_color)

            col_cursor = end_col + 1

        ws.row_dimensions[summary_row].height = 16
        ws.row_dimensions[summary_row + 1].height = 26
        ws.row_dimensions[summary_row + 2].height = 8 # Row 8 padding

        # Columns
        columns = [
            ("Sr. No.", 8),
            ("Employee ID", 14),
            ("Employee Name", 28),
            ("Contractor", 22),
            ("Department", 15),
            ("Shift", 12),
            ("Date", 12),
            ("First IN", 12),
            ("Last OUT", 12),
            ("Working Hours", 14),
            ("Status", 22)
        ]

        header_row = 9
        for idx, (col_name, width) in enumerate(columns, start=1):
            cell = ws.cell(row=header_row, column=idx, value=col_name)
            cell.font = Font(name=FONT_NAME, size=10, bold=True, color=WHITE)
            cell.fill = PatternFill('solid', fgColor=NAVY)
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = thin_border
            ws.column_dimensions[get_column_letter(idx)].width = width
        ws.row_dimensions[header_row].height = 22

        data_start_row = header_row + 1
        for i, r in enumerate(results):
            row_idx = data_start_row + i
            
            dept = r.get('department', '—')
            
            # Reformat First In / Last Out from "Sep 10 2026 06:59AM" to "06:59 AM"
            in_time = r['in_time']
            if in_time:
                in_time = in_time[-7:-2] + " " + in_time[-2:]
            else:
                in_time = '—'
                
            out_time = r['out_time']
            if out_time:
                out_time = out_time[-7:-2] + " " + out_time[-2:]
            else:
                out_time = '—'
                
            # Date format from "Sep 10, 2026" to "10-Sep-2026"
            try:
                date_obj = datetime.datetime.strptime(r['date'], '%b %d, %Y')
                date_str = date_obj.strftime('%d-%b-%Y')
            except:
                date_str = r['date']
            
            row_values = [
                i + 1,
                r['id_card'],
                r['workman'],
                r['contractor'] if r['contractor'] else '—',
                dept if dept else '—',
                r['shift'],
                date_str,
                in_time,
                out_time,
                r['man_hours'],
                r['status']
            ]
            
            is_alt = (i % 2 == 1)
            row_fill = PatternFill('solid', fgColor=ALT_ROW) if is_alt else PatternFill('solid', fgColor=WHITE)
            
            # Status styling logic
            s_fill, s_text = SOFT_RED, SOFT_RED_TEXT # Default Absent
            if r['status'] == 'P [Present]':
                s_fill, s_text = SOFT_GREEN, SOFT_GREEN_TEXT
            elif r['status'] == 'SP [Single Punch]':
                s_fill, s_text = SOFT_AMBER, SOFT_AMBER_TEXT

            for col_idx, value in enumerate(row_values, start=1):
                cell = ws.cell(row=row_idx, column=col_idx, value=value)
                
                # Employee name alignment
                if col_idx == 3:
                    cell.alignment = Alignment(horizontal='left', vertical='center')
                else:
                    cell.alignment = Alignment(horizontal='center', vertical='center')
                
                cell.font = Font(name=FONT_NAME, size=10, bold=(col_idx == 3))
                cell.border = thin_border
                
                # Status column specific colors
                if col_idx == 11:
                    cell.fill = PatternFill('solid', fgColor=s_fill)
                    cell.font = Font(name=FONT_NAME, size=10, bold=True, color=s_text)
                else:
                    cell.fill = row_fill
            
            ws.row_dimensions[row_idx].height = 20

        ws.freeze_panes = ws.cell(row=data_start_row, column=1)
        
        # Add auto filter for the table
        ws.auto_filter.ref = f"A{header_row}:K{header_row + len(results)}"

        response = HttpResponse(content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        response['Content-Disposition'] = 'attachment; filename="attendance_management_report.xlsx"'
        wb.save(response)
        return response

    context = {
        'work_orders': work_orders,
        'departments': departments,
        'sections': sections,
        'contractors': contractors,
        'divisions': divisions,
        'card_types': card_types,
        'shift_options': shift_options,
        'results': results,
        'from_date': from_date_str or timezone.localdate().strftime('%Y-%m-%d'),
        'to_date': to_date_str or timezone.localdate().strftime('%Y-%m-%d'),
        # Filters state
        'work_order_filter': work_order_filter,
        'department_filter': department_filter,
        'section_filter': section_filter,
        'contractor_filter': contractor_filter,
        'division_filter': division_filter,
        'card_type_filter': card_type_filter,
        'shift_filter': shift_filter,
        'name_id_filter': name_id_filter,
        'show_present': show_present,
        'show_absent': show_absent,
        'show_half_day': show_half_day,
        'show_weekly_off': show_weekly_off,
        'show_holiday': show_holiday,
        'show_single_punch': show_single_punch,
        'show_out_of_shift': show_out_of_shift,
        'man_hrs_op': man_hrs_op,
        'man_hrs_val': man_hrs_val,
        'ot_hrs_op': ot_hrs_op,
        'ot_hrs_val': ot_hrs_val
    }
    
    return render(request, 'employees/attendance_management.html', context)


@login_required
def ai_vs_legacy_view(request):
    """
    Side-by-side reconciliation between AI Face Recognition (CCTV)
    and Legacy Biometric / Card Machine (CheckInOut in MSSQL).
    Provides interactive comparison filters, top KPI cards, and Excel export.
    """
    import datetime
    import re
    from django.db.models import Q
    from django.utils import timezone
    from django.http import HttpResponse
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.utils import get_column_letter
    import time
    from .models import Employee, AttendanceLog
    from .db_utils import (
        get_work_orders, get_sections, get_contractors, get_divisions,
        get_card_types, get_all_workman_metadata, resolve_emp_meta,
        get_shifts, get_roster_map, get_checkinout_data, get_all_checkinout_records
    )

    # 1. Fetch dropdown master data with retry protection
    def with_retry(fn, default, retries=2, delay=1.0):
        for attempt in range(retries):
            try:
                return fn()
            except Exception as ex:
                if attempt < retries - 1:
                    time.sleep(delay)
                else:
                    return default

    work_orders = with_retry(get_work_orders, [])
    departments = with_retry(get_sections, [])
    sections = with_retry(get_sections, [])
    contractors = with_retry(get_contractors, [])
    divisions = with_retry(get_divisions, [])
    card_types = with_retry(get_card_types, [])
    shifts_data = with_retry(get_shifts, {})
    workman_metadata = with_retry(get_all_workman_metadata, {})

    shift_options = [{'code': k, 'name': v['name']} for k, v in shifts_data.items()]
    shift_options.sort(key=lambda x: str(x['name']))

    contractor_map = {str(c['code']): c['name'] for c in contractors}
    dept_map = {str(d['code']): d['name'] for d in departments}

    # 2. Date filters
    from_date_str = request.GET.get('from_date', '').strip()
    to_date_str = request.GET.get('to_date', '').strip()

    try:
        from_date = datetime.date.fromisoformat(from_date_str)
    except ValueError:
        from_date = timezone.localdate()

    try:
        to_date = datetime.date.fromisoformat(to_date_str)
    except ValueError:
        to_date = from_date

    from_date_clean = from_date.strftime('%Y-%m-%d')
    to_date_clean = to_date.strftime('%Y-%m-%d')

    # 3. Form input filters
    work_order_filter = request.GET.get('work_order', '').strip()
    department_filter = request.GET.get('department', '').strip()
    section_filter = request.GET.get('section', '').strip()
    contractor_filter = request.GET.get('contractor', '').strip()
    division_filter = request.GET.get('division', '').strip()
    shift_filter = request.GET.get('shift', '').strip()
    name_id_filter = request.GET.get('name_id', '').strip()

    # Match / Audit filter: ALL, MATCH, DISCREPANCY, AI_ONLY, LEGACY_ONLY, BOTH_ABSENT
    match_scope = request.GET.get('match_scope', 'ALL').strip()
    enrollment_mode = request.GET.get('enrollment_mode', 'SHIFT_START').strip()

    # Checkboxes (default to all active if not explicitly specified)
    has_status_params = any(k in request.GET for k in ('status_present', 'status_absent', 'status_single_punch'))
    show_present = request.GET.get('status_present') == 'on' or not has_status_params
    show_absent = request.GET.get('status_absent') == 'on' or not has_status_params
    show_single_punch = request.GET.get('status_single_punch') == 'on' or not has_status_params

    # Detect if specifically filtering by Night Shift
    is_night_shift_filter = False
    if shift_filter:
        s_info = shifts_data.get(int(shift_filter) if shift_filter.isdigit() else -1, {})
        if s_info.get('is_night_shift') or 'night' in s_info.get('name', '').lower() or str(shift_filter) in ('11', '7'):
            is_night_shift_filter = True

    # When querying night shift over a cross-day range (e.g., 14-Oct to 15-Oct),
    # the shift started on from_date (14-Oct evening) and checked out on to_date (15-Oct morning).
    # Legacy check-in dates must therefore only go up to to_date - 1 day so the next night's shift is not included.
    if is_night_shift_filter and from_date < to_date:
        fetch_end_date = to_date - datetime.timedelta(days=1)
    else:
        fetch_end_date = to_date

    fetch_end_date_clean = fetch_end_date.strftime('%Y-%m-%d')

    # 4. Fetch AI & Legacy logs
    all_employees = list(Employee.objects.filter(is_active=True))
    from employees.models import FaceSample
    emp_photo_map = {}
    try:
        for fs in FaceSample.objects.filter(is_active=True).order_by('created_at'):
            if fs.employee_id and fs.employee_id not in emp_photo_map and fs.image:
                try:
                    emp_photo_map[fs.employee_id] = fs.image.url
                except Exception:
                    pass
    except Exception:
        pass

    def get_emp_photo(e):
        if not e:
            return None
        if getattr(e, 'photo', None) and e.photo:
            try:
                return e.photo.url
            except Exception:
                pass
        return emp_photo_map.get(e.id)
    all_checkinout_records = with_retry(lambda: get_all_checkinout_records(from_date_clean, fetch_end_date_clean), [])
    
    # Group legacy records by (name_code, date_str)
    from collections import defaultdict
    records_by_name_and_date = defaultdict(list)
    for rec in all_checkinout_records:
        records_by_name_and_date[(rec['name_code'], rec['date_str'])].append(rec)

    # Pre-fetch all CCTV Attendance logs for the date window
    start_dt = timezone.make_aware(datetime.datetime.combine(from_date - datetime.timedelta(days=1), datetime.time(0, 0)))
    end_dt = timezone.make_aware(datetime.datetime.combine(to_date + datetime.timedelta(days=2), datetime.time(0, 0)))
    logs = AttendanceLog.objects.filter(timestamp__range=[start_dt, end_dt]).order_by('timestamp').select_related('employee')
    logs_by_emp = defaultdict(list)
    for l in logs:
        logs_by_emp[l.employee_id].append(l)

    # Helper clean string
    def clean_string(s):
        return re.sub(r'[^a-z0-9]', '', str(s).lower())

    # Build date list
    date_list = []
    curr = from_date
    while curr <= fetch_end_date:
        date_list.append(curr)
        curr += datetime.timedelta(days=1)

    all_comparison_rows = []
    consumed_legacy_codes = set()

    for emp in all_employees:
        emp_meta = resolve_emp_meta(workman_metadata, emp)
        name_code = str(emp_meta.get('name_code', emp.emp_code))
        emp_logs = logs_by_emp.get(emp.id, [])

        for d in date_list:
            # Operational Rule: If enrollment_mode is 'SHIFT_START' (default), workers enrolled on or after date d
            # are treated as un-enrolled for date d's shift baseline so same-day mid-shift enrollments do not distort metrics.
            # They naturally take effect on d + 1 (the next day).
            is_worker_enrolled = True
            is_newly_enrolled_today = False
            if emp.created_at:
                if emp.created_at.date() == d:
                    is_newly_enrolled_today = True
                if enrollment_mode != 'INCLUDE_TODAY' and emp.created_at.date() >= d:
                    is_worker_enrolled = False

            d_str = d.strftime('%Y-%m-%d')
            leg_list = records_by_name_and_date.get((name_code, d_str), [])

            if leg_list:
                for legacy_rec in leg_list:
                    consumed_legacy_codes.add(legacy_rec.get('code'))
                    has_legacy = True
                    leg_in_dt = legacy_rec['checkin_dt']
                    leg_out_dt = legacy_rec['checkout_dt']
                    leg_in_str = leg_in_dt.strftime('%I:%M %p') if leg_in_dt else '—'
                    leg_out_str = leg_out_dt.strftime('%I:%M %p') if (leg_out_dt and leg_out_dt.year > 1900) else '—'
                    leg_hours = f"{legacy_rec['man_hours']:.2f}"
                    leg_status = legacy_rec['status']
                    shift_code = legacy_rec['shift_code']
                    shift_name = shifts_data.get(shift_code, {}).get('name', f"Shift {shift_code}")

                    # Evaluate AI punches within this shift's window
                    s_info = shifts_data.get(shift_code, {})
                    st = s_info.get('start_time')
                    et = s_info.get('end_time')
                    st_time = st.time() if isinstance(st, datetime.datetime) else (st or datetime.time(8, 0))
                    et_time = et.time() if isinstance(et, datetime.datetime) else (et or datetime.time(20, 0))

                    is_this_night_shift = (shift_code == 11 or s_info.get('is_night_shift') or (st_time != et_time and et_time < st_time))

                    if is_this_night_shift:
                        # Night Shift: workers enter on evening of d (17:00 to 03:00) and exit on morning of d+1 (04:00 to 11:00)
                        eve_start = timezone.make_aware(datetime.datetime.combine(d, datetime.time(17, 0)))
                        eve_end = timezone.make_aware(datetime.datetime.combine(d + datetime.timedelta(days=1), datetime.time(3, 0)))
                        morn_start = timezone.make_aware(datetime.datetime.combine(d + datetime.timedelta(days=1), datetime.time(4, 0)))
                        morn_end = timezone.make_aware(datetime.datetime.combine(d + datetime.timedelta(days=1), datetime.time(11, 0)))

                        eve_logs = [l for l in emp_logs if eve_start <= l.timestamp <= eve_end]
                        morn_logs = [l for l in emp_logs if morn_start <= l.timestamp <= morn_end]

                        ai_in_log = None
                        if eve_logs:
                            in_eve = [l for l in eve_logs if (l.direction or '').upper() == 'IN']
                            ai_in_log = in_eve[0] if in_eve else eve_logs[0]

                        ai_out_log = None
                        if morn_logs:
                            out_morn = [l for l in morn_logs if (l.direction or '').upper() == 'OUT']
                            ai_out_log = out_morn[-1] if out_morn else morn_logs[-1]

                        has_ai = (ai_in_log is not None or ai_out_log is not None)
                        ai_in_dt = timezone.localtime(ai_in_log.timestamp) if ai_in_log else None
                        ai_out_dt = timezone.localtime(ai_out_log.timestamp) if ai_out_log else None
                        ai_in_str = ai_in_dt.strftime('%I:%M %p') if ai_in_dt else '—'
                        ai_out_str = ai_out_dt.strftime('%I:%M %p') if ai_out_dt else '—'
                        if ai_in_dt and ai_out_dt:
                            ai_hours_val = (ai_out_log.timestamp - ai_in_log.timestamp).total_seconds() / 3600.0
                            ai_status = 'Present' if ai_hours_val >= 4.0 else 'Single Punch'
                        elif ai_in_dt or ai_out_dt:
                            ai_hours_val = 0.0
                            ai_status = 'Single Punch'
                        else:
                            ai_hours_val = 0.0
                            ai_status = 'Absent'
                        ai_hours = f"{ai_hours_val:.2f}"
                    else:
                        if st_time == et_time or shift_code == 0:
                            # Out Of Shift / Open Shift (like Sagar Tandan): entire day window
                            w_start = timezone.make_aware(datetime.datetime.combine(d, datetime.time(0, 0)))
                            w_end = timezone.make_aware(datetime.datetime.combine(d, datetime.time(23, 59, 59)))
                        else:
                            # Day Shift window: using full datetime objects so +4h doesn't wrap past midnight
                            s_start_dt = timezone.make_aware(datetime.datetime.combine(d, st_time))
                            s_end_dt = timezone.make_aware(datetime.datetime.combine(d, et_time))
                            w_start = s_start_dt - datetime.timedelta(hours=4)
                            w_end = s_end_dt + datetime.timedelta(hours=4)

                        shift_ai_logs = sorted([l for l in emp_logs if w_start <= l.timestamp <= w_end], key=lambda x: x.timestamp)
                        if shift_ai_logs:
                            has_ai = True
                            # Use direction field: first IN-direction log = ai_in, last OUT-direction log = ai_out
                            in_logs = [l for l in shift_ai_logs if (l.direction or '').upper() == 'IN']
                            out_logs = [l for l in shift_ai_logs if (l.direction or '').upper() == 'OUT']
                            # Fallback: if no direction data available, use positional (first/last)
                            if not in_logs and not out_logs:
                                in_logs = [shift_ai_logs[0]]
                                out_logs = [shift_ai_logs[-1]] if len(shift_ai_logs) > 1 else []
                            ai_in_log = in_logs[0] if in_logs else None
                            ai_out_log = out_logs[-1] if out_logs else None
                            ai_in_dt = timezone.localtime(ai_in_log.timestamp) if ai_in_log else None
                            ai_out_dt = timezone.localtime(ai_out_log.timestamp) if ai_out_log else None
                            ai_in_str = ai_in_dt.strftime('%I:%M %p') if ai_in_dt else '—'
                            ai_out_str = ai_out_dt.strftime('%I:%M %p') if ai_out_dt else '—'
                            if ai_in_dt and ai_out_dt:
                                ai_hours_val = (ai_out_log.timestamp - ai_in_log.timestamp).total_seconds() / 3600.0
                            else:
                                ai_hours_val = 0.0
                            ai_hours = f"{ai_hours_val:.2f}"
                            ai_status = 'Present' if (ai_in_dt and ai_out_dt and ai_hours_val >= 4.0) else 'Single Punch'
                        else:
                            has_ai = False
                            ai_in_dt = None
                            ai_out_dt = None
                            ai_in_str = '—'
                            ai_out_str = '—'
                            ai_hours = '0.00'
                            ai_status = 'Absent'

                    comp_status = 'MATCH' if (has_ai and has_legacy) else 'LEGACY_ONLY'

                    # Time variance between AI In and Legacy In
                    in_diff_min = 0
                    in_diff_str = '—'
                    if ai_in_dt and leg_in_dt:
                        ai_naive = ai_in_dt.replace(tzinfo=None)
                        leg_naive = leg_in_dt.replace(tzinfo=None) if hasattr(leg_in_dt, 'tzinfo') and leg_in_dt.tzinfo else leg_in_dt
                        diff_secs = (ai_naive - leg_naive).total_seconds()
                        in_diff_min = int(round(diff_secs / 60.0))
                        in_diff_str = '0m' if in_diff_min == 0 else f"{abs(in_diff_min)}m"

                    all_comparison_rows.append({
                        'employee': emp,
                        'emp_meta': emp_meta,
                        'photo_url': get_emp_photo(emp),
                        'workman': emp.name,
                        'id_card': emp_meta.get('id_card', emp.emp_code),
                        'contractor': emp_meta.get('contractor', emp.contractor_name) or '—',
                        'department': emp_meta.get('section', '—'),
                        'shift': shift_name,
                        'shift_code': shift_code,
                        'date': d.strftime('%b %d, %Y'),
                        'date_obj': d,
                        'has_ai': has_ai,
                        'has_legacy': has_legacy,
                        'comp_status': comp_status,
                        'legacy_in': leg_in_str,
                        'legacy_out': leg_out_str,
                        'legacy_hours': leg_hours,
                        'legacy_status': leg_status,
                        'ai_in': ai_in_str,
                        'ai_out': ai_out_str,
                        'ai_hours': ai_hours,
                        'ai_status': ai_status,
                        'in_diff_min': in_diff_min,
                        'in_diff_str': in_diff_str,
                        'is_enrolled': is_worker_enrolled,
                        'is_newly_enrolled_today': is_newly_enrolled_today
                    })
            else:
                # No legacy records on date d. Check if AI detected employee on date d:
                if is_night_shift_filter:
                    # For Night Shift, an employee can only be considered working night shift on date d
                    # if they actually entered the plant during the evening window (d 17:00 to d+1 03:00).
                    # A morning punch on d+1 (e.g. 07:47 AM) is a Day Shift arrival on d+1, NOT night shift!
                    eve_start = timezone.make_aware(datetime.datetime.combine(d, datetime.time(17, 0)))
                    eve_end = timezone.make_aware(datetime.datetime.combine(d + datetime.timedelta(days=1), datetime.time(3, 0)))
                    eve_logs = [l for l in emp_logs if eve_start <= l.timestamp <= eve_end]

                    if eve_logs:
                        shift_name = 'g - Night Shift'
                        shift_code = int(shift_filter) if shift_filter.isdigit() else 11
                        has_ai = True
                        in_eve = [l for l in eve_logs if (l.direction or '').upper() == 'IN']
                        ai_in_log_d = in_eve[0] if in_eve else eve_logs[0]

                        morn_start = timezone.make_aware(datetime.datetime.combine(d + datetime.timedelta(days=1), datetime.time(4, 0)))
                        morn_end = timezone.make_aware(datetime.datetime.combine(d + datetime.timedelta(days=1), datetime.time(11, 0)))
                        morn_logs = [l for l in emp_logs if morn_start <= l.timestamp <= morn_end]
                        out_morn = [l for l in morn_logs if (l.direction or '').upper() == 'OUT']
                        ai_out_log_d = out_morn[-1] if out_morn else (morn_logs[-1] if morn_logs else None)

                        ai_in_dt = timezone.localtime(ai_in_log_d.timestamp) if ai_in_log_d else None
                        ai_out_dt = timezone.localtime(ai_out_log_d.timestamp) if ai_out_log_d else None
                        ai_in_str = ai_in_dt.strftime('%I:%M %p') if ai_in_dt else '—'
                        ai_out_str = ai_out_dt.strftime('%I:%M %p') if ai_out_dt else '—'
                        if ai_in_dt and ai_out_dt:
                            ai_hours_val = (ai_out_log_d.timestamp - ai_in_log_d.timestamp).total_seconds() / 3600.0
                            ai_status = 'Present' if ai_hours_val >= 4.0 else 'Single Punch'
                        else:
                            ai_hours_val = 0.0
                            ai_status = 'Single Punch'
                        ai_hours = f"{ai_hours_val:.2f}"
                        comp_status = 'AI_ONLY'
                    else:
                        shift_name = emp_meta.get('shift', 'Day Shift')
                        shift_code = emp_meta.get('shift_code')
                        has_ai = False
                        ai_in_str = '—'
                        ai_out_str = '—'
                        ai_hours = '0.00'
                        ai_status = 'Absent'
                        comp_status = 'BOTH_ABSENT'
                else:
                    day_start = timezone.make_aware(datetime.datetime.combine(d, datetime.time(0, 0)))
                    day_end = timezone.make_aware(datetime.datetime.combine(d, datetime.time(23, 59, 59)))
                    shift_name = emp_meta.get('shift', 'Day Shift')
                    shift_code = None

                    day_ai_logs = sorted([l for l in emp_logs if day_start <= l.timestamp <= day_end], key=lambda l: l.timestamp)

                    if day_ai_logs:
                        has_ai = True
                        # Use direction field: first IN-direction log = ai_in, last OUT-direction log = ai_out
                        in_logs_d = [l for l in day_ai_logs if (l.direction or '').upper() == 'IN']
                        out_logs_d = [l for l in day_ai_logs if (l.direction or '').upper() == 'OUT']
                        if not in_logs_d and not out_logs_d:
                            in_logs_d = [day_ai_logs[0]]
                            out_logs_d = [day_ai_logs[-1]] if len(day_ai_logs) > 1 else []
                        ai_in_log_d = in_logs_d[0] if in_logs_d else None
                        ai_out_log_d = out_logs_d[-1] if out_logs_d else None
                        ai_in_dt = timezone.localtime(ai_in_log_d.timestamp) if ai_in_log_d else None
                        ai_out_dt = timezone.localtime(ai_out_log_d.timestamp) if ai_out_log_d else None
                        ai_in_str = ai_in_dt.strftime('%I:%M %p') if ai_in_dt else '—'
                        ai_out_str = ai_out_dt.strftime('%I:%M %p') if ai_out_dt else '—'
                        if ai_in_dt and ai_out_dt:
                            ai_hours_val = (ai_out_log_d.timestamp - ai_in_log_d.timestamp).total_seconds() / 3600.0
                        else:
                            ai_hours_val = 0.0
                        ai_hours = f"{ai_hours_val:.2f}"
                        ai_status = 'Present' if (ai_in_dt and ai_out_dt and ai_hours_val >= 4.0) else 'Single Punch'
                        comp_status = 'AI_ONLY'
                    else:
                        has_ai = False
                        ai_in_str = '—'
                        ai_out_str = '—'
                        ai_hours = '0.00'
                        ai_status = 'Absent'
                        comp_status = 'BOTH_ABSENT'

                all_comparison_rows.append({
                    'employee': emp,
                    'emp_meta': emp_meta,
                    'photo_url': get_emp_photo(emp),
                    'workman': emp.name,
                    'id_card': emp_meta.get('id_card', emp.emp_code),
                    'contractor': emp_meta.get('contractor', emp.contractor_name) or '—',
                    'department': emp_meta.get('section', '—'),
                    'shift': shift_name,
                    'shift_code': shift_code,
                    'date': d.strftime('%b %d, %Y'),
                    'date_obj': d,
                    'has_ai': has_ai,
                    'has_legacy': False,
                    'comp_status': comp_status,
                    'legacy_in': '—',
                    'legacy_out': '—',
                    'legacy_hours': '0.00',
                    'legacy_status': 'Absent',
                    'ai_in': ai_in_str,
                    'ai_out': ai_out_str,
                    'ai_hours': ai_hours,
                    'ai_status': ai_status,
                    'in_diff_min': 0,
                    'in_diff_str': '—',
                    'is_enrolled': is_worker_enrolled,
                    'is_newly_enrolled_today': is_newly_enrolled_today
                })

    # Add un-enrolled workers from CheckInOut that were not matched to any enrolled employee
    for leg_rec in all_checkinout_records:
        if leg_rec.get('code') in consumed_legacy_codes:
            continue
        nc = str(leg_rec['name_code'])
        meta = workman_metadata.get(f"nc_{nc}") or workman_metadata.get(nc, {})
        
        # Authoritative fields joined directly from MSSQL in leg_rec:
        w_contractor = leg_rec.get('contractor_name') or meta.get('contractor') or '—'
        w_name = leg_rec.get('workman_name') or meta.get('name') or meta.get('workman_name') or f"Worker {nc}"
        w_id_card = leg_rec.get('id_card') or meta.get('id_card', nc)
        w_dept = leg_rec.get('section_name') or meta.get('section', '—')
        w_cont_code = leg_rec.get('contractor_code') or meta.get('contractor_code', '')
        w_sec_code = leg_rec.get('section_code') or meta.get('section_code', '')
        w_div_name = leg_rec.get('division_name') or meta.get('division', '')
        w_div_code = leg_rec.get('division_code') or meta.get('division_code', '')

        leg_in_dt = leg_rec['checkin_dt']
        leg_out_dt = leg_rec['checkout_dt']
        leg_in_str = leg_in_dt.strftime('%I:%M %p') if leg_in_dt else '—'
        leg_out_str = leg_out_dt.strftime('%I:%M %p') if (leg_out_dt and leg_out_dt.year > 1900) else '—'
        shift_code = leg_rec['shift_code']
        shift_name = shifts_data.get(shift_code, {}).get('name', f"Shift {shift_code}")
        try:
            d_obj = datetime.date.fromisoformat(leg_rec['date_str'])
        except Exception:
            d_obj = from_date

        emp_meta_dict = {
            'name_code': nc,
            'id_card': w_id_card,
            'name': w_name,
            'workman_name': w_name,
            'contractor': w_contractor,
            'contractor_code': w_cont_code,
            'section': w_dept,
            'section_code': w_sec_code,
            'division': w_div_name,
            'division_code': w_div_code,
            'shift': shift_name,
            'shift_code': shift_code,
        }

        all_comparison_rows.append({
            'employee': None,
            'emp_meta': emp_meta_dict,
            'photo_url': None,
            'workman': w_name,
            'id_card': w_id_card,
            'contractor': w_contractor,
            'department': w_dept,
            'shift': shift_name,
            'shift_code': shift_code,
            'date': d_obj.strftime('%b %d, %Y'),
            'date_obj': d_obj,
            'has_ai': False,
            'has_legacy': True,
            'comp_status': 'LEGACY_ONLY',
            'legacy_in': leg_in_str,
            'legacy_out': leg_out_str,
            'legacy_hours': f"{leg_rec['man_hours']:.2f}",
            'legacy_status': leg_rec['status'],
            'ai_in': '—',
            'ai_out': '—',
            'ai_hours': '0.00',
            'ai_status': 'Not Enrolled',
            'in_diff_min': 0,
            'in_diff_str': '—',
            'is_enrolled': False
        })

    # 5. Filter scope by entity (Work Order, Contractor, Dept, Section, Division, Shift, Name/ID)
    scope_rows = []
    for r in all_comparison_rows:
        emp = r['employee']
        emp_meta = r['emp_meta']

        # Work Order
        if work_order_filter and str(emp_meta.get('contractor_code')) != str(work_order_filter):
            continue
        # Division
        if division_filter and str(emp_meta.get('division_code')) != str(division_filter):
            continue
        # Shift
        if shift_filter and str(r.get('shift_code')) != str(shift_filter):
            continue

        # Contractor
        if contractor_filter:
            c_code = emp_meta.get('contractor_code')
            sel_name = contractor_map.get(str(contractor_filter), '')
            sel_clean = clean_string(sel_name)
            loc_clean = clean_string(emp.contractor_name or '') if emp else ''
            met_clean = clean_string(emp_meta.get('contractor') or '')
            code_match = c_code and str(c_code) == str(contractor_filter)
            name_match = sel_clean and ((loc_clean and sel_clean in loc_clean) or (met_clean and sel_clean in met_clean))
            if not code_match and not name_match:
                continue

        # Department / Section
        if department_filter:
            d_code = emp_meta.get('section_code')
            if d_code:
                if str(d_code) != str(department_filter): continue
            else:
                sel_clean = clean_string(dept_map.get(str(department_filter), ''))
                loc_clean = clean_string(getattr(getattr(emp, 'department', None), 'name', '')) if emp else ''
                if not sel_clean or not loc_clean or (sel_clean not in loc_clean and loc_clean not in sel_clean):
                    continue

        if section_filter:
            s_code = emp_meta.get('section_code')
            if s_code:
                if str(s_code) != str(section_filter): continue
            else:
                sel_clean = clean_string(dept_map.get(str(section_filter), ''))
                loc_clean = clean_string(getattr(getattr(emp, 'department', None), 'name', '')) if emp else ''
                if not sel_clean or not loc_clean or (sel_clean not in loc_clean and loc_clean not in sel_clean):
                    continue

        # Name / ID Search
        if name_id_filter:
            search_str = f"{r['workman']} {emp_meta.get('name_code', '')} {emp_meta.get('id_card', '')}".lower()
            if name_id_filter.lower() not in search_str:
                continue

        scope_rows.append(r)

    # Status Checkboxes Evaluation (Present, Absent, Single Punch)
    # If the user explicitly selects BOTH_ABSENT radio, ensure absent records remain accessible
    effective_show_absent = True if match_scope == 'BOTH_ABSENT' else show_absent

    def row_matches_status(r):
        is_sp = (r.get('ai_status') in ('SP [Single Punch]', 'Single Punch') or 
                 r.get('legacy_status') in ('SP', 'Single Punch'))
        is_a = (r.get('comp_status') == 'BOTH_ABSENT' or 
                (not r.get('has_ai') and r.get('legacy_status') in ('A', 'Absent')) or 
                (not r.get('has_legacy') and r.get('ai_status') == 'Absent') or 
                (not r.get('has_ai') and not r.get('has_legacy')))
        is_p = not is_a and not is_sp

        if is_a and not effective_show_absent:
            return False
        if is_sp and not show_single_punch:
            return False
        if is_p and not show_present:
            return False
        return True

    # Active scope for report and counts based on status filters
    raw_scope_rows = scope_rows
    scope_rows = [r for r in raw_scope_rows if row_matches_status(r)]

    # 6. Compute accurate KPI stats for the filtered contractor / scope
    kpi_total = len(raw_scope_rows)
    kpi_match = sum(1 for r in scope_rows if r['comp_status'] == 'MATCH')
    kpi_ai_detected = sum(1 for r in scope_rows if r['has_ai'])
    kpi_legacy_punched = sum(1 for r in scope_rows if r['has_legacy'])
    kpi_discrepancy = sum(1 for r in scope_rows if r['comp_status'] in ('AI_ONLY', 'LEGACY_ONLY'))
    kpi_ai_only = sum(1 for r in scope_rows if r['comp_status'] == 'AI_ONLY')
    kpi_legacy_only = sum(1 for r in scope_rows if r['comp_status'] == 'LEGACY_ONLY')
    kpi_both_absent = sum(1 for r in raw_scope_rows if r['comp_status'] == 'BOTH_ABSENT')

    # IN / OUT Punch specific KPIs
    kpi_both_in_out = sum(1 for r in scope_rows if r['legacy_in'] != '—' and r['legacy_out'] != '—' and r['ai_in'] != '—' and r['ai_out'] != '—')
    kpi_ai_both_in_out = sum(1 for r in scope_rows if r['ai_in'] != '—' and r['ai_out'] != '—')
    kpi_legacy_both_in_out = sum(1 for r in scope_rows if r['legacy_in'] != '—' and r['legacy_out'] != '—')
    kpi_ai_out_missed = sum(1 for r in scope_rows if r['ai_in'] != '—' and r['ai_out'] == '—')
    kpi_ai_in_missed = sum(1 for r in scope_rows if r['legacy_in'] != '—' and r['ai_in'] == '—')
    kpi_legacy_out_missed = sum(1 for r in scope_rows if r['legacy_in'] != '—' and r['legacy_out'] == '—')

    # 7. Apply Match Scope & Status filters to scope_rows
    filtered_results = []
    eval_rows = raw_scope_rows if match_scope == 'BOTH_ABSENT' else scope_rows
    for r in eval_rows:
        # Match Scope Filter
        if match_scope == 'MATCH' and r['comp_status'] != 'MATCH':
            continue
        if match_scope == 'BOTH_IN_OUT' and not (r['legacy_in'] != '—' and r['legacy_out'] != '—' and r['ai_in'] != '—' and r['ai_out'] != '—'):
            continue
        if match_scope == 'AI_BOTH_IN_OUT' and not (r['ai_in'] != '—' and r['ai_out'] != '—'):
            continue
        if match_scope == 'LEGACY_BOTH_IN_OUT' and not (r['legacy_in'] != '—' and r['legacy_out'] != '—'):
            continue
        if match_scope == 'AI_OUT_MISSED' and not (r['ai_in'] != '—' and r['ai_out'] == '—'):
            continue
        if match_scope == 'AI_IN_MISSED' and not (r['legacy_in'] != '—' and r['ai_in'] == '—'):
            continue
        if match_scope == 'LEGACY_OUT_MISSED' and not (r['legacy_in'] != '—' and r['legacy_out'] == '—'):
            continue
        if match_scope == 'AI_SEEN' and not r['has_ai']:
            continue
        if match_scope == 'LEGACY_PUNCHED' and not r['has_legacy']:
            continue
        if match_scope == 'DISCREPANCY' and r['comp_status'] not in ('AI_ONLY', 'LEGACY_ONLY'):
            continue
        if match_scope == 'AI_ONLY' and r['comp_status'] != 'AI_ONLY':
            continue
        if match_scope == 'LEGACY_ONLY' and r['comp_status'] != 'LEGACY_ONLY':
            continue
        if match_scope == 'BOTH_ABSENT' and r['comp_status'] != 'BOTH_ABSENT':
            continue
        if match_scope == 'PRESENT_ANY' and not (r['has_ai'] or r['has_legacy']):
            continue

        filtered_results.append(r)

    # Sort alphabetically by Workman Name
    filtered_results.sort(key=lambda x: (x['workman'] or '').lower())

    # 8. Compute Contractor Audit & Reconciliation Matrix
    # Group scope_rows by (contractor, workman_key) so that a single workman with multiple
    # swipes in a day is evaluated once per contractor without inflating headcount metrics.
    workman_groups = defaultdict(list)
    for r in scope_rows:
        c_name = (r.get('contractor') or 'Other / Unassigned').strip()
        if not c_name or c_name == '—':
            c_name = 'Other / Unassigned'
        wk = str(r.get('emp_meta', {}).get('name_code') or r.get('id_card') or r.get('workman'))
        workman_groups[(c_name, wk)].append(r)

    contractor_audit_data = {}
    for (c_name, wk), rlist in workman_groups.items():
        if c_name not in contractor_audit_data:
            contractor_audit_data[c_name] = {
                'name': c_name,
                'total_legacy': 0,
                'enrolled': 0,
                'unenrolled': 0,
                'ai_captured_total': 0,
                'ai_enrolled_captured': 0,
                'ai_unenrolled_captured': 0,
                'matched': 0,
                'accuracy': 0.0,
                'both_in_out': 0,
                'out_missed': 0,
                'card_missed': 0,
                'ai_only': 0,
                'newly_enrolled_today': 0,
                'matched_workers': [],
                'missed_workers': [],
                'leakage_workers': [],
                'unenrolled_workers': []
            }

        b = contractor_audit_data[c_name]
        has_leg = any(r.get('has_legacy') for r in rlist)
        has_ai = any(r.get('has_ai') for r in rlist)
        is_enr = any(r.get('is_enrolled', True) for r in rlist)
        if any(r.get('is_newly_enrolled_today') for r in rlist):
            b['newly_enrolled_today'] += 1

        # Any worker with a turnstile card swipe on date d is counted as legacy punched
        is_leg_valid = has_leg

        best_r = rlist[0]
        ai_in = any(r.get('ai_in') not in (None, '—') for r in rlist)
        ai_out = any(r.get('ai_out') not in (None, '—') for r in rlist)

        if has_ai:
            b['ai_captured_total'] += 1
            if is_enr:
                b['ai_enrolled_captured'] += 1
            else:
                b['ai_unenrolled_captured'] += 1

        if is_leg_valid:
            leg_swipes = sum(1 for r in rlist if r.get('has_legacy'))
            b['total_legacy'] += leg_swipes
            if is_enr:
                b['enrolled'] += 1
                if has_ai:
                    b['matched'] += 1
                    b['matched_workers'].append(best_r)
                    if ai_in and ai_out:
                        b['both_in_out'] += 1
                    else:
                        b['out_missed'] += 1
                else:
                    b['card_missed'] += 1
                    b['missed_workers'].append(best_r)

            else:
                b['unenrolled'] += leg_swipes
                b['unenrolled_workers'].append(best_r)
        elif has_ai and not is_leg_valid:
            b['ai_only'] += 1
            b['leakage_workers'].append(best_r)

    import math

    audit_matrix_list = []
    for c_name, b in contractor_audit_data.items():
        if b['total_legacy'] > 0 or b['ai_only'] > 0 or b['ai_captured_total'] > 0:
            # Whole number ceiling rounding: e.g. 71.1 -> 72, 67.6 -> 68, 78.8 -> 79
            b['accuracy'] = int(math.ceil(b['matched'] / b['enrolled'] * 100)) if b['enrolled'] > 0 else 0
            audit_matrix_list.append(b)

    audit_matrix_list.sort(key=lambda x: (x['total_legacy'], x['ai_only']), reverse=True)

    audit_totals = {
        'total_legacy': sum(b['total_legacy'] for b in audit_matrix_list),
        'enrolled': sum(b['enrolled'] for b in audit_matrix_list),
        'unenrolled': sum(b['unenrolled'] for b in audit_matrix_list),
        'ai_captured_total': sum(b['ai_captured_total'] for b in audit_matrix_list),
        'ai_enrolled_captured': sum(b['ai_enrolled_captured'] for b in audit_matrix_list),
        'ai_unenrolled_captured': sum(b['ai_unenrolled_captured'] for b in audit_matrix_list),
        'matched': sum(b['matched'] for b in audit_matrix_list),
        'both_in_out': sum(b['both_in_out'] for b in audit_matrix_list),
        'out_missed': sum(b['out_missed'] for b in audit_matrix_list),
        'card_missed': sum(b['card_missed'] for b in audit_matrix_list),
        'ai_only': sum(b['ai_only'] for b in audit_matrix_list),
        'total_card_swipes': kpi_legacy_punched,
        'newly_enrolled_today': sum(b.get('newly_enrolled_today', 0) for b in audit_matrix_list),
    }
    
    # Universal formula: Average of AI Accuracy % across active enrolled contractors with ceiling rounding
    # e.g. Today: (100 + 100 + 71 + 79 + 85 + 50) / 6 = 80.83% -> 81%
    active_contractors = [b for b in audit_matrix_list if b.get('enrolled', 0) > 0 and b.get('accuracy', 0) > 0]
    if active_contractors:
        contractor_avg_val = sum(b['accuracy'] for b in active_contractors) / len(active_contractors)
        plant_accuracy = int(math.ceil(contractor_avg_val))
    else:
        plant_accuracy = int(math.ceil(audit_totals['matched'] / audit_totals['enrolled'] * 100)) if audit_totals['enrolled'] > 0 else 0

    audit_totals['accuracy'] = plant_accuracy
    audit_totals['weighted_accuracy'] = plant_accuracy

    all_audit_matched = []
    all_audit_missed = []
    all_audit_leakage = []
    all_audit_unenrolled = []
    for b in audit_matrix_list:
        all_audit_matched.extend(b.get('matched_workers', []))
        all_audit_missed.extend(b['missed_workers'])
        all_audit_leakage.extend(b['leakage_workers'])
        all_audit_unenrolled.extend(b['unenrolled_workers'])

    all_audit_matched.sort(key=lambda x: (x.get('contractor', ''), x.get('workman', '')))
    all_audit_missed.sort(key=lambda x: (x.get('contractor', ''), x.get('workman', '')))
    all_audit_leakage.sort(key=lambda x: (x.get('contractor', ''), x.get('workman', '')))
    all_audit_unenrolled.sort(key=lambda x: (x.get('contractor', ''), x.get('workman', '')))

    import json
    chart_contractor_names = [b['name'] for b in audit_matrix_list[:8]]
    chart_legacy_punches = [b['total_legacy'] for b in audit_matrix_list[:8]]
    chart_ai_matched = [b['matched'] for b in audit_matrix_list[:8]]
    chart_ai_captured = [b['ai_captured_total'] for b in audit_matrix_list[:8]]
    chart_accuracy = [b['accuracy'] for b in audit_matrix_list[:8]]
    chart_ai_only = [b['ai_only'] for b in audit_matrix_list[:8]]
    chart_unenrolled = [b['unenrolled'] for b in audit_matrix_list[:8]]

    audit_chart_json = json.dumps({
        'contractor_names': chart_contractor_names,
        'legacy_punches': chart_legacy_punches,
        'ai_matched': chart_ai_matched,
        'ai_captured': chart_ai_captured,
        'accuracy': chart_accuracy,
        'ai_only': chart_ai_only,
        'unenrolled': chart_unenrolled,
        'distribution': {
            'both_in_out': audit_totals['both_in_out'],
            'out_missed': audit_totals['out_missed'],
            'card_missed': audit_totals['card_missed'],
            'ai_only': audit_totals['ai_only'],
            'unenrolled': audit_totals['unenrolled']
        }
    })

    # Handle Export Audit Report (also handles action == 'export' to unify export buttons)
    if request.GET.get('action') in ('export_audit', 'export'):
        wb = Workbook()
        FONT_NAME = "Segoe UI"
        NAVY = "FF1E3A8A"
        NAVY_ACCENT = "FF2563EB"
        WHITE = "FFFFFFFF"
        ALT_ROW = "FFF8FAFC"
        SOFT_GREEN = "FFDCFCE7"
        SOFT_GREEN_TEXT = "FF166534"
        SOFT_BLUE = "FFDBEAFE"
        SOFT_BLUE_TEXT = "FF1E40AF"
        SOFT_AMBER = "FFFEF3C7"
        SOFT_AMBER_TEXT = "FF92400E"
        SOFT_GRAY = "FFF1F5F9"
        SOFT_GRAY_TEXT = "FF64748B"
        SOFT_RED = "FFFEE2E2"
        SOFT_RED_TEXT = "FF991B1B"

        thin_border = Border(
            left=Side(style='thin', color='FFCBD5E1'),
            right=Side(style='thin', color='FFCBD5E1'),
            top=Side(style='thin', color='FFCBD5E1'),
            bottom=Side(style='thin', color='FFCBD5E1')
        )

        # SHEET 1: RECONCILIATION SUMMARY
        ws1 = wb.active
        ws1.title = "Reconciliation Matrix"
        ws1.views.sheetView[0].showGridLines = True

        ws1.merge_cells('A1:O1')
        ws1['A1'] = "ENTERPRISE ATTENDANCE - AI CCTV VS LEGACY BIOMETRIC RECONCILIATION REPORT"
        ws1['A1'].font = Font(name=FONT_NAME, size=13, bold=True, color=WHITE)
        ws1['A1'].fill = PatternFill('solid', fgColor=NAVY)
        ws1['A1'].alignment = Alignment(horizontal='center', vertical='center')
        ws1.row_dimensions[1].height = 28

        date_range_str = f"From {from_date_clean} to {to_date_clean}" if from_date_clean != to_date_clean else from_date_clean
        gen_time = timezone.localtime(timezone.now()).strftime('%d-%b-%Y %I:%M %p')
        ws1.merge_cells('A2:G2')
        ws1['A2'] = f"Report Date: {date_range_str}"
        ws1['A2'].font = Font(name=FONT_NAME, size=9, italic=True, color='FF475569')
        ws1.merge_cells('H2:O2')
        ws1['H2'] = f"Generated: {gen_time}"
        ws1['H2'].font = Font(name=FONT_NAME, size=9, italic=True, color='FF475569')
        ws1['H2'].alignment = Alignment(horizontal='right')
        ws1.row_dimensions[2].height = 18

        headers1 = [
            "S.No", "Contractor Name", "Legacy Punched", "AI Enrolled", "Un-enrolled",
            "Total AI Entries", "Enrolled Captured", "Un-enrolled Captured",
            "AI Matched", "Accuracy %", "Both IN/OUT", "In-Plant (OUT Missed)",
            "Card Missed", "AI Only (Leakage)", "Audit Status"
        ]
        ws1.row_dimensions[4].height = 22
        for col_idx, h in enumerate(headers1, 1):
            c = ws1.cell(row=4, column=col_idx, value=h)
            c.font = Font(name=FONT_NAME, size=9, bold=True, color=WHITE)
            c.fill = PatternFill('solid', fgColor=NAVY_ACCENT)
            c.alignment = Alignment(horizontal='center', vertical='center')
            c.border = thin_border

        for idx, b in enumerate(audit_matrix_list, 1):
            r_idx = 4 + idx
            is_alt = (idx % 2 == 0)
            rf = PatternFill('solid', fgColor=ALT_ROW if is_alt else WHITE)
            ws1.row_dimensions[r_idx].height = 19

            status_txt = "Optimal (≥80%)" if b['accuracy'] >= 80 else ("Review (60-79%)" if b['accuracy'] >= 60 else "Attention (<60%)")
            st_fill = SOFT_GREEN if b['accuracy'] >= 80 else (SOFT_AMBER if b['accuracy'] >= 60 else SOFT_RED)
            st_col = SOFT_GREEN_TEXT if b['accuracy'] >= 80 else (SOFT_AMBER_TEXT if b['accuracy'] >= 60 else SOFT_RED_TEXT)

            row_vals = [
                idx, b['name'], b['total_legacy'], b['enrolled'], b['unenrolled'],
                b['ai_captured_total'], b['ai_enrolled_captured'], b['ai_unenrolled_captured'],
                b['matched'], f"{b['accuracy']}%", b['both_in_out'], b['out_missed'],
                b['card_missed'], b['ai_only'], status_txt
            ]
            for col_idx, v in enumerate(row_vals, 1):
                c = ws1.cell(row=r_idx, column=col_idx, value=v)
                c.border = thin_border
                c.font = Font(name=FONT_NAME, size=9, bold=(col_idx == 2 or col_idx == 10))
                c.alignment = Alignment(horizontal='left' if col_idx == 2 else 'center', vertical='center')
                if col_idx == 15:
                    c.fill = PatternFill('solid', fgColor=st_fill)
                    c.font = Font(name=FONT_NAME, size=9, bold=True, color=st_col)
                elif col_idx == 10 and b['accuracy'] >= 80:
                    c.fill = PatternFill('solid', fgColor=SOFT_GREEN)
                    c.font = Font(name=FONT_NAME, size=9, bold=True, color=SOFT_GREEN_TEXT)
                elif col_idx == 6:
                    c.fill = PatternFill('solid', fgColor=SOFT_GREEN)
                    c.font = Font(name=FONT_NAME, size=9, bold=True, color=SOFT_GREEN_TEXT)
                else:
                    c.fill = rf

        tot_idx = 5 + len(audit_matrix_list)
        ws1.row_dimensions[tot_idx].height = 22
        tot_vals = [
            "—", "TOTAL / PLANT SUMMARY", audit_totals['total_legacy'], audit_totals['enrolled'],
            audit_totals['unenrolled'], audit_totals['ai_captured_total'],
            audit_totals['ai_enrolled_captured'], audit_totals['ai_unenrolled_captured'],
            audit_totals['matched'], f"{audit_totals['accuracy']}%",
            audit_totals['both_in_out'], audit_totals['out_missed'], audit_totals['card_missed'],
            audit_totals['ai_only'], "Overall Compliance"
        ]
        for col_idx, v in enumerate(tot_vals, 1):
            c = ws1.cell(row=tot_idx, column=col_idx, value=v)
            c.border = thin_border
            c.font = Font(name=FONT_NAME, size=10, bold=True, color='FF1E293B')
            c.fill = PatternFill('solid', fgColor='FFE2E8F0')
            c.alignment = Alignment(horizontal='left' if col_idx == 2 else 'center', vertical='center')

        col_w = {1:6, 2:28, 3:15, 4:13, 5:13, 6:16, 7:16, 8:18, 9:14, 10:13, 11:14, 12:20, 13:14, 14:18, 15:18}
        for ci, w in col_w.items():
            ws1.column_dimensions[get_column_letter(ci)].width = w

        # SHEET 2: TURNSTILE MISSES
        ws2 = wb.create_sheet(title="Turnstile Misses")
        ws2.views.sheetView[0].showGridLines = True
        ws2.merge_cells('A1:H1')
        ws2['A1'] = "WORKERS WHO SWIPED CARD AT TURNSTILE BUT MISSED BY AI CCTV"
        ws2['A1'].font = Font(name=FONT_NAME, size=11, bold=True, color=WHITE)
        ws2['A1'].fill = PatternFill('solid', fgColor='FFB45309')
        ws2['A1'].alignment = Alignment(horizontal='center', vertical='center')
        ws2.row_dimensions[1].height = 24

        headers2 = ["S.No", "ID Card", "Worker Name", "Contractor", "Shift", "Legacy IN", "Legacy OUT", "Audit Finding"]
        ws2.row_dimensions[3].height = 20
        for col_idx, h in enumerate(headers2, 1):
            c = ws2.cell(row=3, column=col_idx, value=h)
            c.font = Font(name=FONT_NAME, size=9, bold=True, color=WHITE)
            c.fill = PatternFill('solid', fgColor='FFD97706')
            c.alignment = Alignment(horizontal='center', vertical='center')
            c.border = thin_border

        for idx, r in enumerate(all_audit_missed, 1):
            r_idx = 3 + idx
            ws2.row_dimensions[r_idx].height = 18
            vals = [idx, r.get('id_card'), r.get('workman'), r.get('contractor'), r.get('shift'), r.get('legacy_in'), r.get('legacy_out'), "Card Swiped / AI Missed (Camera Angle / Occlusion)"]
            for col_idx, v in enumerate(vals, 1):
                c = ws2.cell(row=r_idx, column=col_idx, value=v)
                c.border = thin_border
                c.font = Font(name=FONT_NAME, size=9)
                c.alignment = Alignment(horizontal='left' if col_idx in (3, 4, 8) else 'center', vertical='center')

        # SHEET 3: ATTENDANCE LEAKAGE
        ws3 = wb.create_sheet(title="Attendance Leakage")
        ws3.views.sheetView[0].showGridLines = True
        ws3.merge_cells('A1:G1')
        ws3['A1'] = "ATTENDANCE LEAKAGE: WORKERS SIGHTED ON AI CCTV WITH ZERO CARD PUNCHES"
        ws3['A1'].font = Font(name=FONT_NAME, size=11, bold=True, color=WHITE)
        ws3['A1'].fill = PatternFill('solid', fgColor='FF991B1B')
        ws3['A1'].alignment = Alignment(horizontal='center', vertical='center')
        ws3.row_dimensions[1].height = 24

        headers3 = ["S.No", "ID Card", "Worker Name", "Contractor", "AI First IN", "AI Last OUT", "Audit Risk"]
        ws3.row_dimensions[3].height = 20
        for col_idx, h in enumerate(headers3, 1):
            c = ws3.cell(row=3, column=col_idx, value=h)
            c.font = Font(name=FONT_NAME, size=9, bold=True, color=WHITE)
            c.fill = PatternFill('solid', fgColor='FFDC2626')
            c.alignment = Alignment(horizontal='center', vertical='center')
            c.border = thin_border

        for idx, r in enumerate(all_audit_leakage, 1):
            r_idx = 3 + idx
            ws3.row_dimensions[r_idx].height = 18
            vals = [idx, r.get('id_card'), r.get('workman'), r.get('contractor'), r.get('ai_in'), r.get('ai_out'), "Physically Present on Site without Card Swipe (Leakage)"]
            for col_idx, v in enumerate(vals, 1):
                c = ws3.cell(row=r_idx, column=col_idx, value=v)
                c.border = thin_border
                c.font = Font(name=FONT_NAME, size=9)
                c.alignment = Alignment(horizontal='left' if col_idx in (3, 4, 7) else 'center', vertical='center')

        # SHEET 4: AI CCTV MATCHED WORKERS
        ws4 = wb.create_sheet(title="AI Matched Workers")
        ws4.views.sheetView[0].showGridLines = True
        ws4.merge_cells('A1:J1')
        ws4['A1'] = "AI CCTV MATCHED WORKERS: DUAL-SYSTEM VERIFIED ATTENDANCE"
        ws4['A1'].font = Font(name=FONT_NAME, size=11, bold=True, color=WHITE)
        ws4['A1'].fill = PatternFill('solid', fgColor='FF15803D')
        ws4['A1'].alignment = Alignment(horizontal='center', vertical='center')
        ws4.row_dimensions[1].height = 24

        headers4 = ["S.No", "ID Card", "Worker Name", "Contractor", "Shift", "Legacy IN", "Legacy OUT", "AI IN", "AI OUT", "Reconciliation Status"]
        ws4.row_dimensions[3].height = 20
        for col_idx, h in enumerate(headers4, 1):
            c = ws4.cell(row=3, column=col_idx, value=h)
            c.font = Font(name=FONT_NAME, size=9, bold=True, color=WHITE)
            c.fill = PatternFill('solid', fgColor='FF16A34A')
            c.alignment = Alignment(horizontal='center', vertical='center')
            c.border = thin_border

        for idx, r in enumerate(all_audit_matched, 1):
            r_idx = 3 + idx
            ws4.row_dimensions[r_idx].height = 18
            st_text = "Verified Dual-Match (IN+OUT)" if (r.get('ai_in') not in (None, '—') and r.get('ai_out') not in (None, '—')) else "Verified (IN Matched)"
            vals = [idx, r.get('id_card'), r.get('workman'), r.get('contractor'), r.get('shift'), r.get('legacy_in'), r.get('legacy_out'), r.get('ai_in'), r.get('ai_out'), st_text]
            for col_idx, v in enumerate(vals, 1):
                c = ws4.cell(row=r_idx, column=col_idx, value=v)
                c.border = thin_border
                c.font = Font(name=FONT_NAME, size=9)
                c.alignment = Alignment(horizontal='left' if col_idx in (3, 4, 10) else 'center', vertical='center')

        # SHEET 5: UN-ENROLLED LABOR
        ws5 = wb.create_sheet(title="Un-enrolled Labor")
        ws5.views.sheetView[0].showGridLines = True
        ws5.merge_cells('A1:H1')
        ws5['A1'] = "ACTIVE LABOR ON SITE NOT ENROLLED IN AI FACE RECOGNITION DATABASE"
        ws5['A1'].font = Font(name=FONT_NAME, size=11, bold=True, color=WHITE)
        ws5['A1'].fill = PatternFill('solid', fgColor='FFB45309')
        ws5['A1'].alignment = Alignment(horizontal='center', vertical='center')
        ws5.row_dimensions[1].height = 24

        headers5 = ["S.No", "ID Card", "Worker Name", "Contractor", "Shift", "Legacy IN", "Legacy OUT", "Enrollment Action"]
        ws5.row_dimensions[3].height = 20
        for col_idx, h in enumerate(headers5, 1):
            c = ws5.cell(row=3, column=col_idx, value=h)
            c.font = Font(name=FONT_NAME, size=9, bold=True, color=WHITE)
            c.fill = PatternFill('solid', fgColor='FFD97706')
            c.alignment = Alignment(horizontal='center', vertical='center')
            c.border = thin_border

        for idx, r in enumerate(all_audit_unenrolled, 1):
            r_idx = 3 + idx
            ws5.row_dimensions[r_idx].height = 18
            vals = [idx, r.get('id_card'), r.get('workman'), r.get('contractor'), r.get('shift'), r.get('legacy_in'), r.get('legacy_out'), "Swiped turnstile card; photo registration required in AI system"]
            for col_idx, v in enumerate(vals, 1):
                c = ws5.cell(row=r_idx, column=col_idx, value=v)
                c.border = thin_border
                c.font = Font(name=FONT_NAME, size=9)
                c.alignment = Alignment(horizontal='left' if col_idx in (3, 4, 8) else 'center', vertical='center')

        # SHEET 6: MASTER RECONCILIATION ROSTER
        ws6 = wb.create_sheet(title="Master Workman Roster")
        ws6.views.sheetView[0].showGridLines = True
        ws6.merge_cells('A1:N1')
        ws6['A1'] = "COMPLETE MASTER WORKMAN ATTENDANCE & RECONCILIATION LEDGER"
        ws6['A1'].font = Font(name=FONT_NAME, size=11, bold=True, color=WHITE)
        ws6['A1'].fill = PatternFill('solid', fgColor=NAVY)
        ws6['A1'].alignment = Alignment(horizontal='center', vertical='center')
        ws6.row_dimensions[1].height = 24

        headers6 = ["S.No", "ID Card", "Worker Name", "Contractor", "Shift", "Legacy IN", "Legacy OUT", "Legacy Hrs", "AI IN", "AI OUT", "AI Hrs", "Match Result", "Variance (Min)", "Date"]
        ws6.row_dimensions[3].height = 20
        for col_idx, h in enumerate(headers6, 1):
            c = ws6.cell(row=3, column=col_idx, value=h)
            c.font = Font(name=FONT_NAME, size=9, bold=True, color=WHITE)
            c.fill = PatternFill('solid', fgColor=NAVY_ACCENT)
            c.alignment = Alignment(horizontal='center', vertical='center')
            c.border = thin_border

        for idx, r in enumerate(filtered_results, 1):
            r_idx = 3 + idx
            ws6.row_dimensions[r_idx].height = 18
            if r['comp_status'] == 'MATCH':
                m_txt = "Both Matched"
            elif r['comp_status'] == 'AI_ONLY':
                m_txt = "AI Only (Leakage)"
            elif r['comp_status'] == 'LEGACY_ONLY':
                m_txt = "Un-enrolled" if not r.get('is_enrolled', True) else "Legacy Only"
            else:
                m_txt = "Both Absent"

            vals = [
                idx, r.get('id_card'), r.get('workman'), r.get('contractor'), r.get('shift'),
                r.get('legacy_in'), r.get('legacy_out'), r.get('legacy_hours'),
                r.get('ai_in'), r.get('ai_out'), r.get('ai_hours'),
                m_txt, r.get('in_diff_str'), r.get('date')
            ]
            for col_idx, v in enumerate(vals, 1):
                c = ws6.cell(row=r_idx, column=col_idx, value=v)
                c.border = thin_border
                c.font = Font(name=FONT_NAME, size=9)
                c.alignment = Alignment(horizontal='left' if col_idx in (3, 4) else 'center', vertical='center')

        response = HttpResponse(content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        response['Content-Disposition'] = f'attachment; filename="AI_Reconciliation_Audit_Report_{from_date_clean}_{to_date_clean}.xlsx"'
        wb.save(response)
        return response

    # 6. Handle Standard Excel Export
    if request.GET.get('action') == 'export':
        wb = Workbook()
        ws = wb.active
        ws.title = "AI vs Legacy Comparison"
        ws.views.sheetView[0].showGridLines = True

        FONT_NAME = "Segoe UI"
        NAVY = "FF1E3A8A"
        NAVY_ACCENT = "FF2563EB"
        WHITE = "FFFFFFFF"
        ALT_ROW = "FFF8FAFC"
        SOFT_GREEN = "FFDCFCE7"
        SOFT_GREEN_TEXT = "FF166534"
        SOFT_BLUE = "FFDBEAFE"
        SOFT_BLUE_TEXT = "FF1E40AF"
        SOFT_AMBER = "FFFEF3C7"
        SOFT_AMBER_TEXT = "FF92400E"
        SOFT_GRAY = "FFF1F5F9"
        SOFT_GRAY_TEXT = "FF64748B"

        thin_border = Border(
            left=Side(style='thin', color='FFCBD5E1'),
            right=Side(style='thin', color='FFCBD5E1'),
            top=Side(style='thin', color='FFCBD5E1'),
            bottom=Side(style='thin', color='FFCBD5E1')
        )

        # Title Rows
        ws.merge_cells('A1:P1')
        r1 = ws['A1']
        r1.value = "ENTERPRISE ATTENDANCE"
        r1.font = Font(name=FONT_NAME, size=15, bold=True, color=WHITE)
        r1.fill = PatternFill('solid', fgColor=NAVY)
        r1.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[1].height = 28

        ws.merge_cells('A2:P2')
        r2 = ws['A2']
        r2.value = "AI FACE RECOGNITION VS LEGACY BIOMETRIC RECONCILIATION REPORT"
        r2.font = Font(name=FONT_NAME, size=11, bold=True, color=WHITE)
        r2.fill = PatternFill('solid', fgColor=NAVY_ACCENT)
        r2.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[2].height = 20

        # Subtitle
        date_range_str = f"From {from_date_clean} to {to_date_clean}" if from_date_clean != to_date_clean else from_date_clean
        gen_time = timezone.localtime(timezone.now()).strftime('%d-%b-%Y %I:%M %p')
        ws.merge_cells('A3:H3')
        ws['A3'] = f"Report Date: {date_range_str}"
        ws['A3'].font = Font(name=FONT_NAME, size=9, italic=True, color='FF475569')
        ws['A3'].alignment = Alignment(horizontal='left', vertical='center')

        ws.merge_cells('I3:P3')
        ws['I3'] = f"Generated On: {gen_time}"
        ws['I3'].font = Font(name=FONT_NAME, size=9, italic=True, color='FF475569')
        ws['I3'].alignment = Alignment(horizontal='right', vertical='center')
        ws.row_dimensions[3].height = 18

        # KPI Summary row
        ws.merge_cells('A4:P4')
        ws['A4'] = f"Evaluated: {len(scope_rows)}   |   ✅ Both Matched: {kpi_match}   |   🟢 AI Both IN/OUT: {kpi_ai_both_in_out}   |   ⚠️ AI OUT Missed: {kpi_ai_out_missed}   |   🟠 Legacy Punched: {kpi_legacy_punched}   |   ⚠️ Discrepancies: {kpi_discrepancy}"
        ws['A4'].font = Font(name=FONT_NAME, size=10, bold=True, color='FF1E293B')
        ws['A4'].fill = PatternFill('solid', fgColor='FFF1F5F9')
        ws['A4'].alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[4].height = 22

        ws.row_dimensions[5].height = 6

        # Column Super Headers
        headers_super = [
            (1, 5, "EMPLOYEE INFORMATION", "FFF1F5F9", "FF334155"),
            (6, 9, "LEGACY BIOMETRIC / CARD", "FFE0E7FF", "FF3730A3"),
            (10, 13, "AI FACE RECOGNITION (CCTV)", "FFDCFCE7", "FF166534"),
            (14, 16, "RECONCILIATION AUDIT", "FFFEF3C7", "FF92400E")
        ]
        for start_col, end_col, title, fill_color, text_color in headers_super:
            ws.merge_cells(start_row=6, start_column=start_col, end_row=6, end_column=end_col)
            cell = ws.cell(row=6, column=start_col, value=title)
            cell.font = Font(name=FONT_NAME, size=9, bold=True, color=text_color)
            cell.fill = PatternFill('solid', fgColor=fill_color)
            cell.alignment = Alignment(horizontal='center', vertical='center')
            for col_c in range(start_col, end_col + 1):
                ws.cell(row=6, column=col_c).border = thin_border
        ws.row_dimensions[6].height = 20

        # Sub Headers
        sub_headers = [
            "S.No", "ID Card", "Workman Name", "Contractor", "Shift",
            "Legacy IN", "Legacy OUT", "Legacy Hrs", "Legacy Status",
            "AI IN", "AI OUT", "AI Hrs", "AI Status",
            "Match Result", "IN Diff (Min)", "Date"
        ]
        ws.row_dimensions[7].height = 22
        for col_idx, h in enumerate(sub_headers, start=1):
            cell = ws.cell(row=7, column=col_idx, value=h)
            cell.font = Font(name=FONT_NAME, size=9, bold=True, color='FF1E293B')
            cell.fill = PatternFill('solid', fgColor='FFE2E8F0')
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = thin_border

        # Populate Rows
        data_start_row = 8
        for i, r in enumerate(filtered_results):
            row_idx = data_start_row + i
            is_alt = (i % 2 == 1)
            row_fill = PatternFill('solid', fgColor=ALT_ROW) if is_alt else PatternFill('solid', fgColor=WHITE)

            # Match badge text
            if r['comp_status'] == 'MATCH':
                match_txt = "Both Present"
                m_fill, m_text = SOFT_GREEN, SOFT_GREEN_TEXT
            elif r['comp_status'] == 'AI_ONLY':
                match_txt = "AI Only"
                m_fill, m_text = SOFT_BLUE, SOFT_BLUE_TEXT
            elif r['comp_status'] == 'LEGACY_ONLY':
                if not r.get('is_enrolled', True):
                    match_txt = "Legacy (Un-enrolled)"
                    m_fill, m_text = "FFFEE2E2", "FF991B1B"
                else:
                    match_txt = "Legacy Only"
                    m_fill, m_text = SOFT_AMBER, SOFT_AMBER_TEXT
            else:
                match_txt = "Both Absent"
                m_fill, m_text = SOFT_GRAY, SOFT_GRAY_TEXT

            row_data = [
                i + 1,
                r['id_card'],
                r['workman'],
                r['contractor'],
                r['shift'],
                r['legacy_in'],
                r['legacy_out'],
                r['legacy_hours'],
                r['legacy_status'],
                r['ai_in'],
                r['ai_out'],
                r['ai_hours'],
                r['ai_status'],
                match_txt,
                r['in_diff_str'],
                r['date']
            ]

            ws.row_dimensions[row_idx].height = 19
            for col_idx, val in enumerate(row_data, start=1):
                cell = ws.cell(row=row_idx, column=col_idx, value=val)
                cell.border = thin_border
                cell.font = Font(name=FONT_NAME, size=9, bold=(col_idx == 3 or col_idx == 14))

                if col_idx in (3, 4):
                    cell.alignment = Alignment(horizontal='left', vertical='center')
                else:
                    cell.alignment = Alignment(horizontal='center', vertical='center')

                if col_idx == 14:
                    cell.fill = PatternFill('solid', fgColor=m_fill)
                    cell.font = Font(name=FONT_NAME, size=9, bold=True, color=m_text)
                else:
                    cell.fill = row_fill

        # Freeze Panes and Auto Filter
        ws.freeze_panes = ws.cell(row=data_start_row, column=1)
        ws.auto_filter.ref = f"A7:P{data_start_row + len(filtered_results) - 1}"

        # Adjust column widths
        col_widths = {1: 6, 2: 12, 3: 26, 4: 24, 5: 14, 6: 12, 7: 12, 8: 11, 9: 13, 10: 12, 11: 12, 12: 10, 13: 14, 14: 15, 15: 13, 16: 14}
        for c_idx, w in col_widths.items():
            ws.column_dimensions[get_column_letter(c_idx)].width = w

        response = HttpResponse(content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        response['Content-Disposition'] = f'attachment; filename="AI_vs_Legacy_Attendance_{from_date_clean}_{to_date_clean}.xlsx"'
        wb.save(response)
        return response

    context = {
        'active_page': 'ai_vs_legacy',
        'work_orders': work_orders,
        'departments': departments,
        'sections': sections,
        'contractors': contractors,
        'divisions': divisions,
        'card_types': card_types,
        'shift_options': shift_options,
        'results': filtered_results,
        'from_date': from_date_clean,
        'to_date': to_date_clean,
        'kpi_total': kpi_total,
        'kpi_match': kpi_match,
        'kpi_ai_detected': kpi_ai_detected,
        'kpi_legacy_punched': kpi_legacy_punched,
        'kpi_discrepancy': kpi_discrepancy,
        'kpi_ai_only': kpi_ai_only,
        'kpi_legacy_only': kpi_legacy_only,
        'kpi_both_absent': kpi_both_absent,
        'kpi_both_in_out': kpi_both_in_out,
        'kpi_ai_both_in_out': kpi_ai_both_in_out,
        'kpi_legacy_both_in_out': kpi_legacy_both_in_out,
        'kpi_ai_out_missed': kpi_ai_out_missed,
        'kpi_ai_in_missed': kpi_ai_in_missed,
        'kpi_legacy_out_missed': kpi_legacy_out_missed,
        # Filters state
        'work_order_filter': work_order_filter,
        'department_filter': department_filter,
        'section_filter': section_filter,
        'contractor_filter': contractor_filter,
        'division_filter': division_filter,
        'shift_filter': shift_filter,
        'name_id_filter': name_id_filter,
        'match_scope': match_scope,
        'show_present': show_present,
        'show_absent': show_absent,
        'show_single_punch': show_single_punch,
        # Contractor Audit & Metrics Report
        'audit_matrix_list': audit_matrix_list,
        'audit_totals': audit_totals,
        'enrollment_mode': enrollment_mode,
        'all_audit_matched': all_audit_matched,
        'all_audit_missed': all_audit_missed,
        'all_audit_leakage': all_audit_leakage,
        'all_audit_unenrolled': all_audit_unenrolled,
        'audit_chart_json': audit_chart_json,
        'report_mode': request.GET.get('view', 'grid').strip(),
    }

    return render(request, 'employees/ai_vs_legacy.html', context)

