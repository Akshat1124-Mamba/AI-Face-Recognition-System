"""
enroll_from_camera.py
---------------------
Management command to enroll (or re-enroll) an employee directly from a live
IP camera RTSP stream. This is the correct production enrollment method when
the attendance camera is at a different position/angle than a laptop webcam.

Usage:
    python manage.py enroll_from_camera --emp_code 2908 --camera_id 7
    python manage.py enroll_from_camera --emp_code 2908 --camera_id 7 --samples 10 --replace
"""
import logging
import time

import cv2
from django.core.files.base import ContentFile
from django.core.management.base import BaseCommand, CommandError

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Enroll or re-enroll an employee from a live IP camera RTSP stream.'

    def add_arguments(self, parser):
        parser.add_argument('--emp_code', required=True, help='Employee code to enroll')
        parser.add_argument('--camera_id', required=True, type=int, help='Camera DB ID')
        parser.add_argument('--samples', type=int, default=10,
                            help='Number of good samples to capture (default: 10)')
        parser.add_argument('--replace', action='store_true',
                            help='Archive existing samples and replace (re-enrollment)')
        parser.add_argument('--wait', type=float, default=1.0,
                            help='Seconds between captures (default: 1.0)')
        parser.add_argument('--timeout', type=int, default=180,
                            help='Max seconds to wait for enough samples (default: 180)')
        parser.add_argument('--min_det', type=float, default=0.60,
                            help='Minimum face detection score (default: 0.60)')
        parser.add_argument('--no_wait', action='store_true',
                            help='Skip the 5-second countdown (for scripted use)')

    def handle(self, *args, **options):
        from employees.models import Employee, Camera, FaceSample, EnrollmentAudit
        from employees.face_engine import (
            embedding_to_bytes, train_recognizer,
            detect_and_embed_all, _l2_normalize,
        )
        from employees.quality import check_frame_quality

        emp_code     = options['emp_code']
        camera_id    = options['camera_id']
        target_n     = options['samples']
        replace      = options['replace']
        wait_sec     = options['wait']
        timeout_sec  = options['timeout']
        min_det      = options['min_det']
        no_wait      = options['no_wait']

        # ── Load records ──────────────────────────────────────────────────────
        try:
            employee = Employee.objects.get(emp_code=emp_code, is_active=True)
        except Employee.DoesNotExist:
            raise CommandError(f"No active employee with emp_code='{emp_code}'")

        try:
            camera = Camera.objects.get(id=camera_id, is_active=True)
        except Camera.DoesNotExist:
            raise CommandError(f"No active camera with id={camera_id}")

        sep = '=' * 60
        self.stdout.write(f"\n{sep}")
        self.stdout.write(f"  CAMERA ENROLLMENT: {employee.name} ({emp_code})")
        self.stdout.write(f"  Camera : {camera.name}")
        self.stdout.write(f"  URL    : {camera.rtsp_url}")
        self.stdout.write(f"  Target : {target_n} samples")
        self.stdout.write(f"  Replace: {replace}")
        self.stdout.write(sep)
        self.stdout.write("")
        self.stdout.write(
            f"  ACTION: Make sure {employee.name} is standing in front of"
        )
        self.stdout.write(f"          camera '{camera.name}' RIGHT NOW.")
        self.stdout.write("")

        if not no_wait:
            self.stdout.write("  Starting in 5 seconds... (Ctrl+C to abort)\n")
            time.sleep(5)

        # ── Connect to RTSP ───────────────────────────────────────────────────
        self.stdout.write(f"Connecting to camera...")
        import os
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|buffer_size;4194304|fflags;nobuffer|max_delay;500000|reorder_queue_size;1000"
        )
        cap = cv2.VideoCapture(camera.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            raise CommandError(
                f"Could not open RTSP stream: {camera.rtsp_url}\n"
                "Check camera IP, credentials, and network connectivity."
            )
        self.stdout.write(self.style.SUCCESS("Connected.\n"))

        # ── Capture loop ──────────────────────────────────────────────────────
        accepted = []          # list of (embedding, img_bytes)
        start_time = time.time()
        last_capture = 0.0
        consecutive_fail = 0

        while len(accepted) < target_n:
            elapsed = time.time() - start_time
            if elapsed > timeout_sec:
                self.stdout.write(
                    self.style.WARNING(
                        f"\nTimeout after {timeout_sec}s. "
                        f"Captured {len(accepted)}/{target_n} samples."
                    )
                )
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_fail += 1
                if consecutive_fail > 50:
                    self.stdout.write("Stream lost — reconnecting...")
                    cap.release()
                    time.sleep(2)
                    cap = cv2.VideoCapture(camera.rtsp_url)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    consecutive_fail = 0
                continue
            consecutive_fail = 0

            # Rate-limit
            now = time.time()
            if now - last_capture < wait_sec:
                continue

            # Frame quality gate
            q_ok, q_reason = check_frame_quality(frame)
            if not q_ok:
                self.stdout.write(f"  [skip-frame] {q_reason}")
                continue

            # Use detect_and_embed_all (recognition-time function):
            # - No pose gate — we accept whatever angle the camera sees
            # - No multi-face rejection — pick the highest-confidence face
            # - min_det_score=0.55 is relaxed for RTSP stream compression
            face_results = detect_and_embed_all(frame, apply_clahe=True)
            if not face_results:
                self.stdout.write("  [no-face] No face detected")
                continue

            # Pick the highest-confidence detection
            best_face = max(face_results, key=lambda f: f['det_score'])
            if best_face['det_score'] < min_det:
                self.stdout.write(
                    f"  [low-conf] det_score={best_face['det_score']:.2f} < {min_det}"
                )
                continue

            embedding = best_face['embedding']

            # Encode frame as high-quality JPEG
            ok_enc, buf = cv2.imencode(
                '.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 92]
            )
            if not ok_enc:
                continue

            accepted.append((embedding, buf.tobytes()))
            last_capture = now
            n = len(accepted)
            self.stdout.write(
                self.style.SUCCESS(
                    f"  [OK] Sample {n}/{target_n}  ({elapsed:.0f}s elapsed)"
                )
            )

        cap.release()

        if not accepted:
            raise CommandError(
                f"No face samples could be captured from camera '{camera.name}' "
                f"in {timeout_sec}s. Ensure {employee.name} is in frame with "
                f"good lighting and facing the camera."
            )

        n_captured = len(accepted)
        self.stdout.write(f"\nCaptured {n_captured} samples. Saving...\n")

        # ── Archive old samples ───────────────────────────────────────────────
        old_count = 0
        if replace:
            old_count = employee.face_samples.filter(is_active=True).count()
            employee.face_samples.filter(is_active=True).update(is_active=False)
            self.stdout.write(f"  Archived {old_count} old sample(s).")

        # ── Persist new samples ───────────────────────────────────────────────
        saved = 0
        for i, (embedding, img_bytes) in enumerate(accepted):
            sample = FaceSample(
                employee=employee,
                embedding=embedding_to_bytes(embedding),
            )
            fname = f"{emp_code}_cam{camera_id}_{i}.jpg"
            sample.image.save(fname, ContentFile(img_bytes), save=True)
            saved += 1

        employee.is_trained = False
        employee.save(update_fields=['is_trained'])
        self.stdout.write(self.style.SUCCESS(f"  Saved {saved} sample(s)."))

        # ── Audit record ──────────────────────────────────────────────────────
        action = 'RE_ENROLL' if replace else 'ENROLL'
        EnrollmentAudit.objects.create(
            employee=employee,
            emp_code_snapshot=emp_code,
            action=action,
            performed_by='system/enroll_from_camera',
            ip_address='127.0.0.1',
            notes=(
                f"{saved} samples captured from camera '{camera.name}' "
                f"(id={camera_id}). {old_count} old samples archived."
            ),
        )

        # ── Rebuild recognition index ─────────────────────────────────────────
        self.stdout.write("\nRebuilding recognition index...")
        try:
            from employees.tasks import retrain_recognizer_task
            retrain_recognizer_task.delay()
            self.stdout.write(self.style.SUCCESS("  Index rebuild queued via Celery."))
        except Exception:
            ok = train_recognizer()
            msg = "  Index rebuilt synchronously." if ok else "  Index rebuild returned False — check logs."
            self.stdout.write(self.style.SUCCESS(msg) if ok else self.style.WARNING(msg))

        self.stdout.write("")
        self.stdout.write(self.style.SUCCESS(sep))
        self.stdout.write(self.style.SUCCESS(
            f"  SUCCESS: {employee.name} ({emp_code}) enrolled with"
        ))
        self.stdout.write(self.style.SUCCESS(
            f"  {saved} samples from camera '{camera.name}'."
        ))
        self.stdout.write(self.style.SUCCESS(
            "  Recognition will now use these camera-matched embeddings."
        ))
        self.stdout.write(self.style.SUCCESS(sep))
        self.stdout.write("")
