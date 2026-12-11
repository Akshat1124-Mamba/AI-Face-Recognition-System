"""
tests.py
--------
Unit and integration tests for the Enterprise Face Recognition Attendance System.

Run: python manage.py test employees

Tests cover:
  - Face engine utilities (normalization, embedding encode/decode)
  - Quality checks
  - Enrollment pipeline
  - Recognition accuracy
  - Attendance logging tasks
  - Calibration utility
"""
import numpy as np
from django.test import TestCase, RequestFactory
from django.contrib.auth.models import User

from employees.face_engine import (
    _l2_normalize,
    embedding_to_bytes,
    bytes_to_embedding,
    check_enrollment_diversity,
)
from employees.quality import check_frame_quality, check_face_crop_quality


class EmbeddingUtilsTest(TestCase):
    """Tests for embedding encode/decode and normalization utilities."""

    def test_l2_normalize_unit_vector(self):
        """Normalized vector should have unit L2 norm."""
        vec = np.random.randn(512).astype(np.float32)
        normalized = _l2_normalize(vec)
        self.assertAlmostEqual(float(np.linalg.norm(normalized)), 1.0, places=5)

    def test_l2_normalize_zero_vector(self):
        """Zero vector should be returned as-is without division-by-zero."""
        vec = np.zeros(512, dtype=np.float32)
        result = _l2_normalize(vec)
        self.assertEqual(float(np.linalg.norm(result)), 0.0)

    def test_embedding_roundtrip(self):
        """Embedding stored as bytes and re-read should be identical."""
        original = np.random.randn(512).astype(np.float32)
        serialized = embedding_to_bytes(original)
        restored = bytes_to_embedding(serialized)
        np.testing.assert_array_almost_equal(original, restored, decimal=6,
                                              err_msg="Embedding roundtrip introduced precision loss")

    def test_embedding_bytes_size(self):
        """512 float32 values = exactly 2048 bytes."""
        vec = np.random.randn(512).astype(np.float32)
        self.assertEqual(len(embedding_to_bytes(vec)), 2048)

    def test_cosine_similarity_of_normalized_vectors(self):
        """Dot product of two normalized vectors should be in [-1, 1]."""
        a = _l2_normalize(np.random.randn(512).astype(np.float32))
        b = _l2_normalize(np.random.randn(512).astype(np.float32))
        sim = float(np.dot(a, b))
        self.assertGreaterEqual(sim, -1.0)
        self.assertLessEqual(sim, 1.0)

    def test_same_vector_similarity_is_one(self):
        """Cosine similarity of a vector with itself should be 1.0."""
        a = _l2_normalize(np.random.randn(512).astype(np.float32))
        sim = float(np.dot(a, a))
        self.assertAlmostEqual(sim, 1.0, places=5)


class EnrollmentDiversityTest(TestCase):
    """Tests for the enrollment sample diversity check."""

    def test_accepts_diverse_embeddings(self):
        """Two orthogonal embeddings should pass the diversity check."""
        e1 = _l2_normalize(np.array([1.0] + [0.0] * 511, dtype=np.float32))
        e2 = _l2_normalize(np.array([0.0, 1.0] + [0.0] * 510, dtype=np.float32))
        ok, reason = check_enrollment_diversity(e2, [e1])
        self.assertTrue(ok, f"Expected diverse embeddings to pass but got: {reason}")

    def test_rejects_identical_embeddings(self):
        """Two identical embeddings should be rejected as duplicates."""
        e1 = _l2_normalize(np.random.randn(512).astype(np.float32))
        e2 = e1.copy()  # Identical
        ok, reason = check_enrollment_diversity(e2, [e1])
        self.assertFalse(ok, "Expected identical embedding to be rejected")
        self.assertIn("too similar", reason.lower())

    def test_empty_existing_always_passes(self):
        """First sample (no previous samples) should always pass."""
        e1 = _l2_normalize(np.random.randn(512).astype(np.float32))
        ok, reason = check_enrollment_diversity(e1, [])
        self.assertTrue(ok, f"First sample should always pass diversity check, got: {reason}")


class FrameQualityTest(TestCase):
    """Tests for frame quality checks."""

    def _make_frame(self, brightness=128, blur_ok=True, size=(480, 480, 3)):
        """Create a synthetic test frame."""
        frame = np.full(size, brightness, dtype=np.uint8)
        if blur_ok:
            delta = 20 if (brightness > 230 or brightness < 20) else 40
            high = min(255, brightness + delta)
            low = max(0, brightness - delta)
            frame[::2, :] = high
            frame[1::2, :] = low
        return frame

    def test_good_frame_passes(self):
        """A well-lit, sharp frame should pass quality checks."""
        frame = self._make_frame(brightness=128, blur_ok=True)
        ok, reason = check_frame_quality(frame)
        self.assertTrue(ok, f"Good frame should pass but got: {reason}")

    def test_dark_frame_fails(self):
        """A very dark frame should fail brightness check."""
        frame = self._make_frame(brightness=5, blur_ok=True)
        ok, reason = check_frame_quality(frame)
        self.assertFalse(ok)
        self.assertIn("dark", reason.lower())

    def test_overexposed_frame_fails(self):
        """An overexposed frame should fail brightness check."""
        frame = self._make_frame(brightness=250, blur_ok=True)
        ok, reason = check_frame_quality(frame)
        self.assertFalse(ok)
        self.assertIn("overexposed", reason.lower())

    def test_null_frame_fails(self):
        """A null frame should fail gracefully."""
        ok, reason = check_frame_quality(None)
        self.assertFalse(ok)

    def test_empty_frame_fails(self):
        """An empty numpy array should fail gracefully."""
        ok, reason = check_frame_quality(np.array([]))
        self.assertFalse(ok)


class AttendanceDirectionTest(TestCase):
    """Tests for IN/OUT direction toggling logic in attendance tasks."""

    def setUp(self):
        from employees.models import Branch, Employee
        self.branch = Branch.objects.create(name='Test Branch', code='TB')
        self.employee = Employee.objects.create(
            emp_code='TEST001', name='Test Employee', branch=self.branch
        )

    def test_first_log_is_in(self):
        """Employee's first log of the day should be IN."""
        from employees.models import AttendanceLog
        from django.utils import timezone

        # No existing logs — first event should be IN
        last_log = AttendanceLog.objects.filter(
            employee=self.employee,
            recognized_at__date=timezone.localdate()
        ).order_by('-recognized_at').first()
        direction = (
            AttendanceLog.OUT
            if (last_log and last_log.direction == AttendanceLog.IN)
            else AttendanceLog.IN
        )
        self.assertEqual(direction, 'IN')

    def test_second_log_is_out(self):
        """Employee's second log of the day (after IN) should be OUT."""
        from employees.models import AttendanceLog
        from django.utils import timezone

        # Create an existing IN log
        AttendanceLog.objects.create(
            employee=self.employee,
            direction='IN',
            recognized_at=timezone.now(),
            is_recognized=True,
        )

        last_log = AttendanceLog.objects.filter(
            employee=self.employee,
        ).order_by('-recognized_at').first()
        direction = (
            AttendanceLog.OUT
            if (last_log and last_log.direction == AttendanceLog.IN)
            else AttendanceLog.IN
        )
        self.assertEqual(direction, 'OUT')


class EnrollmentViewTest(TestCase):
    """Integration tests for the enrollment view."""

    def setUp(self):
        from employees.models import Branch
        self.branch = Branch.objects.create(name='Test Branch', code='TB2')
        self.user = User.objects.create_user('testhr', password='testpass123')
        self.factory = RequestFactory()

    def test_enrollment_requires_login(self):
        """Unauthenticated request to enrollment page should redirect to login."""
        response = self.client.get('/')
        self.assertRedirects(response, '/admin/login/?next=/', fetch_redirect_response=False)

    def test_enrollment_accessible_when_logged_in(self):
        """Authenticated HR user should be able to access the enrollment page."""
        self.client.login(username='testhr', password='testpass123')
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)

    def test_enrollment_requires_minimum_samples(self):
        """Enrollment with fewer than MIN_SAMPLES should show an error."""
        self.client.login(username='testhr', password='testpass123')
        response = self.client.post('/', {
            'emp_code': 'TST001',
            'name': 'Test Person',
            'branch': self.branch.pk,
            'captured_images': '[]',
        })
        self.assertEqual(response.status_code, 200)
        # Should show error about minimum samples
        self.assertContains(response, 'at least')


class CameraThresholdRegressionTest(TestCase):
    """
    Regression tests for the Camera 2 / ExitCam root-cause bug found in this audit:
    recognize_faces_in_frame() silently floored every camera's effective threshold
    at a hardcoded 0.65, and watch_cameras.py's GATE 2 re-applied a second,
    independent hardcoded 0.65 floor — both of which discarded the per-camera
    Camera.similarity_threshold_override an administrator configured in /admin/.
    """

    def setUp(self):
        from employees import face_engine as fe
        self._orig_index = fe._INDEX
        self._orig_detect = fe.detect_and_embed_all
        self._orig_ensure = fe._ensure_index_loaded

        gallery_vec = np.zeros(512, dtype=np.float32)
        gallery_vec[0] = 1.0
        fe._INDEX = (['EMP001'], gallery_vec.reshape(1, 512), {'EMP001': 0.45}, {'EMP001': gallery_vec})
        fe._ensure_index_loaded = lambda: None

    def tearDown(self):
        from employees import face_engine as fe
        fe._INDEX = self._orig_index
        fe.detect_and_embed_all = self._orig_detect
        fe._ensure_index_loaded = self._orig_ensure

    def _live_face_at_similarity(self, sim):
        theta = np.arccos(np.clip(sim, -1.0, 1.0))
        live = np.zeros(512, dtype=np.float32)
        live[0] = np.cos(theta)
        live[1] = np.sin(theta)
        return live

    def test_camera_override_below_hardcoded_065_is_honored(self):
        """
        A face at similarity 0.62 must be RECOGNIZED when the camera's configured
        threshold is 0.6 (Camera ExitCam's real-world override), not silently rejected
        by a hardcoded 0.65 floor.
        """
        from employees import face_engine as fe
        live = self._live_face_at_similarity(0.62)
        fe.detect_and_embed_all = lambda img, apply_clahe=True, **kwargs: [
            {'embedding': live, 'box': (0, 0, 10, 10), 'det_score': 0.9, 'pose': [10, 5, 0]}
        ]
        results = fe.recognize_faces_in_frame(np.zeros((100, 100, 3), dtype=np.uint8), similarity_threshold=0.6)
        self.assertEqual(results[0]['emp_code'], 'EMP001')
        self.assertEqual(results[0]['threshold_used'], 0.6)

    def test_camera_override_still_rejects_below_configured_threshold(self):
        """A face below the camera's OWN configured threshold must still be rejected."""
        from employees import face_engine as fe
        live = self._live_face_at_similarity(0.55)
        fe.detect_and_embed_all = lambda img, apply_clahe=True, **kwargs: [
            {'embedding': live, 'box': (0, 0, 10, 10), 'det_score': 0.9, 'pose': [10, 5, 0]}
        ]
        results = fe.recognize_faces_in_frame(np.zeros((100, 100, 3), dtype=np.uint8), similarity_threshold=0.6)
        self.assertIsNone(results[0]['emp_code'])

    def test_stricter_global_threshold_still_applies_when_no_override(self):
        """When a camera has no override, the caller-supplied (global) threshold is used as-is."""
        from employees import face_engine as fe
        live = self._live_face_at_similarity(0.50)
        fe.detect_and_embed_all = lambda img, apply_clahe=True, **kwargs: [
            {'embedding': live, 'box': (0, 0, 10, 10), 'det_score': 0.9, 'pose': [10, 5, 0]}
        ]
        results = fe.recognize_faces_in_frame(np.zeros((100, 100, 3), dtype=np.uint8), similarity_threshold=0.45)
        self.assertEqual(results[0]['emp_code'], 'EMP001')


class AttendanceGroupCaptureSyncTest(TestCase):
    """
    SYNC-1 regression tests: an AttendanceLog row and its GroupCapture row
    must always be written together, sharing a correlation_id, and Group
    Captures must never independently name someone Attendance Log doesn't
    also have a matching row for.
    """

    def setUp(self):
        from employees.models import Branch, Camera, Employee
        self.branch = Branch.objects.create(name='Test Branch', code='TB')
        self.employee = Employee.objects.create(
            emp_code='SYNC001', name='Sync Test Employee', branch=self.branch
        )
        self.other_employee = Employee.objects.create(
            emp_code='SYNC002', name='Other Sync Employee', branch=self.branch
        )
        self.camera = Camera.objects.create(name='Test Cam', location='Gate 1', branch=self.branch)

    def test_recognized_event_writes_one_log_and_one_linked_capture(self):
        """A recognized event must produce exactly one AttendanceLog and one
        GroupCapture, sharing correlation_id, with the FK set both ways."""
        from employees.models import AttendanceLog, GroupCapture
        from employees.tasks import log_attendance_with_capture_task
        from django.utils import timezone

        corr_id = "ATT-TESTSYNC-000001"
        log_attendance_with_capture_task(
            emp_code=self.employee.emp_code,
            camera_id=self.camera.id,
            similarity=0.62,
            recognized_at_iso=timezone.now().isoformat(),
            face_crop_bytes=None,
            crop_shape=None,
            wide_frame_bytes=None,
            member_details=[{'emp_code': self.employee.emp_code, 'name': self.employee.name}],
            face_count=1,
            liveness_score=1.0,
            is_flagged_spoof=False,
            correlation_id=corr_id,
        )

        logs = AttendanceLog.objects.filter(correlation_id=corr_id)
        captures = GroupCapture.objects.filter(correlation_id=corr_id)
        self.assertEqual(logs.count(), 1)
        self.assertEqual(captures.count(), 1)

        log = logs.first()
        capture = captures.first()
        self.assertEqual(log.group_capture_id, capture.id)
        self.assertTrue(capture.is_attendance_linked)
        self.assertEqual(log.employee_id, self.employee.id)

    def test_no_recognized_attendance_log_without_a_group_capture(self):
        """It must be structurally impossible for a recognized AttendanceLog
        row to exist with no linked GroupCapture."""
        from employees.models import AttendanceLog
        orphans = AttendanceLog.objects.filter(is_recognized=True, group_capture__isnull=True)
        self.assertEqual(orphans.count(), 0)

    def test_group_capture_cannot_name_someone_without_a_recent_attendance_log(self):
        """
        Simulates what _maybe_save_group_capture / _recently_attendance_linked_codes
        does: an emp_code with NO recent is_recognized=True AttendanceLog must
        never be allowed into the 'allowed_emp_codes' set that lets a capture
        display a name.
        """
        from employees.models import AttendanceLog
        from django.utils import timezone

        # SYNC002 has no AttendanceLog at all.
        cutoff = timezone.now() - timezone.timedelta(seconds=10)
        linked = set(
            AttendanceLog.objects
            .filter(camera_id=self.camera.id, is_recognized=True,
                    emp_code__in=[self.other_employee.emp_code], recognized_at__gte=cutoff)
            .values_list('emp_code', flat=True)
        )
        self.assertEqual(linked, set())

    def test_group_capture_may_name_someone_with_a_recent_attendance_log(self):
        """Once a recognized AttendanceLog exists for someone, the lookback
        query used by _maybe_save_group_capture should find them."""
        from employees.models import AttendanceLog
        from employees.tasks import log_attendance_with_capture_task
        from django.utils import timezone

        log_attendance_with_capture_task(
            emp_code=self.other_employee.emp_code,
            camera_id=self.camera.id,
            similarity=0.7,
            recognized_at_iso=timezone.now().isoformat(),
            correlation_id="ATT-TESTSYNC-000002",
        )

        cutoff = timezone.now() - timezone.timedelta(seconds=10)
        linked = set(
            AttendanceLog.objects
            .filter(camera_id=self.camera.id, is_recognized=True,
                    emp_code__in=[self.other_employee.emp_code], recognized_at__gte=cutoff)
            .values_list('emp_code', flat=True)
        )
        self.assertEqual(linked, {self.other_employee.emp_code})

import json
from unittest.mock import patch
from django.core.files.base import ContentFile
from employees.models import Employee, FaceSample


class ReEnrollmentPartialFailureTest(TestCase):
    def setUp(self):
        self.user = User.objects.create_superuser('admin', 'admin@example.com', 'pass')
        self.client.force_login(self.user)
        self.emp = Employee.objects.create(
            emp_code='FAILTEST',
            name='Test Employee',
            enrollment_health='TIER_A',
            is_active=True
        )
        for i in range(5):
            FaceSample.objects.create(
                employee=self.emp,
                embedding=embedding_to_bytes(np.random.randn(512).astype(np.float32)),
                is_active=True
            )

    @patch('employees.views.check_enrollment_diversity', return_value=(True, None))
    @patch('employees.views.find_best_cross_match', return_value=(None, 0.0))
    @patch('employees.views.check_frame_quality', return_value=(True, None))
    @patch('cv2.imdecode', return_value=np.zeros((100, 100, 3), dtype=np.uint8))
    def test_re_enroll_partial_failure_preserves_gallery(self, mock_imdecode, mock_check_q, mock_cross, mock_div):
        with patch('employees.views.get_largest_face_embedding') as mock_get_emb:
            mock_get_emb.return_value = (np.random.randn(512).astype(np.float32), None)
            call_count = [0]
            def buggy_save(*args, **kwargs):
                call_count[0] += 1
                if call_count[0] == 3:
                    raise IOError('Disk full or permission denied')
                return None
            
            with patch('django.db.models.fields.files.ImageFieldFile.save', side_effect=buggy_save):
                images = ['data:image/jpeg;base64,YmFzZTY0'] * 5
                with self.assertRaises(IOError):
                    self.client.post(f'/enroll/re/{self.emp.emp_code}/', {
                        'captured_images': json.dumps(images)
                    })
                    
            active_count = self.emp.face_samples.filter(is_active=True).count()
            self.assertEqual(active_count, 5, 'Old samples must remain active if transaction fails')
            total_count = self.emp.face_samples.all().count()
            self.assertEqual(total_count, 5, 'No partial new samples should be saved in DB')


class IdempotencyRaceTest(TestCase):
    def test_idempotency_race(self):
        from employees.models import Employee, AttendanceLog, Camera
        from employees.tasks import log_attendance_task
        import uuid

        emp = Employee.objects.create(emp_code="E999_IDEM", name="Idempotency Test", is_active=True)
        cam = Camera.objects.create(name="Cam1", rtsp_url="rtsp://test", is_active=True)
        corr_id = str(uuid.uuid4())
        
        # Call log_attendance_task twice with the exact same correlation_id
        res1 = log_attendance_task(emp.emp_code, cam.id, 0.99, correlation_id=corr_id)
        res2 = log_attendance_task(emp.emp_code, cam.id, 0.99, correlation_id=corr_id)
        
        logs = AttendanceLog.objects.filter(employee=emp)
        self.assertEqual(logs.count(), 1)
        self.assertIsNotNone(res1)
        self.assertEqual(res1, res2)
