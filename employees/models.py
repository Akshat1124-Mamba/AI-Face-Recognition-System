"""
models.py
---------
Database schema for the Enterprise Face Recognition Attendance System.

SCHEMA CHANGES in this version vs Phase 2:
  - FaceSample.embedding: JSONField → BinaryField
      Raw float32 bytes, lossless, 40% smaller, 10x faster to load.
      Migration: 0003_facesample_embedding_binary.py (created separately).
  - AttendanceLog.recognized_at: new DateTimeField for actual recognition
      time (vs auto_now_add timestamp which records DB-write time). Prevents
      attendance time drift from Celery queue backlog.
  - AttendanceLog: added camera-specific indexes for dashboard queries.
  - Employee: added department field and re-enrollment support fields.
  - FaceSample: added quality_score, pose_yaw, pose_pitch, is_active fields
      for audit trail and selective re-training.
  - EnrollmentAudit: new model for GDPR/DPDP compliance audit trail.
"""
from django.db import models
from django.utils import timezone


class Branch(models.Model):
    """A Enterprise branch/plant location, e.g. 'Nagpur Plant', 'HO Raipur'."""
    name = models.CharField(max_length=100, unique=True)
    code = models.CharField(max_length=20, unique=True, blank=True, default='')
    is_active = models.BooleanField(default=True)

    class Meta:
        ordering = ['name']
        verbose_name_plural = 'Branches'

    def __str__(self):
        return self.name


class Department(models.Model):
    """Department within a branch — for HR reporting and filtering."""
    name = models.CharField(max_length=100)
    branch = models.ForeignKey(Branch, on_delete=models.CASCADE, related_name='departments')

    class Meta:
        unique_together = ('name', 'branch')
        ordering = ['name']

    def __str__(self):
        return f"{self.name} ({self.branch.name})"


class Employee(models.Model):
    emp_code = models.CharField(max_length=20, unique=True, db_index=True)
    name = models.CharField(max_length=100)
    branch = models.ForeignKey(
        Branch, on_delete=models.SET_NULL, null=True, related_name='employees'
    )
    department = models.ForeignKey(
        Department, on_delete=models.SET_NULL, null=True, blank=True, related_name='employees'
    )
    is_trained = models.BooleanField(
        default=False,
        help_text="True once the face recognition index has been rebuilt after this employee's samples were saved."
    )
    is_active = models.BooleanField(
        default=True,
        help_text="Inactive employees are excluded from the recognition index. Use this instead of deleting."
    )
    
    ENROLLMENT_HEALTH_CHOICES = [
        ('CLEAN', 'Clean'),
        ('TIER_A', 'Tier A (Urgent)'),
        ('TIER_B_CONTAMINATED', 'Tier B (Contaminated)'),
        ('TIER_B_UNDERSAMPLED', 'Tier B (Undersampled)')
    ]
    enrollment_health = models.CharField(max_length=30, choices=ENROLLMENT_HEALTH_CHOICES, default='CLEAN')

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    contractor_code = models.CharField(
        max_length=50, blank=True, null=True,
        help_text="Code of the contractor from LABOURWORKS_LIVE"
    )
    contractor_name = models.CharField(
        max_length=150, blank=True, null=True,
        help_text="Name of the contractor from LABOURWORKS_LIVE"
    )

    # GDPR / DPDP Act — biometric consent must be tracked explicitly.
    biometric_consent_given = models.BooleanField(default=False)
    biometric_consent_date = models.DateTimeField(null=True, blank=True)
    biometric_consent_withdrawn = models.BooleanField(
        default=False,
        help_text="If True, this employee has withdrawn consent. Their embeddings should be deleted."
    )
    biometric_consent_withdrawn_date = models.DateTimeField(null=True, blank=True)

    # --- Restored fields (already present in the DB via migration 0004 —
    #     these were missing from this file, which made any Employee INSERT
    #     fail with a NOT NULL constraint error). ---------------------------
    email = models.EmailField(
        blank=True, default='',
        help_text="Corporate email address for HR reports and notifications."
    )
    phone = models.CharField(
        blank=True, default='', max_length=20,
        help_text="Mobile/direct number for HR notifications."
    )
    photo = models.ImageField(
        blank=True, null=True, upload_to='employee_photos/',
        help_text="Official HR headshot (separate from face recognition samples)."
    )
    designation = models.CharField(
        blank=True, default='', max_length=100,
        help_text='Job title / designation, e.g. "Senior Engineer".'
    )
    shift_start = models.TimeField(
        blank=True, null=True,
        help_text="Scheduled shift start time (for late arrival detection)."
    )
    shift_end = models.TimeField(
        blank=True, null=True,
        help_text="Scheduled shift end time (for early departure detection)."
    )
    notes = models.TextField(
        blank=True, default='',
        help_text="HR notes (medical leave, special access, etc.)."
    )

    class Meta:
        ordering = ['emp_code']
        indexes = [
            models.Index(fields=['emp_code']),
            models.Index(fields=['branch', 'is_active']),
        ]

    def __str__(self):
        return f"{self.emp_code} - {self.name}"

    def get_active_samples(self):
        """Return only active (non-archived) face samples."""
        return self.face_samples.filter(is_active=True)

    def withdraw_biometric_consent(self):
        """
        GDPR/DPDP right-to-erasure handler.
        Deactivates all face samples and marks consent withdrawn.
        """
        self.face_samples.update(is_active=False)
        self.is_trained = False
        self.biometric_consent_withdrawn = True
        self.biometric_consent_withdrawn_date = timezone.now()
        self.save(update_fields=[
            'is_trained', 'biometric_consent_withdrawn',
            'biometric_consent_withdrawn_date'
        ])


class FaceSample(models.Model):
    """
    One captured face photo used to generate the employee's recognition embedding.

    embedding: Raw float32 bytes of the 512-d ArcFace embedding vector.
               Stored as BinaryField (not JSON) for lossless, efficient storage.
               Decode with: np.frombuffer(sample.embedding, dtype=np.float32)

    is_active: False for archived samples (re-enrollment or consent withdrawal).
               Inactive samples are excluded from train_recognizer().

    quality_score: InsightFace det_score at enrollment time (0-1).
                   Lower = poorer quality enrollment sample.

    pose_yaw, pose_pitch: Face pose angles in degrees at capture time.
                          Stored for audit and potential quality-based re-training.
    """
    employee = models.ForeignKey(
        Employee, on_delete=models.CASCADE, related_name='face_samples'
    )
    image = models.ImageField(upload_to='face_samples/')
    embedding = models.BinaryField(
        null=True, blank=True,
        help_text="512-d ArcFace embedding as raw float32 bytes. "
                  "Decode with: np.frombuffer(sample.embedding, dtype=np.float32)."
    )
    is_active = models.BooleanField(
        default=True,
        help_text="Set False to archive without deleting — excluded from the recognition index."
    )
    quality_score = models.FloatField(
        null=True, blank=True,
        help_text="InsightFace detection confidence at enrollment time (0-1, higher = better)."
    )
    pose_yaw = models.FloatField(null=True, blank=True, help_text="Face yaw (left/right) in degrees.")
    pose_pitch = models.FloatField(null=True, blank=True, help_text="Face pitch (up/down) in degrees.")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['employee', 'is_active']),
        ]

    def __str__(self):
        return f"Sample for {self.employee.emp_code} ({self.created_at:%Y-%m-%d %H:%M})"

    @property
    def embedding_vector(self):
        """Decode the stored bytes to a numpy float32 array."""
        if self.embedding is None:
            return None
        import numpy as np
        raw = bytes(self.embedding) if isinstance(self.embedding, memoryview) else self.embedding
        return np.frombuffer(raw, dtype=np.float32)


class Camera(models.Model):
    STATUS_CHOICES = [
        ('OK', 'OK'),
        ('DISCONNECTED', 'Disconnected'),
        ('ERROR', 'Error'),
        ('UNKNOWN', 'Unknown'),
    ]
    DIRECTION_CHOICES = [('IN', 'Entry'), ('OUT', 'Exit'), ('BOTH', 'Both')]

    name = models.CharField(max_length=100)
    location = models.CharField(max_length=200, blank=True)
    branch = models.ForeignKey(
        Branch, on_delete=models.SET_NULL, null=True, blank=True, related_name='cameras'
    )
    rtsp_url = models.CharField(
        max_length=500,
        help_text="RTSP URL of the camera, e.g. rtsp://user:pass@192.0.2.10:554/stream1. "
                  "Passwords with @ must be URL-encoded as %40."
    )
    direction = models.CharField(
        max_length=4, choices=DIRECTION_CHOICES, default='BOTH',
        help_text="Whether this camera observes entry, exit, or both."
    )
    is_active = models.BooleanField(default=True)
    last_heartbeat = models.DateTimeField(null=True, blank=True)
    last_status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='UNKNOWN')
    last_status_detail = models.CharField(max_length=500, blank=True)

    # Per-camera similarity threshold override (optional).
    # If set, overrides FACE_REC['SIMILARITY_THRESHOLD'] for this specific camera.
    # Useful when one camera has consistently worse image quality than others.
    similarity_threshold_override = models.FloatField(
        null=True, blank=True,
        help_text="Override the global similarity threshold for this camera only. "
                  "Leave blank to use the global setting."
    )
    fps_target = models.PositiveSmallIntegerField(
        default=5,
        help_text="Target frames-per-second for recognition processing. Higher = more CPU."
    )
    cooldown_seconds = models.IntegerField(default=0)
    location_type = models.CharField(max_length=50, blank=True, default='')
    priority = models.SmallIntegerField(default=0)
    sequence = models.IntegerField(default=0)

    # Per-camera Region Of Interest (ROI) configuration.
    # Stored as fractions (0.0–1.0) of frame width/height so it is
    # resolution-independent and works on both main-stream and sub-stream.
    # Example: {"x1_pct": 0.20, "y1_pct": 0.0, "x2_pct": 0.80, "y2_pct": 1.0}
    # Null / empty dict → use the full frame (no ROI crop).
    roi_config = models.JSONField(
        null=True,
        blank=True,
        default=None,
        help_text=(
            "Region of interest as percentage fractions of frame size: "
            '{"x1_pct": 0.0, "y1_pct": 0.0, "x2_pct": 1.0, "y2_pct": 1.0}. '
            "Null = full frame. Values must be in [0, 1]."
        ),
    )

    class Meta:
        ordering = ['branch', 'name']

    def __str__(self):
        return f"{self.name} ({self.location})"

    def effective_threshold(self):
        from django.conf import settings
        if self.similarity_threshold_override is not None:
            return self.similarity_threshold_override
        return settings.FACE_REC['SIMILARITY_THRESHOLD']

    def get_roi_pixels(self, frame_width: int, frame_height: int):
        """
        Convert the roi_config percentage fractions to absolute pixel coordinates.
        Supports both flat {"x1_pct": ...} and nested {"detection_zone": {"x1_pct": ...}} JSON.
        Returns (x1, y1, x2, y2) pixel box, or None if no ROI is configured.
        """
        roi = self.roi_config
        if not roi:
            return None
        
        # If using the new nested format, extract the detection_zone specifically.
        if 'detection_zone' in roi:
            roi = roi['detection_zone']
            
        try:
            x1 = max(0, int(roi.get('x1_pct', 0.0) * frame_width))
            y1 = max(0, int(roi.get('y1_pct', 0.0) * frame_height))
            x2 = min(frame_width, int(roi.get('x2_pct', 1.0) * frame_width))
            y2 = min(frame_height, int(roi.get('y2_pct', 1.0) * frame_height))
            if x2 <= x1 or y2 <= y1:
                return None
            return x1, y1, x2, y2
        except (KeyError, TypeError, ValueError):
            return None

    def get_recognition_zone_pixels(self, frame_width: int, frame_height: int):
        """
        Convert the recognition_zone percentage fractions to absolute pixel coordinates.
        Returns (x1, y1, x2, y2) pixel box, or None if no recognition zone is configured.
        """
        roi = self.roi_config
        if not roi or 'recognition_zone' not in roi:
            return None
            
        zone = roi['recognition_zone']
        try:
            x1 = max(0, int(zone.get('x1_pct', 0.0) * frame_width))
            y1 = max(0, int(zone.get('y1_pct', 0.0) * frame_height))
            x2 = min(frame_width, int(zone.get('x2_pct', 1.0) * frame_width))
            y2 = min(frame_height, int(zone.get('y2_pct', 1.0) * frame_height))
            if x2 <= x1 or y2 <= y1:
                return None
            return x1, y1, x2, y2
        except (KeyError, TypeError, ValueError):
            return None


class AttendanceLog(models.Model):
    IN = 'IN'
    OUT = 'OUT'
    DIRECTION_CHOICES = [(IN, 'IN'), (OUT, 'OUT')]

    employee = models.ForeignKey(
        Employee, on_delete=models.SET_NULL, null=True, blank=True, related_name='attendance_logs'
    )
    camera = models.ForeignKey(
        Camera, on_delete=models.SET_NULL, null=True, blank=True
    )
    direction = models.CharField(max_length=3, choices=DIRECTION_CHOICES, null=True, blank=True)

    # recognized_at: actual moment of recognition (vs timestamp = DB write time)
    # FIX: Pass this from watch_cameras.py to prevent Celery-queue-lag timestamp drift.
    recognized_at = models.DateTimeField(
        null=True, blank=True,
        help_text="Actual moment the face was recognized by the camera worker. "
                  "May differ from timestamp if there was Celery queue lag."
    )
    timestamp = models.DateTimeField(auto_now_add=True, help_text="DB write time (may lag recognized_at).")

    confidence_score = models.FloatField(null=True, blank=True, help_text="Cosine similarity at recognition time.")
    snapshot_image = models.ImageField(upload_to='attendance_snapshots/%Y/%m/%d/', null=True, blank=True)
    is_recognized = models.BooleanField(default=True, help_text="False for unrecognized faces flagged for HR review.")

    # Anti-spoofing result
    liveness_score = models.FloatField(
        null=True, blank=True,
        help_text="Anti-spoofing liveness score (0-1). <0.25 = possible photo/screen spoof."
    )
    is_flagged_spoof = models.BooleanField(
        default=False,
        help_text="True if the anti-spoofing check flagged this as a possible spoof attempt."
    )
    quality_score = models.FloatField(
        null=True, blank=True,
        help_text="FaceQualityGate composite score at time of recognition (0-1)."
    )

    # Denormalized snapshot of the employee's code/name at recognition time —
    # preserved even if the Employee row is later deleted (employee FK is
    # on_delete=SET_NULL), so historical attendance records stay readable.
    emp_code = models.CharField(max_length=20, null=True, blank=True, db_index=True)
    emp_name = models.CharField(max_length=100, null=True, blank=True)

    # --- Attendance <-> GroupCapture sync (SYNC-1) --------------------------
    # correlation_id ties this row to the exact GroupCapture written in the
    # same transaction by log_attendance_with_capture_task, and to the
    # camera-worker/Celery log lines for the same event.
    correlation_id = models.CharField(max_length=64, null=True, blank=True, db_index=True)
    group_capture = models.ForeignKey(
        'GroupCapture', null=True, blank=True, on_delete=models.SET_NULL,
        related_name='attendance_logs',
        help_text="The wide-frame GroupCapture written atomically alongside this log "
                  "(SYNC-1). A recognized (is_recognized=True) row is guaranteed to "
                  "have one — they are written in the same DB transaction."
    )

    class Meta:
        ordering = ['-recognized_at', '-timestamp']
        indexes = [
            models.Index(fields=['employee', 'recognized_at']),
            models.Index(fields=['recognized_at']),
            models.Index(fields=['camera', 'recognized_at']),
            models.Index(fields=['is_recognized']),
            models.Index(fields=['employee', 'timestamp']),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=['correlation_id'],
                condition=models.Q(correlation_id__isnull=False),
                name='unique_attendance_correlation'
            )
        ]

    def __str__(self):
        who = self.employee.emp_code if self.employee else 'UNRECOGNIZED'
        t = self.recognized_at or self.timestamp
        return f"{who} - {self.direction} @ {t:%Y-%m-%d %H:%M:%S}"

    @property
    def effective_timestamp(self):
        """The best available timestamp for this event."""
        return self.recognized_at or self.timestamp

    @property
    def snapshot_file_exists(self):
        """Check if the snapshot_image file actually exists on disk."""
        if self.snapshot_image:
            try:
                import os
                return os.path.exists(self.snapshot_image.path)
            except Exception:
                return False
        return False

    @property
    def fallback_photo_url(self):
        """
        Return snapshot_image URL if file exists on disk.
        If missing, fall back to employee's face sample image or photo URL if available.
        """
        if self.snapshot_file_exists:
            return self.snapshot_image.url

        if self.employee:
            sample = self.employee.face_samples.filter(is_active=True).first()
            if sample and sample.image:
                try:
                    import os
                    if os.path.exists(sample.image.path):
                        return sample.image.url
                except Exception:
                    pass
            if self.employee.photo:
                try:
                    import os
                    if os.path.exists(self.employee.photo.path):
                        return self.employee.photo.url
                except Exception:
                    pass
        return None


class SystemAlert(models.Model):
    """
    Operational alerts (camera down, index stale, spoof attempt, etc.) shown
    on the admin/health dashboards. Restored to match migration 0004 — the
    table already existed in the DB but the model class was missing here.
    """
    SEVERITY_CHOICES = [('INFO', 'Info'), ('WARNING', 'Warning'), ('CRITICAL', 'Critical')]
    CATEGORY_CHOICES = [
        ('CAMERA', 'Camera'), ('INDEX', 'Recognition Index'),
        ('SPOOF', 'Spoof Attempt'), ('SECURITY', 'Security'), ('SYSTEM', 'System'),
    ]

    severity = models.CharField(max_length=10, choices=SEVERITY_CHOICES, default='INFO', db_index=True)
    category = models.CharField(max_length=20, choices=CATEGORY_CHOICES, default='SYSTEM', db_index=True)
    title = models.CharField(max_length=200)
    message = models.TextField()
    source = models.CharField(max_length=100, blank=True, help_text="e.g. 'Camera: Gate 1', 'FAISS index'")
    camera = models.ForeignKey(Camera, on_delete=models.SET_NULL, null=True, blank=True)
    attendance_log = models.ForeignKey('AttendanceLog', on_delete=models.SET_NULL, null=True, blank=True)
    is_resolved = models.BooleanField(default=False, db_index=True)
    resolved_by = models.CharField(max_length=100, blank=True)
    resolved_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['severity', 'is_resolved', 'created_at']),
        ]

    def __str__(self):
        return f"[{self.severity}] {self.title}"


class GroupCapture(models.Model):
    """
    A single camera frame where 2+ people were detected at once.

    NOTE: this model backs the "Group Captures" page. Its table already
    existed in the database (migration 0005_group_capture) but the model
    class itself was missing from this file, so the page had nothing to
    query against. Restored here to match the existing migration exactly
    (no new migration needed).
    """
    captured_at = models.DateTimeField(
        db_index=True,
        help_text="Moment when the group frame was captured by the camera worker."
    )
    camera = models.ForeignKey(
        Camera, on_delete=models.SET_NULL, null=True, blank=True, related_name='group_captures'
    )
    snapshot_image = models.ImageField(
        upload_to='group_captures/%Y/%m/%d/', null=True, blank=True,
        help_text="Annotated full-frame group photo with bounding boxes and name labels."
    )
    face_count = models.PositiveIntegerField(default=0, help_text="Total number of faces detected in this frame.")
    recognized_count = models.PositiveIntegerField(default=0, help_text="Number of faces that were successfully identified.")
    member_details = models.JSONField(
        default=list,
        help_text="List of per-face detail dicts: [{emp_code, name, similarity, box:[x,y,w,h]}, ...]"
    )
    members = models.ManyToManyField(
        Employee, blank=True, related_name='group_captures',
        help_text="Recognized employees present in this group capture."
    )

    # --- Attendance <-> GroupCapture sync (SYNC-1) --------------------------
    correlation_id = models.CharField(max_length=64, null=True, blank=True, db_index=True)
    is_attendance_linked = models.BooleanField(
        default=False,
        help_text="True only for captures written by log_attendance_with_capture_task "
                  "(SYNC-1) — i.e. this capture is guaranteed to have a matching "
                  "AttendanceLog row. False for general foot-traffic captures saved by "
                  "the periodic _maybe_save_group_capture() path, which may contain "
                  "unenrolled/visitor faces with no attendance row at all."
    )

    class Meta:
        ordering = ['-captured_at']
        verbose_name = 'Group Capture'
        verbose_name_plural = 'Group Captures'
        indexes = [
            models.Index(fields=['captured_at']),
            models.Index(fields=['camera', 'captured_at']),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=['correlation_id'],
                condition=models.Q(correlation_id__isnull=False),
                name='unique_group_capture_correlation'
            )
        ]

    def __str__(self):
        return f"Group capture @ {self.captured_at:%Y-%m-%d %H:%M:%S} ({self.face_count} faces)"


class EnrollmentAudit(models.Model):
    """
    GDPR/DPDP compliance audit trail for enrollment and re-enrollment events.
    Every enrollment action that modifies biometric data is logged here.
    """
    ACTION_CHOICES = [
        ('ENROLL', 'Initial Enrollment'),
        ('RE_ENROLL', 'Re-Enrollment'),
        ('SAMPLE_ADD', 'Sample Added'),
        ('SAMPLE_REMOVE', 'Sample Removed'),
        ('CONSENT_GIVEN', 'Consent Given'),
        ('CONSENT_WITHDRAWN', 'Consent Withdrawn'),
        ('DELETE', 'Employee Deleted'),
    ]

    employee = models.ForeignKey(
        Employee, on_delete=models.SET_NULL, null=True, related_name='audit_logs'
    )
    emp_code_snapshot = models.CharField(
        max_length=20,
        help_text="Employee code at time of action (preserved even if employee is deleted)."
    )
    action = models.CharField(max_length=30, choices=ACTION_CHOICES)
    performed_by = models.CharField(max_length=100, blank=True, help_text="Username or 'system'.")
    performed_at = models.DateTimeField(auto_now_add=True)
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    notes = models.TextField(blank=True)

    class Meta:
        ordering = ['-performed_at']
        indexes = [
            models.Index(fields=['emp_code_snapshot', 'performed_at']),
        ]

    def __str__(self):
        return f"{self.action} - {self.emp_code_snapshot} @ {self.performed_at:%Y-%m-%d %H:%M}"


class RecognitionAttempt(models.Model):
    """
    Phase 2 Telemetry: Records every single face match attempt for calibration
    and debugging.
    """
    timestamp = models.DateTimeField(auto_now_add=True, db_index=True)
    camera_id = models.IntegerField(null=True, blank=True)
    track_id = models.IntegerField(null=True, blank=True)
    
    # Face properties
    face_width = models.IntegerField(null=True, blank=True)
    face_height = models.IntegerField(null=True, blank=True)
    detection_score = models.FloatField(null=True, blank=True)
    blur_score = models.FloatField(null=True, blank=True)
    yaw = models.FloatField(null=True, blank=True)
    pitch = models.FloatField(null=True, blank=True)
    
    # Match logic details
    top1_emp_code = models.CharField(max_length=50, null=True, blank=True, db_index=True)
    top1_similarity = models.FloatField(null=True, blank=True)
    top2_emp_code = models.CharField(max_length=50, null=True, blank=True)
    top2_similarity = models.FloatField(null=True, blank=True)
    centroid_similarity = models.FloatField(null=True, blank=True)
    
    # Thresholds applied
    threshold_used = models.FloatField(null=True, blank=True)
    margin_required = models.FloatField(null=True, blank=True)
    margin_actual = models.FloatField(null=True, blank=True)
    sample_count_for_top1 = models.IntegerField(null=True, blank=True)
    
    OUTCOME_CHOICES = [
        ('MATCHED', 'MATCHED'),
        ('REJECTED_THRESHOLD', 'REJECTED_THRESHOLD'),
        ('REJECTED_CENTROID', 'REJECTED_CENTROID'),
        ('REJECTED_MARGIN', 'REJECTED_MARGIN'),
        ('REJECTED_MUTUAL_EXCLUSIVITY', 'REJECTED_MUTUAL_EXCLUSIVITY'),
        ('NO_FACE_DETECTED', 'NO_FACE_DETECTED'),
        ('QUALITY_REJECTED', 'QUALITY_REJECTED'),
    ]
    outcome = models.CharField(max_length=50, choices=OUTCOME_CHOICES, db_index=True)

    class Meta:
        ordering = ['-timestamp']

    def __str__(self):
        return f"{self.outcome} (Top1: {self.top1_emp_code} @ {self.top1_similarity})"
