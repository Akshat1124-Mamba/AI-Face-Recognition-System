"""
serializers.py
--------------
Django REST Framework serializers for the Enterprise Enterprise Attendance API.

Provides serializers for:
  - Employee (list + detail)
  - Camera
  - AttendanceLog
  - SystemAlert
  - FaceSample (read-only)
  - EnrollmentAudit (read-only)
"""
from rest_framework import serializers
from .models import (
    Employee, FaceSample, Camera, AttendanceLog,
    Branch, Department, EnrollmentAudit, SystemAlert,
)


class BranchSerializer(serializers.ModelSerializer):
    class Meta:
        model = Branch
        fields = ['id', 'name', 'code', 'is_active']


class DepartmentSerializer(serializers.ModelSerializer):
    branch_name = serializers.CharField(source='branch.name', read_only=True)

    class Meta:
        model = Department
        fields = ['id', 'name', 'branch', 'branch_name']


class FaceSampleSerializer(serializers.ModelSerializer):
    image_url = serializers.SerializerMethodField()

    class Meta:
        model = FaceSample
        fields = ['id', 'image_url', 'quality_score', 'pose_yaw', 'pose_pitch', 'is_active', 'created_at']
        read_only_fields = ['id', 'created_at']

    def get_image_url(self, obj):
        request = self.context.get('request')
        if obj.image and request:
            return request.build_absolute_uri(obj.image.url)
        return None


class EmployeeListSerializer(serializers.ModelSerializer):
    """Compact serializer for list views."""
    branch_name = serializers.CharField(source='branch.name', read_only=True)
    department_name = serializers.CharField(source='department.name', read_only=True)
    sample_count = serializers.SerializerMethodField()
    avatar_url = serializers.SerializerMethodField()

    class Meta:
        model = Employee
        fields = [
            'id', 'emp_code', 'name', 'email', 'designation',
            'branch', 'branch_name', 'department', 'department_name',
            'is_active', 'is_trained', 'sample_count', 'avatar_url',
            'biometric_consent_given', 'created_at',
        ]
        read_only_fields = ['id', 'created_at', 'is_trained']

    def get_sample_count(self, obj):
        return obj.face_samples.filter(is_active=True).count()

    def get_avatar_url(self, obj):
        request = self.context.get('request')
        sample = obj.face_samples.filter(is_active=True).first()
        if sample and sample.image and request:
            return request.build_absolute_uri(sample.image.url)
        if obj.photo and request:
            return request.build_absolute_uri(obj.photo.url)
        return None


class EmployeeDetailSerializer(EmployeeListSerializer):
    """Full serializer for detail/create/update views."""
    face_samples = FaceSampleSerializer(many=True, read_only=True)

    class Meta(EmployeeListSerializer.Meta):
        fields = EmployeeListSerializer.Meta.fields + [
            'phone', 'photo', 'shift_start', 'shift_end', 'notes',
            'biometric_consent_date', 'biometric_consent_withdrawn',
            'face_samples', 'updated_at',
        ]


class CameraSerializer(serializers.ModelSerializer):
    branch_name = serializers.CharField(source='branch.name', read_only=True)
    health_status = serializers.SerializerMethodField()

    class Meta:
        model = Camera
        fields = [
            'id', 'name', 'location', 'branch', 'branch_name',
            'direction', 'is_active', 'fps_target',
            'similarity_threshold_override',
            'last_heartbeat', 'last_status', 'last_status_detail',
            'health_status',
        ]
        read_only_fields = ['id', 'last_heartbeat', 'last_status', 'last_status_detail']
        extra_kwargs = {
            'rtsp_url': {'write_only': True},  # Never expose RTSP URLs in API responses
        }

    def get_health_status(self, obj):
        from django.utils import timezone
        from datetime import timedelta
        if not obj.last_heartbeat:
            return 'unknown'
        if (timezone.now() - obj.last_heartbeat).total_seconds() > 120:
            return 'offline'
        return obj.last_status or 'unknown'


class AttendanceLogSerializer(serializers.ModelSerializer):
    emp_code = serializers.CharField(source='employee.emp_code', read_only=True)
    emp_name = serializers.CharField(source='employee.name', read_only=True)
    branch_name = serializers.CharField(source='employee.branch.name', read_only=True)
    camera_name = serializers.CharField(source='camera.name', read_only=True)
    snapshot_url = serializers.SerializerMethodField()
    time = serializers.SerializerMethodField()

    class Meta:
        model = AttendanceLog
        fields = [
            'id', 'emp_code', 'emp_name', 'branch_name',
            'camera', 'camera_name',
            'direction', 'is_recognized', 'is_flagged_spoof',
            'confidence_score', 'quality_score', 'liveness_score',
            'recognized_at', 'timestamp', 'time',
            'snapshot_url',
        ]
        read_only_fields = ['id', 'timestamp']

    def get_snapshot_url(self, obj):
        request = self.context.get('request')
        if obj.snapshot_image and request:
            return request.build_absolute_uri(obj.snapshot_image.url)
        return None

    def get_time(self, obj):
        t = obj.recognized_at or obj.timestamp
        if t:
            from django.utils import timezone
            return timezone.localtime(t).strftime('%H:%M:%S')
        return None


class SystemAlertSerializer(serializers.ModelSerializer):
    class Meta:
        model = SystemAlert
        fields = [
            'id', 'severity', 'category', 'title', 'message', 'source',
            'is_resolved', 'resolved_by', 'resolved_at', 'created_at',
            'camera', 'attendance_log',
        ]
        read_only_fields = ['id', 'created_at', 'resolved_at']


class EnrollmentAuditSerializer(serializers.ModelSerializer):
    class Meta:
        model = EnrollmentAudit
        fields = [
            'id', 'emp_code_snapshot', 'action', 'performed_by',
            'performed_at', 'ip_address', 'notes',
        ]
        read_only_fields = fields


class LiveStatsSerializer(serializers.Serializer):
    """Read-only stats serializer for the live-stats API."""
    today_total = serializers.IntegerField()
    today_in = serializers.IntegerField()
    today_out = serializers.IntegerField()
    unknown_faces = serializers.IntegerField()
    hourly_in = serializers.ListField(child=serializers.IntegerField())
    hourly_out = serializers.ListField(child=serializers.IntegerField())
