"""
api_views.py
-----------
Django REST Framework ViewSets for the Enterprise Enterprise Attendance API v1.

Endpoints:
  GET/POST   /api/v1/employees/
  GET/PUT    /api/v1/employees/{emp_code}/
  GET        /api/v1/employees/{emp_code}/attendance/
  GET        /api/v1/employees/{emp_code}/audit/
  POST       /api/v1/employees/{emp_code}/retrain/
  GET        /api/v1/cameras/
  GET        /api/v1/cameras/{id}/health/
  GET        /api/v1/attendance/
  GET        /api/v1/attendance/summary/
  GET/PATCH  /api/v1/alerts/
  POST       /api/v1/alerts/{id}/resolve/
  GET        /api/v1/stats/live/
  GET        /api/v1/stats/system/
  GET        /api/v1/docs/         (OpenAPI schema via drf-spectacular)
  GET        /api/v1/docs/swagger/ (Swagger UI)
"""
import logging
from datetime import timedelta

from django.db.models import Q
from django.utils import timezone
from rest_framework import filters, mixins, permissions, status, viewsets
from rest_framework.decorators import action
from rest_framework.response import Response
from drf_spectacular.utils import extend_schema, OpenApiParameter

from .models import (
    Employee, Camera, AttendanceLog, SystemAlert, EnrollmentAudit
)
from .serializers import (
    EmployeeListSerializer, EmployeeDetailSerializer,
    CameraSerializer, AttendanceLogSerializer,
    SystemAlertSerializer, EnrollmentAuditSerializer,
)

logger = logging.getLogger(__name__)


class IsHROrReadOnly(permissions.BasePermission):
    """Custom permission: HR staff can write; authenticated users can read."""

    def has_permission(self, request, view):
        if not request.user or not request.user.is_authenticated:
            return False
        if request.method in permissions.SAFE_METHODS:
            return True
        return request.user.is_staff


class EmployeeViewSet(viewsets.ModelViewSet):
    """
    CRUD operations for employees.

    list:   GET  /api/v1/employees/                   — paginated employee list
    create: POST /api/v1/employees/                   — create employee record (NOT enrollment)
    retrieve: GET /api/v1/employees/{emp_code}/       — employee detail
    update: PUT  /api/v1/employees/{emp_code}/        — update employee details
    destroy: DELETE /api/v1/employees/{emp_code}/     — soft-delete (sets is_active=False)
    """
    queryset = Employee.objects.select_related('branch', 'department').prefetch_related('face_samples')
    permission_classes = [IsHROrReadOnly]
    filter_backends = [filters.SearchFilter, filters.OrderingFilter]
    search_fields = ['emp_code', 'name', 'email', 'designation']
    ordering_fields = ['emp_code', 'name', 'created_at']
    ordering = ['emp_code']
    lookup_field = 'emp_code'

    def get_serializer_class(self):
        if self.action in ('list',):
            return EmployeeListSerializer
        return EmployeeDetailSerializer

    def get_queryset(self):
        qs = super().get_queryset()
        # ?active=true|false
        active = self.request.query_params.get('active', 'true')
        if active.lower() in ('true', '1', 'yes'):
            qs = qs.filter(is_active=True)
        elif active.lower() in ('false', '0', 'no'):
            qs = qs.filter(is_active=False)
        # ?branch=<id>
        branch_id = self.request.query_params.get('branch')
        if branch_id:
            qs = qs.filter(branch_id=branch_id)
        # ?department=<id>
        dept_id = self.request.query_params.get('department')
        if dept_id:
            qs = qs.filter(department_id=dept_id)
        return qs

    def destroy(self, request, *args, **kwargs):
        """Soft-delete: mark inactive instead of hard deleting."""
        instance = self.get_object()
        instance.is_active = False
        instance.save(update_fields=['is_active'])
        return Response(
            {'detail': f'Employee {instance.emp_code} marked inactive.'},
            status=status.HTTP_200_OK,
        )

    @extend_schema(
        summary="Get employee's attendance history",
        parameters=[
            OpenApiParameter('date', str, description='YYYY-MM-DD, defaults to today'),
            OpenApiParameter('days', int, description='Number of past days to include (max 90)'),
        ]
    )
    @action(detail=True, methods=['get'], url_path='attendance')
    def attendance(self, request, emp_code=None):
        """Return attendance logs for this employee."""
        employee = self.get_object()

        date_str = request.query_params.get('date')
        days = min(int(request.query_params.get('days', 1)), 90)

        if date_str:
            import datetime
            try:
                target_date = datetime.date.fromisoformat(date_str)
            except ValueError:
                return Response({'error': 'Invalid date format. Use YYYY-MM-DD.'}, status=400)
            logs = AttendanceLog.objects.filter(
                employee=employee,
                recognized_at__date=target_date,
            ).order_by('-recognized_at')
        else:
            cutoff = timezone.now() - timedelta(days=days)
            logs = AttendanceLog.objects.filter(
                employee=employee,
                recognized_at__gte=cutoff,
            ).order_by('-recognized_at')

        serializer = AttendanceLogSerializer(logs, many=True, context={'request': request})
        return Response(serializer.data)

    @extend_schema(summary="Get employee's enrollment audit log")
    @action(detail=True, methods=['get'], url_path='audit')
    def audit(self, request, emp_code=None):
        """Return enrollment audit trail for GDPR compliance."""
        employee = self.get_object()
        audits = EnrollmentAudit.objects.filter(employee=employee).order_by('-performed_at')
        serializer = EnrollmentAuditSerializer(audits, many=True)
        return Response(serializer.data)

    @extend_schema(summary="Trigger recognition index rebuild for this employee")
    @action(detail=True, methods=['post'], url_path='retrain',
            permission_classes=[permissions.IsAdminUser])
    def retrain(self, request, emp_code=None):
        """Queue async recognition index rebuild."""
        try:
            from .tasks import retrain_recognizer_task
            retrain_recognizer_task.delay()
            return Response({'detail': 'Index rebuild queued.'})
        except Exception as e:
            return Response({'error': str(e)}, status=500)


class CameraViewSet(viewsets.ModelViewSet):
    """
    CRUD operations for cameras.
    RTSP URLs are write-only and never returned in responses.
    """
    queryset = Camera.objects.select_related('branch')
    serializer_class = CameraSerializer
    permission_classes = [IsHROrReadOnly]
    filter_backends = [filters.SearchFilter]
    search_fields = ['name', 'location']

    def get_queryset(self):
        qs = super().get_queryset()
        active = self.request.query_params.get('active', 'true')
        if active.lower() in ('true', '1'):
            qs = qs.filter(is_active=True)
        return qs

    @extend_schema(summary="Get real-time health status for this camera")
    @action(detail=True, methods=['get'], url_path='health')
    def health(self, request, pk=None):
        """Returns live health metrics for this camera."""
        camera = self.get_object()
        from .management.commands.watch_cameras import CAMERA_STATS
        in_mem = CAMERA_STATS.get(camera.id, {})
        stale = (
            camera.last_heartbeat is None or
            (timezone.now() - camera.last_heartbeat).total_seconds() > 120
        )
        return Response({
            'id': camera.id,
            'name': camera.name,
            'status': 'offline' if stale else (camera.last_status or 'unknown'),
            'last_heartbeat': camera.last_heartbeat,
            'fps': in_mem.get('fps'),
            'state': in_mem.get('state'),
            'last_status_detail': camera.last_status_detail,
        })


class AttendanceLogViewSet(mixins.ListModelMixin, mixins.RetrieveModelMixin, viewsets.GenericViewSet):
    """
    Read-only attendance log endpoint.
    Supports filtering by date, employee, camera, direction.
    """
    queryset = AttendanceLog.objects.select_related('employee', 'employee__branch', 'camera')
    serializer_class = AttendanceLogSerializer
    permission_classes = [permissions.IsAuthenticated]
    filter_backends = [filters.OrderingFilter]
    ordering = ['-recognized_at']
    ordering_fields = ['recognized_at', 'confidence_score']

    def get_queryset(self):
        qs = super().get_queryset()
        params = self.request.query_params

        # Date filter
        date_str = params.get('date')
        if date_str:
            import datetime
            try:
                d = datetime.date.fromisoformat(date_str)
                qs = qs.filter(
                    Q(recognized_at__date=d) | Q(recognized_at__isnull=True, timestamp__date=d)
                )
            except ValueError:
                pass
        else:
            # Default: today
            today = timezone.localdate()
            qs = qs.filter(
                Q(recognized_at__date=today) | Q(recognized_at__isnull=True, timestamp__date=today)
            )

        # Employee filter
        emp_code = params.get('emp_code')
        if emp_code:
            qs = qs.filter(
                Q(employee__emp_code__icontains=emp_code) | Q(employee__name__icontains=emp_code)
            )

        # Camera
        camera_id = params.get('camera')
        if camera_id:
            qs = qs.filter(camera_id=camera_id)

        # Direction
        direction = params.get('direction', '').upper()
        if direction in ('IN', 'OUT'):
            qs = qs.filter(direction=direction)

        # Recognized filter
        recognized = params.get('recognized')
        if recognized == 'yes':
            qs = qs.filter(is_recognized=True)
        elif recognized == 'no':
            qs = qs.filter(is_recognized=False)

        return qs

    @extend_schema(summary="Summary statistics for a given date")
    @action(detail=False, methods=['get'], url_path='summary')
    def summary(self, request):
        """Aggregate KPIs: total, in, out, unknown for a date."""
        import datetime
        date_str = request.query_params.get('date', '')
        try:
            target_date = datetime.date.fromisoformat(date_str)
        except ValueError:
            target_date = timezone.localdate()

        base_qs = AttendanceLog.objects.filter(
            Q(recognized_at__date=target_date) | Q(recognized_at__isnull=True, timestamp__date=target_date)
        )
        return Response({
            'date': target_date.isoformat(),
            'total': base_qs.count(),
            'confirmed_in': base_qs.filter(direction='IN', is_recognized=True).count(),
            'confirmed_out': base_qs.filter(direction='OUT', is_recognized=True).count(),
            'unknown': base_qs.filter(is_recognized=False).count(),
            'spoof_flagged': base_qs.filter(is_flagged_spoof=True).count(),
            'unique_employees': base_qs.filter(is_recognized=True).values('employee').distinct().count(),
        })


class SystemAlertViewSet(
    mixins.ListModelMixin,
    mixins.RetrieveModelMixin,
    mixins.UpdateModelMixin,
    viewsets.GenericViewSet
):
    """
    Read/update system alerts.
    POST /api/v1/alerts/{id}/resolve/ to mark an alert resolved.
    """
    queryset = SystemAlert.objects.select_related('camera')
    serializer_class = SystemAlertSerializer
    permission_classes = [permissions.IsAuthenticated]
    filter_backends = [filters.OrderingFilter]
    ordering = ['-created_at']

    def get_queryset(self):
        qs = super().get_queryset()
        params = self.request.query_params
        severity = params.get('severity')
        if severity:
            qs = qs.filter(severity=severity.upper())
        resolved = params.get('resolved')
        if resolved == 'no':
            qs = qs.filter(is_resolved=False)
        elif resolved == 'yes':
            qs = qs.filter(is_resolved=True)
        return qs

    @extend_schema(summary="Mark alert as resolved")
    @action(detail=True, methods=['post'], url_path='resolve')
    def resolve(self, request, pk=None):
        alert = self.get_object()
        alert.resolve(user=request.user.username)
        return Response({'detail': 'Alert resolved.', 'resolved_at': alert.resolved_at})
