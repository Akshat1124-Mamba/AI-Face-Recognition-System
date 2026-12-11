from django.urls import path
from . import views

urlpatterns = [
    path('', views.enroll_employee, name='enroll_employee'),
    path('enroll/re/<str:emp_code>/', views.re_enroll_employee, name='re_enroll_employee'),
    path('attendance/', views.attendance_dashboard, name='attendance_dashboard'),
    path('attendance/daily/', views.daily_inout_view, name='daily_inout'),
    path('attendance/monitor/', views.live_monitor_view, name='live_monitor'),
    path('attendance/groups/', views.group_captures_view, name='group_captures'),
    path('attendance/api/system-health/', views.system_health_api, name='system_health_api'),
    path('attendance/api/live-events/', views.live_events_api, name='live_events_api'),
    path('api/dashboard-metrics/', views.dashboard_metrics_api, name='dashboard_metrics_api'),
    path('health/', views.health_check, name='health_check'),
    path('attendance/health/', views.health_check, name='health_check_page'),
    path('camera/<int:camera_id>/mjpeg/', views.camera_mjpeg, name='camera_mjpeg'),
    path('camera/<int:camera_id>/snapshot/', views.camera_snapshot, name='camera_snapshot'),
    path('api/enroll-from-camera/', views.api_enroll_from_camera, name='api_enroll_from_camera'),
    path('api/enroll-quality-check/', views.api_enroll_quality_check, name='api_enroll_quality_check'),
    path('attendance/daily/export-xlsx/', views.daily_inout_export_xlsx, name='daily_inout_export_xlsx'),
    path('attendance/groups/export-xlsx/', views.export_group_captures_xlsx, name='export_group_captures_xlsx'),

    path('api/mssql/contractors/', views.api_get_contractors, name='api_mssql_contractors'),
    path('api/mssql/employees/<str:contractor_code>/', views.api_get_employees, name='api_mssql_employees'),
    path('api/mssql/image/<str:emp_code>/', views.api_get_employee_image, name='api_mssql_employee_image'),
    path('attendance/management/', views.attendance_management_view, name='attendance_management'),
    path('attendance/ai-vs-legacy/', views.ai_vs_legacy_view, name='ai_vs_legacy'),
]
