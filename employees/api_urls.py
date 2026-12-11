"""
api_urls.py
-----------
REST API URL configuration for the Enterprise Enterprise Attendance System.

Base path: /api/v1/

Register this in the main urls.py:
    path('api/v1/', include('employees.api_urls')),
"""
from django.urls import path, include
from rest_framework.routers import DefaultRouter
from rest_framework_simplejwt.views import TokenObtainPairView, TokenRefreshView

try:
    from drf_spectacular.views import SpectacularAPIView, SpectacularSwaggerView, SpectacularRedocView
    HAS_SPECTACULAR = True
except ImportError:
    HAS_SPECTACULAR = False

from .api_views import (
    EmployeeViewSet,
    CameraViewSet,
    AttendanceLogViewSet,
    SystemAlertViewSet,
)

router = DefaultRouter()
router.register(r'employees',  EmployeeViewSet,       basename='api-employee')
router.register(r'cameras',    CameraViewSet,         basename='api-camera')
router.register(r'attendance', AttendanceLogViewSet,  basename='api-attendance')
router.register(r'alerts',     SystemAlertViewSet,    basename='api-alert')

urlpatterns = [
    # ── ViewSet routes ───────────────────────────────────────────────────
    path('', include(router.urls)),

    # ── JWT Auth ─────────────────────────────────────────────────────────
    path('auth/token/',         TokenObtainPairView.as_view(),  name='api-token-obtain'),
    path('auth/token/refresh/', TokenRefreshView.as_view(),     name='api-token-refresh'),
]

# ── OpenAPI / Swagger (optional, requires drf-spectacular) ─────────────────
if HAS_SPECTACULAR:
    urlpatterns += [
        path('schema/',          SpectacularAPIView.as_view(),           name='api-schema'),
        path('docs/swagger/',    SpectacularSwaggerView.as_view(url_name='api-schema'), name='api-swagger'),
        path('docs/redoc/',      SpectacularRedocView.as_view(url_name='api-schema'),   name='api-redoc'),
    ]
