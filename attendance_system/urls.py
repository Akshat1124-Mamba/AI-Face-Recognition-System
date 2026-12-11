"""
URL configuration for attendance_system project.
"""
from django.contrib import admin
from django.conf import settings
from django.urls import path, include, re_path
from django.views.static import serve

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', include('employees.urls')),
]

# Manually serve media files even with DEBUG=False, since we're not yet
# behind Nginx/IIS. Django's static() helper silently no-ops when DEBUG=False,
# so we call the underlying serve view directly instead.
from django.contrib.auth.decorators import login_required
urlpatterns += [
    re_path(r'^media/(?P<path>.*)$', login_required(serve), {'document_root': settings.MEDIA_ROOT}),
]