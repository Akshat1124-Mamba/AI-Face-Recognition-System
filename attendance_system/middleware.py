"""
middleware.py
-------------
Development-mode middleware for the Enterprise Attendance System.

AutoLoginMiddleware: automatically logs in as the 'admin' superuser so
the system can be demoed without hitting the login page every time.

WARNING: NEVER deploy this to production. Remove or disable in production.
This class independently checks settings.DEBUG on every request (in
addition to only being added to MIDDLEWARE when DEBUG=True in settings.py)
so it cannot silently grant admin access if this list is ever misconfigured.
"""
from django.conf import settings
from django.contrib.auth import get_user_model, login
from django.contrib.auth.middleware import get_user


class AutoLoginMiddleware:
    """
    Automatically authenticates as the 'admin' user for every request
    so that @login_required views are accessible without a login form.

    Active ONLY when settings.DEBUG is True. In any other configuration
    this middleware is a complete no-op and simply passes the request
    through untouched — it never bypasses authentication in production.
    """

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        # Hard safety gate: never auto-login outside local DEBUG mode,
        # regardless of how/where this middleware is wired up.
        if not settings.DEBUG:
            return self.get_response(request)

        # Skip if already authenticated
        if not request.user.is_authenticated:
            User = get_user_model()
            try:
                admin_user = User.objects.filter(is_superuser=True).first()
                if admin_user:
                    # Attach backend so Django accepts the login
                    admin_user.backend = 'django.contrib.auth.backends.ModelBackend'
                    login(request, admin_user)
            except Exception:
                pass  # Fail silently — let views handle auth naturally

        response = self.get_response(request)
        return response
