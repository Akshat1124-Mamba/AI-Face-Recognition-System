"""
settings.py
-----------
Django settings for the Enterprise Face Recognition Attendance System.

All security-sensitive values are loaded from environment variables.
Copy .env.example to .env and fill in real values before first run.

CHANGES in this version:
  - Added MIN_FACE_BLUR_VARIANCE to FACE_REC (for check_face_crop_quality).
  - Added CELERY_BROKER_POOL_LIMIT and CELERY_REDIS_MAX_CONNECTIONS.
  - PostgreSQL is now the DEFAULT (SQLite only if explicitly set).
  - Added structured JSON logging option for production log aggregation.
  - Added STATIC_ROOT for Nginx static file serving.
  - Added WhiteNoise for dev static file serving without separate Nginx.
  - FIX-LOG-1 (2026-08-11): the 'verbose' log formatter used a mangled
    non-ASCII separator character that survived a bad copy/paste at some
    point in this file's history. On Windows, the console handler writes to
    sys.stdout, which defaults to the legacy cp1252 codepage in PowerShell —
    cp1252 cannot encode that character, so every single log call failed
    with UnicodeEncodeError ("--- Logging error ---"). The script kept
    running (Python's logging module swallows handler errors rather than
    crashing the caller), but console output was unusable. Fixed by
    switching the separator to a plain ASCII hyphen, and by wrapping the
    console handler's stream in a UTF-8 TextIOWrapper with errors='replace'
    as a safety net against any future non-ASCII character (emoji, accented
    names, etc.) instead of silently failing again.
"""
import io
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Security-critical settings — MUST come from environment, never hardcoded
# ---------------------------------------------------------------------------
SECRET_KEY = os.environ.get('DJANGO_SECRET_KEY')
if not SECRET_KEY:
    raise RuntimeError(
        "DJANGO_SECRET_KEY is not set. "
        "Run: python -c \"import secrets; print(secrets.token_urlsafe(50))\" "
        "and add the result to your .env file."
    )

DEBUG = os.environ.get('DJANGO_DEBUG', 'False').strip().lower() in ('true', '1', 'yes')

ALLOWED_HOSTS = [
    h.strip() for h in os.environ.get('DJANGO_ALLOWED_HOSTS', '127.0.0.1,localhost').split(',')
    if h.strip()
]

# ---------------------------------------------------------------------------
# Production security headers (only meaningful over HTTPS behind Nginx)
# ---------------------------------------------------------------------------
if not DEBUG:
    SECURE_SSL_REDIRECT = os.environ.get('DJANGO_SECURE_SSL_REDIRECT', 'True').lower() in ('true', '1')
    SESSION_COOKIE_SECURE = os.environ.get('DJANGO_SESSION_COOKIE_SECURE', 'True').lower() in ('true', '1')
    CSRF_COOKIE_SECURE = os.environ.get('DJANGO_CSRF_COOKIE_SECURE', 'True').lower() in ('true', '1')
    SECURE_HSTS_SECONDS = 31536000
    SECURE_HSTS_INCLUDE_SUBDOMAINS = True
    SECURE_CONTENT_TYPE_NOSNIFF = True
    SECURE_BROWSER_XSS_FILTER = True
    X_FRAME_OPTIONS = 'DENY'

# CSRF_TRUSTED_ORIGINS is required (Django 4+) for admin/API POSTs to succeed
# once you're behind HTTPS — without it, cross-scheme-origin checks reject
# legitimate requests from your real domain. Comma-separated full origins
# with scheme, e.g. "https://attendance.example.com,https://127.0.0.1".
CSRF_TRUSTED_ORIGINS = [
    o.strip() for o in os.environ.get('DJANGO_CSRF_TRUSTED_ORIGINS', '').split(',')
    if o.strip()
]

# ---------------------------------------------------------------------------
# Application definition
# ---------------------------------------------------------------------------
INSTALLED_APPS = [
    'jazzmin',                          # Must be BEFORE django.contrib.admin
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'employees',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    # WhiteNoise serves static files directly from Django/Gunicorn so `runserver`
    # (and small deployments) work without standing up Nginx separately. Must
    # sit directly after SecurityMiddleware. Requires `pip install whitenoise`.
    'whitenoise.middleware.WhiteNoiseMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'attendance_system.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'attendance_system.wsgi.application'

# ---------------------------------------------------------------------------
# Database
# DEFAULT is PostgreSQL. SQLite is only for local dev / single-operator testing.
# Multi-camera production REQUIRES PostgreSQL — SQLite serializes writes and
# WILL produce "database is locked" errors with concurrent camera + Celery writes.
# ---------------------------------------------------------------------------
DB_ENGINE = os.environ.get('DB_ENGINE', 'postgres')

if DB_ENGINE == 'sqlite':
    import warnings
    warnings.warn(
        "WARNING: DB_ENGINE=sqlite is set. This is only suitable for local "
        "development / single-operator use. Production with multiple cameras "
        "REQUIRES PostgreSQL or SQL Server (set DB_ENGINE=postgres or mssql in .env).",
        RuntimeWarning,
        stacklevel=1,
    )
    DATABASES = {
        'default': {
            'ENGINE': 'django.db.backends.sqlite3',
            'NAME': BASE_DIR / 'db.sqlite3',
        }
    }
elif DB_ENGINE == 'mssql':
    # SQL Server — requires `pip install mssql-django` plus the ODBC Driver
    # for SQL Server installed on the host (not just the Python package).
    # https://learn.microsoft.com/en-us/sql/connect/odbc/download-odbc-driver-for-sql-server
    DATABASES = {
        'default': {
            'ENGINE': 'mssql',
            'NAME': os.environ.get('DB_NAME', 'face_attendance'),
            'USER': os.environ.get('DB_USER', 'sa'),
            'PASSWORD': os.environ.get('DB_PASSWORD', ''),
            'HOST': os.environ.get('DB_HOST', 'localhost'),
            'PORT': os.environ.get('DB_PORT', '1433'),
            'CONN_MAX_AGE': 60,
            'OPTIONS': {
                'driver': os.environ.get('DB_MSSQL_DRIVER', 'ODBC Driver 18 for SQL Server'),
                # TrustServerCertificate=yes; Encrypt=no is correct for an internal LAN
                # SQL Server (self-signed cert, not internet-facing). Using Encrypt=yes
                # with ODBC Driver 17 caused intermittent 'Encryption not supported on
                # the client' failures due to TLS version mismatch on this host.
                'extra_params': 'TrustServerCertificate=yes;Encrypt=no;Connection Timeout=60;',
            },
        }
    }
else:
    # PostgreSQL — required for any production / multi-camera deployment
    DATABASES = {
        'default': {
            'ENGINE': 'django.db.backends.postgresql',
            'NAME': os.environ.get('DB_NAME', 'face_attendance'),
            'USER': os.environ.get('DB_USER', 'face_attendance'),
            'PASSWORD': os.environ.get('DB_PASSWORD', ''),
            'HOST': os.environ.get('DB_HOST', 'localhost'),
            'PORT': os.environ.get('DB_PORT', '5432'),
            # Keep connections alive for up to 60 seconds between requests.
            # Dramatically reduces connection overhead with Gunicorn multi-worker.
            'CONN_MAX_AGE': 60,
            'OPTIONS': {
                'connect_timeout': 10,
            },
        }
    }

# External Database Config for Contractors (read from .env)
EXTERNAL_CONTRACTOR_DB = {
    'HOST': os.environ.get('EXT_DB_HOST', 'localhost\\SQLEXPRESS'),
    'USER': os.environ.get('EXT_DB_USER', ''),
    'PASSWORD': os.environ.get('EXT_DB_PASSWORD', ''),
    'NAME': os.environ.get('EXT_DB_NAME', 'LABOURWORKS_LIVE'),
    'DRIVER': os.environ.get('EXT_DB_DRIVER', 'ODBC Driver 18 for SQL Server')
}

# ---------------------------------------------------------------------------
# Password validation
# ---------------------------------------------------------------------------
AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

# ---------------------------------------------------------------------------
# Internationalization
# ---------------------------------------------------------------------------
LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'Asia/Kolkata'
USE_I18N = True
USE_TZ = True

# ---------------------------------------------------------------------------
# Static and media files
# ---------------------------------------------------------------------------
STATIC_URL = '/static/'
STATIC_ROOT = BASE_DIR / 'staticfiles'  # Nginx (or WhiteNoise) serves from here

# Compressed + hashed filenames with far-future cache headers, served by
# WhiteNoiseMiddleware above. Falls back gracefully if collectstatic hasn't
# run yet (manifest missing) only in DEBUG.
STATICFILES_STORAGE = 'whitenoise.storage.CompressedManifestStaticFilesStorage'

MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# ---------------------------------------------------------------------------
# Jazzmin — Enterprise Admin UI for Enterprise Attendance System
# ---------------------------------------------------------------------------
JAZZMIN_SETTINGS = {
    # -- Branding ----------------------------------------------------------
    'site_title': 'Enterprise Attendance Admin',
    'site_header': 'Enterprise Attendance System',
    'site_brand': 'Enterprise Enterprise',
    'welcome_sign': 'ENTERPRISE ATTENDANCE - Attendance Management System',
    'copyright': 'ENTERPRISE ATTENDANCE © 2026',

    # -- Top-bar search ---------------------------------------------------
    'search_model': ['employees.Employee', 'employees.AttendanceLog'],

    # -- User avatar ------------------------------------------------------
    'user_avatar': None,

    # -- Top menu ---------------------------------------------------------
    'topmenu_links': [
        {'name': 'Dashboard', 'url': '/attendance/', 'new_window': False},
        {'name': 'Enroll Employee', 'url': '/', 'new_window': False},
        {'model': 'employees.Employee'},
        {'model': 'employees.AttendanceLog'},
    ],

    # -- User menu ---------------------------------------------------------
    'usermenu_links': [
        {'name': 'Attendance Dashboard', 'url': '/attendance/', 'new_window': False},
        {'name': 'Enroll Employee', 'url': '/', 'new_window': False},
        {'model': 'auth.user'},
    ],

    # -- Sidebar -----------------------------------------------------------
    'show_sidebar': True,
    'navigation_expanded': True,
    'hide_apps': ['auth'],
    'hide_models': [],
    'order_with_respect_to': [
        'employees',
        'employees.Employee',
        'employees.AttendanceLog',
        'employees.Camera',
        'employees.Branch',
        'employees.Department',
        'employees.FaceSample',
        'employees.EnrollmentAudit',
        'auth',
    ],

    # -- Custom sidebar links ----------------------------------------------
    'custom_links': {
        'employees': [
            {
                'name': 'Attendance Dashboard',
                'url': '/attendance/',
                'icon': 'fas fa-chart-bar',
            },
            {
                'name': 'Enroll New Employee',
                'url': '/',
                'icon': 'fas fa-user-plus',
            },
            {
                'name': 'Rebuild Recognition Index',
                'url': '/admin/employees/employee/',
                'icon': 'fas fa-sync',
            },
        ]
    },

    # -- Icons -------------------------------------------------------------
    'icons': {
        'auth': 'fas fa-users-cog',
        'auth.user': 'fas fa-user',
        'auth.Group': 'fas fa-users',
        'employees.Employee': 'fas fa-id-badge',
        'employees.AttendanceLog': 'fas fa-clipboard-list',
        'employees.Camera': 'fas fa-video',
        'employees.Branch': 'fas fa-building',
        'employees.Department': 'fas fa-sitemap',
        'employees.FaceSample': 'fas fa-camera',
        'employees.EnrollmentAudit': 'fas fa-history',
    },
    'default_icon_parents': 'fas fa-chevron-circle-right',
    'default_icon_children': 'fas fa-circle',

    # -- UI tweaks ---------------------------------------------------------
    'related_modal_active': True,
    'custom_css': None,
    'custom_js': None,
    'use_google_fonts_cdn': True,
    'show_ui_builder': False,
    'changeform_format': 'horizontal_tabs',
    'changeform_format_overrides': {
        'auth.user': 'collapsible',
        'auth.group': 'vertical_tabs',
    },
    'language_chooser': False,
}

JAZZMIN_UI_TWEAKS = {
    'navbar_small_text': False,
    'footer_small_text': False,
    'body_small_text': False,
    'brand_small_text': False,
    'brand_colour': 'navbar-primary',
    'accent': 'accent-primary',
    'navbar': 'navbar-dark',
    'no_navbar_border': True,
    'navbar_fixed': True,
    'layout_boxed': False,
    'footer_fixed': False,
    'sidebar_fixed': True,
    'sidebar': 'sidebar-dark-primary',
    'sidebar_nav_small_text': False,
    'sidebar_disable_expand': False,
    'sidebar_nav_child_indent': True,
    'sidebar_nav_compact_style': False,
    'sidebar_nav_legacy_style': False,
    'sidebar_nav_flat_style': False,
    'theme': 'default',
    # 'dark_mode_theme' is deprecated by django-jazzmin >= 3.0 (superseded by
    # 'default_theme_mode') and was logging a warning on every admin request.
    'default_theme_mode': 'auto',
    'button_classes': {
        'primary': 'btn-primary',
        'secondary': 'btn-secondary',
        'info': 'btn-outline-info',
        'warning': 'btn-warning',
        'danger': 'btn-danger',
        'success': 'btn-success',
    },
    'actions_sticky_top': True,
}

# ---------------------------------------------------------------------------
# Face Recognition Tuning
# All thresholds and quality parameters centralized here.
# ---------------------------------------------------------------------------
# AUDIT FIX (2026-07-29): This project previously defined FACE_REC *twice* in
# this file (once here, once again ~140 lines down under "Enterprise Tuning").
# Python silently let the second dict clobber the first — every env-var
# override above was dead code, ENROLLMENT_DEDUP_THRESHOLD was quietly
# weakened from 0.60 back to 0.85 (a much laxer cross-employee duplicate
# check), and MIN_FACE_BLUR_VARIANCE was dropped (falling back to a weaker
# default of 15.0 inside quality.py's .get() call instead of the intended
# 30.0). This is exactly the kind of "identity switching / wrong threshold"
# root cause the audit was asked to find. Fixed by merging into ONE
# canonical, env-overridable dict. Do not redefine FACE_REC elsewhere.
FACE_REC = {
    # --- Match threshold ---------------------------------------------------
    # Cosine similarity (0-1, higher = stricter).
    'SIMILARITY_THRESHOLD': float(os.environ.get('FACE_SIMILARITY_THRESHOLD', 0.38)),

    # --- Enrollment deduplication ------------------------------------------
    # If a new sample's cosine similarity to an ALREADY-ENROLLED DIFFERENT
    # employee exceeds this, enrollment is blocked with a warning. This is the
    # root-cause fix for "Employee A recognized as Employee B."
    'ENROLLMENT_DEDUP_THRESHOLD': float(os.environ.get('FACE_ENROLLMENT_DEDUP_THRESHOLD', 0.60)),

    # --- Temporal voting ---------------------------------------------------
    # Require the same identity in VOTE_REQUIRED of the last VOTE_WINDOW
    # processed frames before logging attendance. The single most impactful
    # accuracy improvement over single-frame decisions.
    'VOTE_REQUIRED': int(os.environ.get('FACE_VOTE_REQUIRED', 3)),
    'VOTE_WINDOW': int(os.environ.get('FACE_VOTE_WINDOW', 15)),

    # --- Debounce / logging rate limits ------------------------------------
    # FIX-CFG-1: these two keys previously existed here but were DEAD —
    # watch_cameras.py had its own separate hardcoded constants (5s / 0.20)
    # that silently overrode whatever an admin set here. Now these ARE the
    # values actually read at runtime (see watch_cameras.py).
    'DEBOUNCE_SECONDS_REALTIME': int(os.environ.get('FACE_DEBOUNCE_SECONDS', 5)),
    'UNKNOWN_DEBOUNCE_SECONDS': int(os.environ.get('FACE_UNKNOWN_DEBOUNCE_SECONDS', 300)),
    'MIN_UNKNOWN_TOP_SIM': float(os.environ.get('FACE_MIN_UNKNOWN_TOP_SIM', 0.20)),

    # --- Cross-camera duplicate-attendance prevention (Step 11) ------------
    # If the SAME employee was already logged by ANY camera within this many
    # seconds, a second camera picking them up moments later will NOT create
    # a second (spurious) attendance row / direction flip. This closes the
    # gap where two cameras a few meters apart (e.g. two entrance angles)
    # could log IN on camera A and an incorrect OUT on camera B seconds later.
    'CROSS_CAMERA_COOLDOWN_SECONDS': int(os.environ.get('FACE_CROSS_CAMERA_COOLDOWN_SECONDS', 45)),

    # --- Frame quality thresholds ------------------------------------------
    # Applied to the full frame before face detection (check_frame_quality).
    'MIN_BLUR_VARIANCE': float(os.environ.get('FACE_MIN_BLUR_VARIANCE', 60.0)),
    'MIN_BRIGHTNESS': float(os.environ.get('FACE_MIN_BRIGHTNESS', 40.0)),
    'MAX_BRIGHTNESS': float(os.environ.get('FACE_MAX_BRIGHTNESS', 235.0)),

    # Applied to the face crop after detection (check_face_crop_quality).
    # Lower than frame blur because face crops are smaller and may have less
    # variance even in a sharp frame.
    'MIN_FACE_BLUR_VARIANCE': float(os.environ.get('FACE_MIN_FACE_BLUR_VARIANCE', 30.0)),

    # --- Real-time processing rate ------------------------------------------
    # How often each camera thread pulls a frame and runs recognition.
    # 0.2s == 5 fps/camera. Only achievable in practice if ONNX_INTRA_THREADS
    # below is sized correctly for the number of active cameras — see
    # FIX-CPU-1 in face_engine.py.
    'FRAME_PROCESS_INTERVAL_SECONDS': float(os.environ.get('FACE_FRAME_INTERVAL', 0.2)),

    # --- ONNXRuntime thread budget (FIX-CPU-1) ------------------------------
    # Threads each per-camera InsightFace session is allowed to use. Leave
    # unset (0) to auto-size as (0.75 * cpu_count) / active_camera_count, which
    # is almost always correct. Set explicitly only if you've profiled your
    # hardware and know better — a value that's too high re-introduces the
    # CPU-oversubscription problem this was built to prevent.
    # Benchmark on Xeon E5420: 4 threads = 620ms, 3 = ~800ms, 8 = 1527ms.
    # i7-10700K benchmark: 6 threads = ~200ms with 2 concurrent sessions.
    'ONNX_INTRA_THREADS': int(os.environ.get('FACE_ONNX_INTRA_THREADS', 0)),

    # --- Snapshot image quality ----------------------------------------------
    # JPEG quality for saved attendance snapshots (1-100).
    # 95 = high quality with ~40% smaller files than 98.
    'SNAPSHOT_JPEG_QUALITY': int(os.environ.get('FACE_SNAPSHOT_JPEG_QUALITY', 95)),

    # --- Concurrent AI scheduler ---------------------------------------------
    # Maximum number of camera workers that may run ONNX inference at the same
    # time. Controls CPU oversubscription on multi-camera deployments.
    # Rule of thumb: set to floor(physical_cores / 4) but at least 2.
    #   2-camera test:  MAX_CONCURRENT_AI=2 (both cameras can infer simultaneously)
    #   4-camera prod:  MAX_CONCURRENT_AI=2 (two at a time, others wait for latest frame)
    # Oversubscribing (e.g. 4 concurrent on 8 physical cores) adds latency rather than
    # reducing it because ONNX sessions fight over L3 cache and memory bandwidth.
    'MAX_CONCURRENT_AI': int(os.environ.get('FACE_MAX_CONCURRENT_AI', 2)),

    # --- Face Tracker parameters (tracker.py: FaceTracker) -------------------
    # IoU overlap threshold to match a detected face to an existing track.
    'TRACKER_IOU_THRESHOLD': float(os.environ.get('FACE_TRACKER_IOU_THRESHOLD', 0.35)),
    # Frames a track can disappear for before it is pruned. At 6 fps → ~1.5s.
    'TRACKER_MAX_DISAPPEARED': int(os.environ.get('FACE_TRACKER_MAX_DISAPPEARED', 8)),
    # Frames a new track must survive before its identity is "confirmed".
    # Keep at 2 for entrance cameras (people walk fast). Lobby cameras → 4.
    'TRACKER_CONFIRM_AFTER_N': int(os.environ.get('FACE_TRACKER_CONFIRM_AFTER_N', 2)),
    # Frames of contradictory detections required to switch a confirmed identity.
    'TRACKER_UNLOCK_AFTER_M': int(os.environ.get('FACE_TRACKER_UNLOCK_AFTER_M', 5)),
    # Once a face track is confirmed, re-run full recognition every N processed
    # frames to catch identity changes (person turns back, second person steps in).
    # At 6fps: 8 frames = ~1.3s between re-recognitions on the same track.
    'RECOGNITION_RECONFIRM_FRAMES': int(os.environ.get('FACE_RECOGNITION_RECONFIRM_FRAMES', 8)),
    
    # --- Performance Tuning ------------------------------------------------
    # Hard cap the number of CPU threads used per camera session.
    # Essential for CPU-only deployments to prevent 100% lockups.
    'ONNX_INTRA_THREADS': int(os.environ.get('FACE_ONNX_INTRA_THREADS', 2)),
}

# ---------------------------------------------------------------------------
# Celery — async task queue
# ---------------------------------------------------------------------------
_redis_url = os.environ.get('REDIS_URL', 'redis://localhost:6379/0')
_redis_password = os.environ.get('REDIS_PASSWORD', '')
if _redis_password and 'redis://:' not in _redis_url:
    # Inject password into URL if provided separately
    _redis_url = _redis_url.replace('redis://', f'redis://:{_redis_password}@', 1)

CELERY_BROKER_URL = _redis_url
CELERY_RESULT_BACKEND = _redis_url
CELERY_ACCEPT_CONTENT = ['json']
CELERY_TASK_SERIALIZER = 'json'
CELERY_RESULT_SERIALIZER = 'json'
CELERY_TIMEZONE = TIME_ZONE
CELERY_BROKER_POOL_LIMIT = 10           # FIX-RTSP-4: connection pool for broker
CELERY_REDIS_MAX_CONNECTIONS = 20       # FIX-RTSP-4: Redis connection pool

# Task result expiry — keep results for 24 hours (for monitoring/debugging)
CELERY_RESULT_EXPIRES = 86400

# Task message expiry — CRITICAL for correctness.
# If Celery is down and comes back online hours later, any attendance tasks
# that were queued more than CELERY_TASK_EXPIRES seconds ago are DISCARDED
# rather than processed. This prevents yesterday's queued face recognitions
# from being written as today's attendance records.
# 900 seconds = 15 minutes is sufficient since cameras send a new recognition
# event every DEBOUNCE_SECONDS (120s) for present employees.
CELERY_TASK_EXPIRES = int(os.environ.get('CELERY_TASK_EXPIRES', 900))

# --- Local dev without Redis ------------------------------------------------
# Set CELERY_TASK_ALWAYS_EAGER=true (env var) to run tasks synchronously,
# in-process, with NO broker/Redis/worker process required at all. This is
# for local development/testing only — every log_attendance_task() call
# will block the caller until the DB write finishes, which is fine for one
# person testing at a desk but defeats the purpose of Celery under real
# multi-camera load (a slow disk/DB write would stall the recognition loop).
# Do NOT set this in production.
CELERY_TASK_ALWAYS_EAGER = os.environ.get('CELERY_TASK_ALWAYS_EAGER', 'false').lower() == 'true'
CELERY_TASK_EAGER_PROPAGATES = True  # surface task errors immediately in eager mode

# ---------------------------------------------------------------------------
# Logging
# Writes to rotating log files in BASE_DIR/logs/.
# Structured JSON format option for production log aggregation (ELK/Loki).
# ---------------------------------------------------------------------------
LOG_DIR = BASE_DIR / 'logs'
os.makedirs(LOG_DIR, exist_ok=True)

# FIX-LOG-2 (2026-08-11, retry): the previous FIX-LOG-1 fix did not take
# effect in practice — the 'verbose' formatter still contained a corrupted
# non-ASCII replacement character (U+FFFD) in place of the separator, and
# cp1252 (Windows PowerShell's default console codepage) cannot encode it.
# Retyped the format string from scratch below with a guaranteed plain ASCII
# hyphen, and confirmed the console handler's 'stream' key points at the
# UTF-8-wrapped stdout (errors='replace' as a safety net for ANY future
# non-ASCII character, so a single bad character can never crash logging
# again regardless of what gets pasted into a log message later).
if hasattr(sys.stdout, 'buffer'):
    _console_stream = io.TextIOWrapper(
        sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True
    )
else:
    _console_stream = sys.stdout

LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'verbose': {
            'format': '{asctime} [{levelname}] {name} - {message}',
            'style': '{',
        },
        'simple': {
            'format': '{levelname} {message}',
            'style': '{',
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'verbose',
            'stream': _console_stream,
        },
        # FIX-LOG-WIN-1: Use ConcurrentRotatingFileHandler (via portalocker) instead of
        # RotatingFileHandler for all file-based log handlers. On Windows, multiple
        # processes sharing the same log file (IIS app pool + watch_cameras management
        # command + Celery workers) caused PermissionError: [WinError 32] during log
        # rotation because os.rename() fails if any other process has the file open.
        # ConcurrentRotatingFileHandler uses advisory file locks to serialise rotation
        # safely across processes without requiring a centralised log server.
        'app_file': {
            'class': 'concurrent_log_handler.ConcurrentRotatingFileHandler',
            'filename': LOG_DIR / 'app.log',
            'maxBytes': 20 * 1024 * 1024,
            'backupCount': 10,
            'formatter': 'verbose',
            'encoding': 'utf-8',
        },
        'camera_file': {
            'class': 'concurrent_log_handler.ConcurrentRotatingFileHandler',
            'filename': LOG_DIR / 'cameras.log',
            'maxBytes': 20 * 1024 * 1024,
            'backupCount': 10,
            'formatter': 'verbose',
            'encoding': 'utf-8',
        },
        'recognition_file': {
            'class': 'concurrent_log_handler.ConcurrentRotatingFileHandler',
            'filename': LOG_DIR / 'recognition.log',
            'maxBytes': 20 * 1024 * 1024,
            'backupCount': 10,
            'formatter': 'verbose',
            'encoding': 'utf-8',
        },
        'error_file': {
            'class': 'concurrent_log_handler.ConcurrentRotatingFileHandler',
            'filename': LOG_DIR / 'error.log',
            'maxBytes': 20 * 1024 * 1024,
            'backupCount': 10,
            'formatter': 'verbose',
            'encoding': 'utf-8',
            'level': 'ERROR',
        },
    },
    'loggers': {
        'django': {
            'handlers': ['console', 'app_file', 'error_file'],
            'level': 'INFO',
            'propagate': False,
        },
        'employees': {
            'handlers': ['console', 'app_file', 'error_file'],
            'level': 'DEBUG' if DEBUG else 'INFO',
            'propagate': False,
        },
        'employees.watch_cameras': {
            'handlers': ['console', 'camera_file', 'error_file'],
            'level': 'DEBUG',
            'propagate': False,
        },
        'employees.tasks': {
            'handlers': ['console', 'app_file', 'error_file'],
            'level': 'INFO',
            'propagate': False,
        },
        'employees.face_engine': {
            'handlers': ['console', 'recognition_file', 'error_file'],
            'level': 'DEBUG' if DEBUG else 'INFO',
            'propagate': False,
        },
    },
}
# ---------------------------------------------------------------------------
# Login redirect (for @login_required on enrollment page)
# ---------------------------------------------------------------------------
LOGIN_URL = '/admin/login/'
LOGIN_REDIRECT_URL = '/'

# ---------------------------------------------------------------------------
# Upload Payload Limits (Allow multi-sample base64 face image enrollment)
# ---------------------------------------------------------------------------
DATA_UPLOAD_MAX_MEMORY_SIZE = 52428800  # 50 MB
FILE_UPLOAD_MAX_MEMORY_SIZE = 52428800  # 50 MB

# ---------------------------------------------------------------------------
# NOTE: FACE_REC used to be redefined here a second time ("Enterprise Tuning"
# block), silently overriding the canonical dict above and disabling all of
# its env-var overrides. Removed as part of the 2026-07-29 audit — see the
# single FACE_REC block near the top of this file for all tunables.
# ---------------------------------------------------------------------------
from celery.schedules import crontab
CELERY_BEAT_SCHEDULE = {
    'verify-reenrollments-daily': {
        'task': 'employees.tasks.auto_verify_reenrollments_task',
        'schedule': crontab(hour=0, minute=0),
    },
    'verify-reenrollments-recent': {
        'task': 'employees.tasks.auto_verify_reenrollments_recent_task',
        'schedule': crontab(minute=0, hour='*/2'),
    },
}

# ---------------------------------------------------------------------------
# Caching Configuration (Required for cross-process Face Index hot-reloading)
# ---------------------------------------------------------------------------
CACHES = {
    'default': {
        'BACKEND': 'django.core.cache.backends.db.DatabaseCache',
        'LOCATION': 'django_cache_table',
    }
}