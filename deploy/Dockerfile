# Production Dockerfile for Enterprise Face Recognition Attendance System
FROM python:3.11-slim-bookworm

# Prevent Python from writing .pyc files and buffer stdout
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies for OpenCV, InsightFace, and PostgreSQL
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# Download and cache InsightFace buffalo_l models into image layer
RUN python -c "from insightface.app import FaceAnalysis; app = FaceAnalysis(name='buffalo_l'); app.prepare(ctx_id=-1, det_size=(640,640))"

# Copy source code
COPY . /app/

# Collect static files
RUN python manage.py collectstatic --noinput || true

# Expose port
EXPOSE 8000

# Default command: Gunicorn WSGI server.
#
# FIX-STREAM-1: worker-class changed sync -> gevent, and --worker-connections
# added. The old sync config gave camera_mjpeg() (a long-lived streaming
# generator held open for as long as a browser tab is on the monitor/enroll
# page) a full OS worker process for its entire lifetime. With --workers 4,
# opening 2-3 camera previews from a couple of browser tabs consumed every
# worker, and the site (dashboard, login, attendance API, everything) would
# hang for all users — not just the ones watching previews — even though the
# actual recognition pipeline (separate camera_worker container) kept running
# fine underneath. gevent workers multiplex many blocking-I/O connections
# (time.sleep, socket reads) onto cheap greenlets within one process, so
# streaming connections no longer starve the rest of the app.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", \
     "--worker-class", "gevent", "--workers", "4", "--worker-connections", "250", \
     "--timeout", "120", "attendance_system.wsgi:application"]
