# AI Face Recognition Attendance System

A Django-based facial recognition attendance and biometric reconciliation system using **InsightFace (ArcFace)**, **ONNX Runtime**, **OpenCV**, **Celery/Redis**, and **Microsoft SQL Server**.

## Problem Solved

Manual attendance tracking and missed/proxy punches in multi-gate facilities create payroll discrepancies. This system ingests RTSP CCTV streams, detects and recognizes enrolled faces in real time, and cross-audits detections against legacy turnstile/biometric logs.

## Key Features

- **Multi-Camera RTSP Ingestion (`watch_cameras.py`):** Per-camera worker threads with automatic stream reconnection, frame quality checks, and temporal frame-voting.
- **Neural Face Recognition (`face_engine.py`, `tracker.py`):** InsightFace detection + 512-D ArcFace embeddings via ONNX Runtime, vectorized cosine similarity matching, safety-margin checks, and IOU/Kalman face tracking.
- **Enrollment Quality Gate (`quality.py`):** Rejects blurry, poorly lit, or off-angle face samples during enrollment.
- **Entry/Exit First-IN / Last-OUT Logic:** Per-employee similarity thresholds, debounce windows, and concurrency controls.
- **Async Processing:** Celery + Redis workers for recognition-index rebuilds and non-blocking attendance logging.
- **SQL Server Core & Reporting:** Django ORM + `mssql-django`/`pyodbc` backend with daily In/Out views, Excel export, and AI-vs-legacy reconciliation reports.
- **Deployment Ready:** Docker / Docker Compose, Nginx, systemd unit files, and Windows deployment docs (Waitress + NSSM).

## Tech Stack

- **Backend:** Python 3.12, Django 5, Django REST Framework
- **AI / CV:** InsightFace, ONNX Runtime, OpenCV, NumPy, SciPy, scikit-image
- **Async & Cache:** Celery, Redis
- **Database:** Microsoft SQL Server (`mssql-django`, `pyodbc`), SQLite (local dev)
- **Deployment:** Docker, Waitress, Gunicorn, Nginx

## Architecture

1. **Edge Capture:** `watch_cameras.py` reads RTSP streams via OpenCV and filters stale/corrupted frames.
2. **Inference:** `face_engine.py` extracts 512-D embeddings and matches against the normalized embedding matrix.
3. **Queueing:** High-confidence events are pushed to Redis/Celery (`tasks.py`) with debounce windows to avoid duplicate punches.
4. **Persistence & UI:** Django persists logs to SQL Server and serves live monitoring, enrollment, and reconciliation dashboards.

## Setup Steps

1. Clone the repository and create a Python 3.12 virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and configure `DJANGO_SECRET_KEY`, SQL Server (`MSSQL_*`) or SQLite (`DB_ENGINE=sqlite`), and `REDIS_URL`.
3. Run migrations and start the services:
   ```bash
   python manage.py migrate
   python manage.py createsuperuser
   python manage.py runserver
   ```
4. Start Redis, Celery worker, and camera worker:
   ```bash
   celery -A attendance_system worker --loglevel=info
   python manage.py watch_cameras
   ```
