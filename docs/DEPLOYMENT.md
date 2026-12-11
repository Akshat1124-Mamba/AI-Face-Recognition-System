# Enterprise Enterprise Attendance System — Deployment Guide

## Quick-Start (Development)

```bash
# 1. Clone / enter project
cd face_attendance_system/attendance_system

# 2. Create .env from template
cp .env.example .env
# Edit .env — set DB_ENGINE=sqlite for local dev, add DJANGO_SECRET_KEY

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run migrations
python manage.py migrate

# 5. Create admin user
python manage.py createsuperuser

# 6. Run server
python manage.py runserver

# 7. (Optional) Start Celery worker in a second terminal
celery -A attendance_system worker --loglevel=info

# 8. (Optional) Start Celery Beat in a third terminal
celery -A attendance_system beat --loglevel=info

# 9. (Optional) Start camera worker in a fourth terminal
python manage.py watch_cameras
```

---

## Production — Docker Compose

### Prerequisites
- Docker ≥ 24.x
- Docker Compose V2
- A `.env` file at `face_attendance_system/.env`

### Start
```bash
cd face_attendance_system/attendance_system
docker compose -f deploy/docker-compose.yml up -d

# Run migrations inside the web container
docker compose -f deploy/docker-compose.yml exec web python manage.py migrate
docker compose -f deploy/docker-compose.yml exec web python manage.py createsuperuser
docker compose -f deploy/docker-compose.yml exec web python manage.py collectstatic --noinput
```

### Services
| Container | Port | Purpose |
|---|---|---|
| `app_web` | 8000 | Django/Gunicorn WSGI app |
| `app_celery` | — | Celery background worker |
| `app_celery_beat` | — | Celery Beat task scheduler |
| `app_flower` | 5555 | Celery monitoring UI |
| `app_camera_worker` | — | RTSP camera feed processor |
| `app_nginx` | 80/443 | Reverse proxy / TLS |
| `app_db` | 5432 | PostgreSQL database |
| `app_redis` | 6379 | Redis broker + result backend |

### Scale workers
```bash
docker compose -f deploy/docker-compose.yml scale celery_worker=4
```

---

## Production — Kubernetes

### Prerequisites
- kubectl configured for your cluster
- `cert-manager` deployed (for TLS)
- A StorageClass that supports `ReadWriteMany` (e.g., AWS EFS, NFS)
- Container registry accessible to your cluster

### Build & push image
```bash
docker build -f deploy/Dockerfile -t your-registry/app-attendance:latest .
docker push your-registry/app-attendance:latest
```

### Deploy
```bash
# Edit all <REPLACE_ME> placeholders in the manifest first
kubectl apply -f deploy/kubernetes/app-full-stack.yaml

# Run database migration job (first deploy only)
kubectl exec -n app-attendance deployment/Attendance-Web -- python manage.py migrate
kubectl exec -n app-attendance deployment/Attendance-Web -- python manage.py createsuperuser

# Label nodes that have cameras for DaemonSet scheduling
kubectl label node <camera-node-name> app-camera-node=true
```

### Scaling
```bash
# Scale web tier (HPA handles this automatically based on CPU/memory)
kubectl scale deployment Attendance-Web -n app-attendance --replicas=5

# Scale Celery workers
kubectl scale deployment app-celery-worker -n app-attendance --replicas=4

# NEVER scale Celery Beat above 1
```

---

## Celery Beat Scheduled Tasks

| Task | Schedule | Description |
|---|---|---|
| `check_camera_health_task` | Every 5 min | Alerts on cameras offline >10 min |
| `generate_daily_report_task` | Daily 23:59 | Day-end attendance summary (email if configured) |
| `nightly_index_rebuild_task` | Daily 02:00 | Safety-net FAISS index rebuild |
| `cleanup_old_snapshots_task` | Sunday 03:00 | Deletes snapshots older than 90 days |

Override schedules via the Django admin at `/admin/django_celery_beat/` (requires `django-celery-beat` package).

---

## Nginx Setup

```bash
# Copy config
sudo cp deploy/nginx.conf /etc/nginx/conf.d/Enterprise.conf

# Replace yourdomain.com with your actual domain
sudo sed -i 's/yourdomain.com/your.actual.domain/g' /etc/nginx/conf.d/Enterprise.conf

# Generate DH params (one-time, ~2-5 min)
sudo openssl dhparam -out /etc/nginx/ssl/dhparam.pem 2048

# Let's Encrypt TLS cert (Certbot)
sudo certbot --nginx -d your.actual.domain

# Test and reload
sudo nginx -t && sudo systemctl reload nginx
```

---

## Environment Variables Reference

See `.env.example` for the full list. Critical variables:

| Variable | Required | Description |
|---|---|---|
| `DJANGO_SECRET_KEY` | ✅ | 50+ char random string |
| `DB_PASSWORD` | ✅ | PostgreSQL password |
| `DJANGO_ALLOWED_HOSTS` | ✅ | Comma-separated hostnames |
| `REDIS_URL` | ✅ | Redis connection URL |
| `FACE_SIMILARITY_THRESHOLD` | — | Default 0.65 |
| `ONNX_LIVENESS_MODEL_PATH` | — | Path to custom liveness ONNX model |
| `EMAIL_HOST` | — | SMTP host for daily reports |

---

## Backup & Recovery

### PostgreSQL backup
```bash
# Daily backup (add to cron)
pg_dump -U face_attendance face_attendance | gzip > backup_$(date +%Y%m%d).sql.gz

# Restore
gunzip -c backup_20260730.sql.gz | psql -U face_attendance face_attendance
```

### FAISS index backup
The FAISS index is rebuilt from the database on startup — no separate backup needed. Backing up the PostgreSQL `employees_facesample` table is sufficient.

### Media files backup
```bash
# Sync to S3-compatible storage
aws s3 sync /app/media s3://your-bucket/app-media/
```
