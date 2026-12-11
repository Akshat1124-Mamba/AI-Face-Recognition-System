# Enterprise Enterprise Attendance System — Admin Guide

## Accessing the Admin Panel

URL: `https://yourdomain.com/admin/`  
Default user: the superuser created with `createsuperuser`.

---

## Employee Management

### Enrolling a New Employee

1. Navigate to the **enrollment page** at `https://yourdomain.com/`
2. Fill in: Employee Code, Name, Branch, Department
3. Use the **camera capture** or **upload photos** section to capture 5–15 face samples
4. Click **Enroll** — the system automatically:
   - Validates face quality (blur, brightness, pose)
   - Checks liveness (anti-spoof)
   - Stores embeddings and rebuilds the FAISS index in the background

### Re-Enrolling an Employee
Go to `https://yourdomain.com/enroll/re/<emp_code>/` — this replaces all existing face samples.

### Admin Bulk Actions (in `/admin/employees/employee/`)

| Action | Description |
|---|---|
| ✓ Mark selected employees as Active | Re-activates deactivated employees |
| ✗ Mark selected employees as Inactive | Soft-deactivate (excludes from recognition) |
| 🔒 Withdraw biometric consent | Archives all face samples (GDPR/DPDP) |
| 🔄 Force re-train recognition index | Rebuilds FAISS index immediately |
| [Camera] Re-enroll from IP camera | Triggers camera-based re-enrollment |

### Understanding the Employee List Columns

| Column | Green | Yellow/Orange | Red |
|---|---|---|---|
| Samples | ≥3 samples | 1–2 samples | 0 samples |
| Recognition | Trained & in index | — | Not yet trained |
| Status | Active | — | Inactive |
| Consent | Given | — | Not given |

---

## Camera Management

Navigate to `/admin/employees/camera/`

### Adding a Camera

Required fields:
- **Name** — human-readable label (e.g., "Gate 1 IN")
- **RTSP URL** — the camera's RTSP stream address
- **Direction** — `IN` or `OUT` (determines attendance direction logic)
- **Branch** — which branch this camera belongs to
- **FPS Target** — target frames/second for recognition processing (default: 5)

Optional:
- **Similarity Threshold Override** — override the global threshold for this camera. Useful for cameras with challenging lighting conditions.

### Camera Health Status Badges

| Badge | Meaning |
|---|---|
| 🟢 OK | Camera is online and streaming normally |
| 🔴 Offline | No heartbeat in the last 60 seconds |
| 🟡 UNKNOWN | Camera registered but has never connected |
| 🔴 ERROR | Camera connected but returned an error |
| 🔴 DISCONNECTED | RTSP stream dropped |

The camera worker sends a heartbeat every **15 seconds**. If a camera goes offline, the `check_camera_health_task` (every 5 min) will log a warning alert.

---

## Attendance Log Review

Navigate to `/admin/employees/attendancelog/`

### Filtering Tips

- Use the **Date** hierarchy at the top to navigate by day/month
- Filter by **Camera** to see activity from a specific gate
- Filter by **Is Recognized = No** to review unknown faces
- Filter by **Is Flagged Spoof = Yes** to investigate spoof attempts

### Understanding the Confidence Bar

| Color | Range | Meaning |
|---|---|---|
| 🟢 Green | ≥ 0.70 | High-confidence recognition |
| 🟡 Orange | 0.52–0.70 | Moderate confidence — review if critical |
| 🔴 Red | < 0.52 | Low confidence — may be false positive |

### Reviewing Unknown Faces

1. Filter `Is Recognized = No`
2. Click on a log entry to see the full snapshot image
3. If you can identify the person:
   - Note their Employee Code
   - The unknown face was not logged as attendance — you may need to add a manual record

---

## System Alerts

Navigate to `/admin/employees/systemalert/`

Alerts are created by:
- `check_camera_health_task` — camera offline alerts
- Camera workers — RTSP disconnect events
- Recognition engine — spoof attempt flags

### Severity Levels

| Severity | Action Required |
|---|---|
| INFO | Informational only — no action needed |
| WARNING | Review when convenient |
| CRITICAL | Requires immediate attention |

### Resolving Alerts

Via Admin: Open the alert → click **Save** with `is_resolved = True`.  
Via API: `POST /api/v1/alerts/{id}/resolve/`

---

## Recognition Index Management

### Manual Rebuild
```bash
# Via Celery (recommended — non-blocking)
python manage.py shell -c "from employees.tasks import retrain_recognizer_task; retrain_recognizer_task.delay()"

# Direct (blocks until complete — use only for debugging)
python manage.py shell -c "from employees.face_engine import train_recognizer; train_recognizer()"
```

Or use the **Force re-train** admin bulk action on any employee.

### Index Statistics
The nightly rebuild task at 02:00 ensures the index is always up to date. The `api_system_health` endpoint reports:
- Total embeddings in index
- Index version (increments each rebuild)
- Index type (FlatIP for <50k, IVFFlat for ≥50k)

---

## GDPR / DPDP Compliance

### Biometric Consent

Every employee must have `biometric_consent_given = True` before enrollment. This is tracked in the admin and logged in the `EnrollmentAudit` model.

### Withdrawing Consent

1. Select the employee in admin
2. Choose action: **🔒 Withdraw biometric consent**
3. This runs `employee.withdraw_biometric_consent()` which:
   - Sets `biometric_consent_withdrawn = True`
   - Archives all `FaceSample` records (sets `is_active = False`)
   - Triggers an async FAISS index rebuild to remove their embeddings

### Audit Trail

Navigate to `/admin/employees/enrollmentaudit/` to see all enrollment events with:
- Action (ENROLL, RE_ENROLL, WITHDRAW, DELETE)
- Performed by (username or 'system')
- IP address
- Timestamp

---

## Enrollment Audit CSV Export

From the EnrollmentAudit admin list, use Django's built-in CSV export (if configured) or run:
```bash
python manage.py shell -c "
from employees.models import EnrollmentAudit
import csv, sys
w = csv.writer(sys.stdout)
w.writerow(['Code', 'Action', 'By', 'At', 'IP', 'Notes'])
for a in EnrollmentAudit.objects.all().order_by('-performed_at')[:1000]:
    w.writerow([a.emp_code_snapshot, a.action, a.performed_by,
                a.performed_at, a.ip_address, a.notes])
" > audit_export.csv
```

---

## Monitoring Dashboard

Access the **live monitoring dashboard** at `https://yourdomain.com/monitor/`

Displays in real-time:
- System CPU / RAM / Disk usage
- GPU utilization (if available)
- Per-camera status, FPS, and event counters
- Live event feed (last 50 recognition events)
- FAISS index stats

The dashboard auto-refreshes every **3 seconds** (events) and **10 seconds** (KPIs).

---

## Daily Report Email Setup

Configure SMTP in `.env`:
```env
EMAIL_HOST=smtp.gmail.com
EMAIL_PORT=587
EMAIL_USE_TLS=True
EMAIL_HOST_USER=attendance@yourcompany.com
EMAIL_HOST_PASSWORD=your-app-password
DJANGO_ADMINS=IT Manager,it@yourcompany.com
```

The `generate_daily_report_task` runs at 23:59 daily and sends a summary email to all addresses in `DJANGO_ADMINS`.

---

## Flower (Celery Task Monitor)

Access at `https://yourdomain.com/flower/` (Docker) or `http://yourserver:5555/`

Login: set `FLOWER_USER` and `FLOWER_PASSWORD` in `.env`.

Use Flower to:
- Monitor task queues and worker status
- See failed tasks with tracebacks
- Manually retry failed tasks
- Monitor the Celery Beat schedule
