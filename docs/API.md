# Enterprise Enterprise Attendance System — REST API Reference

**Base URL:** `https://yourdomain.com/api/v1/`  
**Version:** 4.0.0  
**Authentication:** JWT Bearer token or Django Session (browser)

---

## Authentication

### Obtain Token
```http
POST /api/v1/auth/token/
Content-Type: application/json

{
  "username": "hruser",
  "password": "your-password"
}
```
**Response:**
```json
{
  "access": "eyJ0eXAiOiJKV1Qi...",
  "refresh": "eyJ0eXAiOiJKV1Qi..."
}
```

### Use Token
```http
GET /api/v1/employees/
Authorization: Bearer eyJ0eXAiOiJKV1Qi...
```

### Refresh Token
```http
POST /api/v1/auth/token/refresh/
Content-Type: application/json

{ "refresh": "eyJ0eXAiOiJKV1Qi..." }
```

Access tokens expire in **8 hours**. Refresh tokens expire in **7 days**.

---

## Rate Limits

| Endpoint Group | Limit |
|---|---|
| Anonymous | 20 requests / hour |
| Authenticated | 500 requests / hour |
| Admin login (Nginx) | 5 requests / minute |

HTTP `429 Too Many Requests` is returned when limits are exceeded.

---

## Employees

### List Employees
```http
GET /api/v1/employees/
```

**Query Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `active` | bool | `true` (default) / `false` |
| `branch` | int | Filter by branch ID |
| `department` | int | Filter by department ID |
| `search` | string | Search emp_code, name, email |
| `ordering` | string | `emp_code`, `name`, `-created_at` |
| `page` | int | Page number (50 per page) |

**Response:** `200 OK`
```json
{
  "count": 1250,
  "next": "https://yourdomain.com/api/v1/employees/?page=2",
  "previous": null,
  "results": [
    {
      "id": 1,
      "emp_code": "EMP001",
      "name": "Rajesh Kumar",
      "email": "employee@example.com",
      "designation": "Senior Engineer",
      "branch": 1,
      "branch_name": "Nagpur Plant",
      "department": 3,
      "department_name": "Production",
      "is_active": true,
      "is_trained": true,
      "sample_count": 10,
      "avatar_url": "https://yourdomain.com/media/face_samples/EMP001/sample1.jpg",
      "biometric_consent_given": true,
      "created_at": "2026-01-15T09:30:00Z"
    }
  ]
}
```

### Get Employee Detail
```http
GET /api/v1/employees/{emp_code}/
```

Returns full detail including `face_samples[]`, shift times, phone, notes.

### Update Employee
```http
PUT /api/v1/employees/{emp_code}/
PATCH /api/v1/employees/{emp_code}/
Content-Type: application/json

{
  "designation": "Principal Engineer",
  "shift_start": "09:00:00",
  "shift_end": "18:00:00"
}
```

### Soft-Delete Employee
```http
DELETE /api/v1/employees/{emp_code}/
```
Returns `200 OK` with `{"detail": "Employee EMP001 marked inactive."}` (does **not** hard-delete).

### Employee Attendance History
```http
GET /api/v1/employees/{emp_code}/attendance/?date=2026-07-30
GET /api/v1/employees/{emp_code}/attendance/?days=7
```

### Employee Enrollment Audit
```http
GET /api/v1/employees/{emp_code}/audit/
```

### Trigger Index Rebuild (Admin only)
```http
POST /api/v1/employees/{emp_code}/retrain/
```

---

## Attendance Logs

### List Logs
```http
GET /api/v1/attendance/
```

**Query Parameters:**

| Parameter | Values | Description |
|---|---|---|
| `date` | `YYYY-MM-DD` | Defaults to today |
| `emp_code` | string | Partial match on emp_code or name |
| `camera` | int | Camera ID |
| `direction` | `IN`, `OUT` | Filter by direction |
| `recognized` | `yes`, `no` | Filter by recognition status |
| `ordering` | `-recognized_at`, `confidence_score` | |

**Response item:**
```json
{
  "id": 45821,
  "emp_code": "EMP001",
  "emp_name": "Rajesh Kumar",
  "branch_name": "Nagpur Plant",
  "camera": 2,
  "camera_name": "Gate 1 IN",
  "direction": "IN",
  "is_recognized": true,
  "is_flagged_spoof": false,
  "confidence_score": 0.87,
  "quality_score": 0.91,
  "liveness_score": 0.78,
  "recognized_at": "2026-07-30T09:02:15Z",
  "timestamp": "2026-07-30T09:02:16Z",
  "time": "09:02:15",
  "snapshot_url": "https://yourdomain.com/media/attendance_snapshots/2026/07/30/snap_45821.jpg"
}
```

### Daily Summary
```http
GET /api/v1/attendance/summary/?date=2026-07-30
```
```json
{
  "date": "2026-07-30",
  "total": 2847,
  "confirmed_in": 1420,
  "confirmed_out": 1388,
  "unknown": 39,
  "spoof_flagged": 2,
  "unique_employees": 1108
}
```

---

## Cameras

### List Cameras
```http
GET /api/v1/cameras/?active=true
```

> **Security note:** `rtsp_url` is **write-only** — it is never returned in API responses.

### Camera Health
```http
GET /api/v1/cameras/{id}/health/
```
```json
{
  "id": 2,
  "name": "Gate 1 IN",
  "status": "OK",
  "last_heartbeat": "2026-07-30T09:45:00Z",
  "fps": 4.9,
  "state": "running"
}
```

---

## System Alerts

### List Alerts
```http
GET /api/v1/alerts/?resolved=no&severity=CRITICAL
```

**Query Parameters:** `severity` (INFO/WARNING/CRITICAL), `resolved` (yes/no)

### Resolve Alert
```http
POST /api/v1/alerts/{id}/resolve/
```
```json
{ "detail": "Alert resolved.", "resolved_at": "2026-07-30T09:50:00Z" }
```

---

## Live Stats (Dashboard AJAX)

These endpoints are used by the dashboard frontend. They require session auth (browser) or JWT.

### Live KPI Stats
```http
GET /attendance/api/live-stats/?date=2026-07-30
```
Returns hourly arrays (24 entries) for in/out counts, plus today's totals.

### System Health
```http
GET /attendance/api/system-health/
```
Returns CPU/RAM/disk metrics, FAISS index stats, camera statuses.

### Live Event Feed
```http
GET /attendance/api/live-events/?limit=25
```
Returns last N recognition events for the live dashboard feed.

---

## OpenAPI Documentation

When `drf-spectacular` is installed:

| URL | Description |
|---|---|
| `/api/v1/schema/` | Raw OpenAPI 3.0 JSON schema |
| `/api/v1/docs/swagger/` | Swagger UI (interactive) |
| `/api/v1/docs/redoc/` | ReDoc (clean reference) |

---

## Exports

These endpoints return files (not JSON):

| URL | Format | Auth |
|---|---|---|
| `GET /attendance/export/excel/?date=YYYY-MM-DD` | `.xlsx` | Session |
| `GET /attendance/export/pdf/?date=YYYY-MM-DD` | `.pdf` | Session |
| `GET /attendance/?export=csv&date=YYYY-MM-DD` | `.csv` | Session |

---

## Error Responses

| Code | Meaning |
|---|---|
| `400` | Bad request / validation error |
| `401` | Missing or invalid token |
| `403` | Permission denied (not staff) |
| `404` | Resource not found |
| `429` | Rate limit exceeded |
| `500` | Server error (check logs) |

```json
{
  "detail": "Authentication credentials were not provided."
}
```
