# Enterprise Enterprise Attendance System — Security Hardening Guide

## Security Architecture Overview

```
Internet
   │
   ▼
Nginx (TLS 1.3, rate limiting, security headers)
   │
   ▼
Django (CSRF, session security, @login_required, axes brute-force protection)
   │           │
   ▼           ▼
Gunicorn    Celery Workers
   │
   ▼
PostgreSQL (encrypted at rest — enable pgcrypto for biometric fields)
   │
   ▼
FAISS Index (in-memory, rebuilt from DB — never persisted to disk in production)
```

---

## Layer 1: Network Security (Nginx)

### TLS Configuration
- **TLS 1.3 + 1.2** only (1.0 and 1.1 disabled)
- **Perfect Forward Secrecy** via ECDHE cipher suites
- **HSTS** with 2-year max-age + preload: `max-age=63072000; includeSubDomains; preload`
- **OCSP Stapling** enabled

### Rate Limiting (Nginx zones)
| Zone | Rate | Burst | Applied to |
|---|---|---|---|
| `login` | 5 req/min | 3 | `/admin/login/` |
| `api` | 100 req/min | 20 | `/api/v1/*` |
| `general` | 300 req/min | 50 | All other routes |

### Security Headers
```
Strict-Transport-Security: max-age=63072000; includeSubDomains; preload
X-Frame-Options: SAMEORIGIN
X-Content-Type-Options: nosniff
Referrer-Policy: strict-origin-when-cross-origin
X-XSS-Protection: 1; mode=block
Permissions-Policy: geolocation=(), microphone=(), camera=()
```

---

## Layer 2: Application Security (Django)

### Authentication
- All views protected with `@login_required` (redirects to `/admin/login/`)
- All API endpoints require JWT Bearer token or active session
- JWT tokens: 8-hour access / 7-day refresh with rotation

### Brute-Force Protection (django-axes)
```python
AXES_FAILURE_LIMIT = 5   # Lock after 5 failed logins
AXES_COOLOFF_TIME = 1    # Locked for 1 hour
AXES_RESET_ON_SUCCESS = True
```

Unlock a locked account (admin terminal):
```bash
python manage.py axes_reset --username <username>
# Or reset by IP:
python manage.py axes_reset_ip <ip-address>
```

### CSRF Protection
All state-changing requests require a valid Django CSRF token. AJAX endpoints use `X-CSRFToken` header.

### Session Security
```python
SESSION_COOKIE_AGE = 28800       # Sessions expire after 8 hours
SESSION_EXPIRE_AT_BROWSER_CLOSE = True
SESSION_COOKIE_SECURE = True     # HTTPS only (production)
CSRF_COOKIE_SECURE = True        # HTTPS only (production)
```

### Production Security Settings (auto-applied when `DEBUG=False`)
```python
SECURE_SSL_REDIRECT = True
SECURE_HSTS_SECONDS = 31536000
SECURE_HSTS_INCLUDE_SUBDOMAINS = True
SECURE_CONTENT_TYPE_NOSNIFF = True
X_FRAME_OPTIONS = 'DENY'
```

---

## Layer 3: API Security (DRF)

### Permission Classes
| Role | Permissions |
|---|---|
| Anonymous | No access (401) |
| Authenticated user | Read-only access to all endpoints |
| Staff (`is_staff=True`) | Full CRUD on employees, cameras, alerts |
| Admin (`is_superuser=True`) | + trigger index rebuild, resolve alerts |

### API Rate Limits (DRF throttling)
```python
'anon': '20/hour'
'user': '500/hour'
```

### JWT Best Practices
- Store tokens in `httpOnly` cookies or secure storage (never `localStorage`)
- Use short-lived access tokens (8h) + refresh rotation
- Revoke tokens by blacklisting (install `djangorestframework-simplejwt[crypto]` for token blacklist)

---

## Layer 4: Biometric Data Security (GDPR/DPDP)

### Data at Rest
- Face embeddings stored as **raw float32 bytes** in `BinaryField` — not reversible to face images
- Snapshot images stored in `media/attendance_snapshots/` with date-based paths
- **Encrypt the disk**: Use OS-level encryption (LUKS on Linux) or cloud-provider disk encryption

### Data Minimization
- Snapshots auto-deleted after 90 days (weekly cleanup task)
- Consent withdrawal immediately archives all embeddings (sets `is_active=False`)
- Run a nightly rebuild to remove withdrawn embeddings from the live FAISS index

### Access Control for Media Files
Only authenticated users can access snapshot images via Django views. Direct Nginx-served media files should be behind auth in production:
```nginx
location /media/attendance_snapshots/ {
    # Option 1: Restrict to authenticated users (via Django X-Accel-Redirect)
    internal;
    # Option 2: Restrict by IP range
    allow 10.0.0.0/8;
    deny all;
}
```

### Audit Logging
All enrollment actions are logged in `EnrollmentAudit` with:
- Action type, performer, IP address, timestamp
- Preserved even after employee deletion (`emp_code_snapshot` field)

---

## Layer 5: Infrastructure Security

### Database
```bash
# PostgreSQL: enable SSL connections
# In postgresql.conf:
ssl = on
ssl_cert_file = 'server.crt'
ssl_key_file  = 'server.key'

# In pg_hba.conf — only allow SSL connections:
hostssl  face_attendance  face_attendance  0.0.0.0/0  scram-sha-256
```

### Redis
```bash
# Always set a Redis password in production:
REDIS_PASSWORD=your-strong-redis-password

# In redis.conf:
requirepass your-strong-redis-password
maxmemory 512mb
maxmemory-policy allkeys-lru
```

### Secrets Management
**Never commit `.env` to version control.**

For production:
- **Kubernetes**: Use `sealed-secrets` or `external-secrets-operator`
- **Docker**: Use Docker Secrets or a vault (HashiCorp Vault)
- **Cloud**: AWS Secrets Manager, GCP Secret Manager, Azure Key Vault

```bash
# Rotate Django secret key:
python -c "import secrets; print(secrets.token_urlsafe(50))"
# Then update DJANGO_SECRET_KEY in .env and restart the app
# Note: This invalidates all existing sessions
```

---

## Security Checklist for Production

- [ ] `DJANGO_DEBUG=False` in `.env`
- [ ] `DJANGO_SECRET_KEY` is ≥50 random chars, not the default
- [ ] `DJANGO_ALLOWED_HOSTS` lists only your actual domain(s)
- [ ] PostgreSQL password is strong and changed from default
- [ ] Redis requires a password (`REDIS_PASSWORD` set)
- [ ] TLS certificate is valid (not self-signed) and auto-renewing (certbot)
- [ ] DH params generated (`openssl dhparam -out dhparam.pem 2048`)
- [ ] Nginx rate limiting is active (test with `ab` or `siege`)
- [ ] `SESSION_COOKIE_SECURE=True` (HTTPS only)
- [ ] `CSRF_COOKIE_SECURE=True`
- [ ] All admin passwords are ≥16 chars with mixed case, numbers, symbols
- [ ] Flower UI is password-protected (`FLOWER_USER` / `FLOWER_PASSWORD`)
- [ ] Media files are not directly accessible to anonymous users
- [ ] Disk encryption is enabled on the server
- [ ] Log rotation is configured (logs auto-rotate at 20MB)
- [ ] Snapshots older than 90 days are automatically deleted
- [ ] Biometric consent is recorded for every enrolled employee
- [ ] django-axes is active (test by attempting 6 failed logins)
- [ ] `.env` is in `.gitignore`

---

## Incident Response

### Suspected Spoof Attack
1. Check `/admin/employees/attendancelog/` filtered by `is_flagged_spoof=True`
2. Review the snapshot image — is it a photo/screen spoof?
3. If confirmed, note the camera and time
4. Check `SystemAlert` for related camera alerts
5. Increase liveness detection sensitivity: lower `LIVENESS_MIN_SCORE` in `watch_cameras.py`

### Unauthorized Access Attempt
1. Check `SystemAlert` for SECURITY category alerts
2. Check Nginx access logs: `tail -f /var/log/nginx/app_access.log`
3. Check django-axes lockout records in admin: `/admin/axes/accessattempt/`
4. Block persistent attackers at Nginx level:
   ```nginx
   deny 192.0.2.100;
   ```

### Compromised Admin Account
1. Immediately change the password via admin
2. Run `python manage.py axes_reset --username <compromised-user>`
3. Revoke all active JWT tokens (if using token blacklist)
4. Rotate `DJANGO_SECRET_KEY` to invalidate all sessions
5. Review `EnrollmentAudit` for any unauthorized changes

### Data Breach
1. Immediately revoke all database credentials
2. Rotate `DJANGO_SECRET_KEY`
3. Notify relevant authorities per DPDP Act / GDPR requirements
4. Contact Enterprise Legal team
