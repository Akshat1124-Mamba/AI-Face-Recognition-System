# Windows Production Deployment (NSSM — no Docker)

Redis doesn't officially support native Windows. Two easy options:
  - **Memurai** (free Community edition, Redis-compatible, native Windows service): https://www.memurai.com/get-memurai
  - **WSL2**: run `redis-server` inside a WSL2 Ubuntu instance, exposed on localhost.
Either way, once it's running on port 6379, everything below works unchanged.

## 1. Install NSSM
Download from https://nssm.cc/download, extract, and put `nssm.exe` somewhere on PATH
(e.g. `C:\nssm\nssm.exe`).

## 2. Install the Web App as a service
```
nssm install Attendance-Web "C:\face_attendance\venv\Scripts\waitress-serve.exe"
nssm set Attendance-Web AppParameters "--listen=0.0.0.0:8000 attendance_system.wsgi:application"
nssm set Attendance-Web AppDirectory "C:\face_attendance\attendance_system"
nssm set Attendance-Web AppStdout "C:\face_attendance\attendance_system\logs\web_stdout.log"
nssm set Attendance-Web AppStderr "C:\face_attendance\attendance_system\logs\web_stderr.log"
nssm start Attendance-Web
```
(Requires `pip install waitress` — a production-grade WSGI server for Windows, since
Gunicorn doesn't run on Windows.)

## 3. Install the Camera Worker as a service
```
nssm install Attendance-CameraWorker "C:\face_attendance\venv\Scripts\python.exe"
nssm set Attendance-CameraWorker AppParameters "manage.py watch_cameras"
nssm set Attendance-CameraWorker AppDirectory "C:\face_attendance\attendance_system"
nssm set Attendance-CameraWorker AppStdout "C:\face_attendance\attendance_system\logs\camera_stdout.log"
nssm set Attendance-CameraWorker AppStderr "C:\face_attendance\attendance_system\logs\camera_stderr.log"
nssm set Attendance-CameraWorker AppRestartDelay 10000
nssm start Attendance-CameraWorker
```

## 4. Install the Celery Worker as a service
```
nssm install app-CeleryWorker "C:\face_attendance\venv\Scripts\celery.exe"
nssm set app-CeleryWorker AppParameters "-A attendance_system worker --loglevel=info --pool=solo"
nssm set app-CeleryWorker AppDirectory "C:\face_attendance\attendance_system"
nssm start app-CeleryWorker
```
(`--pool=solo` is required for Celery on Windows — the default prefork pool doesn't work there.)

## Managing the services
```
nssm restart Attendance-Web
nssm stop Attendance-CameraWorker
nssm status app-CeleryWorker
```
All three now auto-start on boot and auto-restart on crash — no more manually
re-opening terminal windows after a server restart.
