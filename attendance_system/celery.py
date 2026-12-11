"""
celery.py
---------
Celery lets the camera worker HAND OFF attendance logging (DB write + image
save to disk) to a background worker process instead of doing it inline on
the camera thread. This matters at production scale because:
  - Disk/DB writes occasionally stall (slow disk, DB lock contention) - you
    do not want a camera's face-recognition loop blocked while that happens.
  - With 6+ cameras and 1200 employees, decoupling capture from persistence
    keeps recognition latency stable regardless of write load.

Redis is used as the message broker (free, open-source, one small process).
"""
import os

from celery import Celery

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'attendance_system.settings')

app = Celery('attendance_system')
app.config_from_object('django.conf:settings', namespace='CELERY')
app.autodiscover_tasks()
