"""
backfill_attendance_emp_fields.py
----------------------------------
Run with:  python manage.py backfill_attendance_emp_fields

One-time backfill for existing AttendanceLog rows created before emp_code/
emp_name were added as denormalized columns. New rows are populated
automatically going forward (see AttendanceLog.save() and
tasks.log_attendance_task) — this command only needs to run once, after
applying migration 0006_attendancelog_emp_code_emp_name.

Rows with employee=None (unrecognized-face logs) are left with
emp_code/emp_name as NULL, which is correct — there is no employee to copy
from.
"""
from django.core.management.base import BaseCommand
from django.db.models import Q


class Command(BaseCommand):
    help = "Backfill emp_code/emp_name on existing AttendanceLog rows from their employee FK."

    def handle(self, *args, **options):
        from employees.models import AttendanceLog

        qs = (
            AttendanceLog.objects
            .filter(employee__isnull=False)
            .filter(Q(emp_code__isnull=True) | Q(emp_code='') | Q(emp_name__isnull=True) | Q(emp_name=''))
            .select_related('employee')
        )

        total = qs.count()
        if total == 0:
            self.stdout.write(self.style.SUCCESS("Nothing to backfill — all rows already have emp_code/emp_name."))
            return

        self.stdout.write(f"Backfilling {total} row(s)...")

        updated = 0
        batch = []
        BATCH_SIZE = 500

        for log in qs.iterator(chunk_size=BATCH_SIZE):
            log.emp_code = log.employee.emp_code
            log.emp_name = log.employee.name
            batch.append(log)
            if len(batch) >= BATCH_SIZE:
                AttendanceLog.objects.bulk_update(batch, ['emp_code', 'emp_name'])
                updated += len(batch)
                self.stdout.write(f"  ...{updated}/{total}")
                batch = []

        if batch:
            AttendanceLog.objects.bulk_update(batch, ['emp_code', 'emp_name'])
            updated += len(batch)

        self.stdout.write(self.style.SUCCESS(f"Done. Backfilled {updated} row(s)."))
