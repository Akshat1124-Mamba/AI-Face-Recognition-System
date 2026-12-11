from django.core.management.base import BaseCommand
from django.utils import timezone
from datetime import timedelta
from employees.models import Employee, EnrollmentAudit, RecognitionAttempt

class Command(BaseCommand):
    help = "Daily verification of re-enrolled employees to ensure they are matching in telemetry."

    def add_arguments(self, parser):
        parser.add_argument('--days', type=int, default=7, help='Number of days to look back for re-enrollments.')
        parser.add_argument('--hours', type=int, default=None, help='Number of hours to look back (overrides days).')

    def handle(self, *args, **options):
        days = options['days']
        hours = options['hours']
        if hours is not None:
            cutoff = timezone.now() - timedelta(hours=hours)
            lookback_str = f"{hours} hours"
        else:
            cutoff = timezone.now() - timedelta(days=days)
            lookback_str = f"{days} days"

        # 1. Find all employees who had an enrollment action in the last `days` days.
        # We look for action="ENROLL" or "RE_ENROLL"
        recent_audits = EnrollmentAudit.objects.filter(
            performed_at__gte=cutoff
        ).select_related('employee')

        # Get unique employees
        employees_to_check = {audit.employee for audit in recent_audits if audit.employee}

        if not employees_to_check:
            self.stdout.write(f"No employees were enrolled/re-enrolled in the last {lookback_str}.")
            return

        self.stdout.write(f"Found {len(employees_to_check)} employees enrolled/re-enrolled in the last {lookback_str}.")
        
        still_failing = []
        successes = []

        for emp in employees_to_check:
            # Check telemetry for real MATCHED events since their last enrollment audit
            # To be safe, we check matches since the cutoff, or strictly since their latest audit.
            latest_audit = EnrollmentAudit.objects.filter(employee=emp).order_by('-performed_at').first()
            audit_time = latest_audit.performed_at

            # Did they produce a real MATCHED event since audit_time?
            matches_count = RecognitionAttempt.objects.filter(
                top1_emp_code=emp.emp_code,
                outcome='MATCHED',
                timestamp__gte=audit_time
            ).count()

            if matches_count > 0:
                successes.append((emp, matches_count))
            else:
                # Let's also check if they were present but REJECTED
                rejected_count = RecognitionAttempt.objects.filter(
                    top1_emp_code=emp.emp_code,
                    timestamp__gte=audit_time
                ).exclude(outcome='MATCHED').count()
                
                still_failing.append((emp, rejected_count))

        self.stdout.write("\n--- VERIFICATION REPORT ---")
        
        self.stdout.write(f"\nSUCCESSFUL RE-ENROLLMENTS (Matched): {len(successes)}")
        for emp, count in successes:
            self.stdout.write(f"  [OK] {emp.emp_code} - {emp.name}: {count} MATCHED events")

        self.stdout.write(f"\nSTILL FAILING OR ABSENT: {len(still_failing)}")
        for emp, rejected_count in still_failing:
            if rejected_count > 0:
                self.stdout.write(self.style.ERROR(f"  [FAIL] {emp.emp_code} - {emp.name}: 0 Matches, but {rejected_count} REJECTED attempts (Present but failing)"))
            else:
                self.stdout.write(self.style.WARNING(f"  [ABSENT] {emp.emp_code} - {emp.name}: 0 Matches, 0 Rejected (Likely physically absent)"))

        if still_failing:
            self.stdout.write("\nACTION REQUIRED: Investigate employees marked [FAIL] for bad capture/lighting/angle.")
