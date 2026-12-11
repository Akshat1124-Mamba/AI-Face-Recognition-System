from django.core.management.base import BaseCommand
from django.db.models import Count
from django.utils import timezone
from datetime import timedelta
from employees.models import RecognitionAttempt, Employee

class Command(BaseCommand):
    help = 'Summarizes recognition telemetry data'

    def add_arguments(self, parser):
        parser.add_argument('--days', type=int, default=1, help='Number of days to look back')
        parser.add_argument('--employee', type=str, help='Specific employee code to filter by')

    def handle(self, *args, **options):
        days = options['days']
        emp_code = options['employee']
        
        start_time = timezone.now() - timedelta(days=days)
        qs = RecognitionAttempt.objects.filter(timestamp__gte=start_time)
        
        if emp_code:
            qs = qs.filter(top1_emp_code=emp_code)

        self.stdout.write(f"=== Recognition Report (Last {days} days) ===")
        total_attempts = qs.exclude(outcome='NO_FACE_DETECTED').count()
        if total_attempts == 0:
            self.stdout.write("No face recognition attempts recorded in this period.")
            return

        # Overall Summary
        outcomes = qs.exclude(outcome='NO_FACE_DETECTED').values('outcome').annotate(count=Count('id')).order_by('-count')
        matched = sum(o['count'] for o in outcomes if o['outcome'] == 'MATCHED')
        
        self.stdout.write(f"Total Faces Processed: {total_attempts}")
        self.stdout.write(f"Overall Recall (MATCHED): {matched} ({matched/total_attempts*100:.1f}%)")
        self.stdout.write("Breakdown by Outcome:")
        for o in outcomes:
            self.stdout.write(f"  - {o['outcome']}: {o['count']}")

        # Per Employee Breakdown
        self.stdout.write("\n=== Per Employee Breakdown ===")
        emp_outcomes = qs.exclude(outcome='NO_FACE_DETECTED').values('top1_emp_code', 'outcome').annotate(count=Count('id'))
        
        # Aggregate by employee
        from collections import defaultdict
        data = defaultdict(lambda: defaultdict(int))
        for row in emp_outcomes:
            if row['top1_emp_code']:
                data[row['top1_emp_code']][row['outcome']] = row['count']
                
        for emp, counts in sorted(data.items()):
            total = sum(counts.values())
            matched = counts.get('MATCHED', 0)
            self.stdout.write(f"\nEmployee: {emp} | Total: {total} | Matched: {matched} ({matched/total*100:.1f}%)")
            for outcome, count in sorted(counts.items(), key=lambda x: x[1], reverse=True):
                if outcome != 'MATCHED':
                    self.stdout.write(f"  - {outcome}: {count}")
