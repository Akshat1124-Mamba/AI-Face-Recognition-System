"""
0004_phase4_upgrade.py
-----------------------
Phase 4 schema additions:

  - Employee: photo, email, phone, shift_start, shift_end, notes fields
  - Camera:   fps_target field
  - AttendanceLog: quality_score field
  - SystemAlert:   new model

Run: python manage.py migrate employees 0004
"""
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    dependencies = [
        ('employees', '0003_phase3_schema'),
    ]

    operations = [

        # ── Employee: Phase 4 extra fields ───────────────────────────────────
        migrations.AddField(
            model_name='employee',
            name='email',
            field=models.EmailField(
                blank=True,
                default='',
                help_text='Corporate email address for HR reports and notifications.',
                max_length=254,
            ),
        ),
        migrations.AddField(
            model_name='employee',
            name='phone',
            field=models.CharField(
                blank=True,
                default='',
                max_length=20,
                help_text='Mobile number for HR notifications.',
            ),
        ),
        migrations.AddField(
            model_name='employee',
            name='photo',
            field=models.ImageField(
                blank=True,
                null=True,
                upload_to='employee_photos/',
                help_text='Official HR headshot (separate from face recognition samples).',
            ),
        ),
        migrations.AddField(
            model_name='employee',
            name='designation',
            field=models.CharField(
                blank=True,
                default='',
                max_length=100,
                help_text='Job title / designation, e.g. "Senior Engineer".',
            ),
        ),
        migrations.AddField(
            model_name='employee',
            name='shift_start',
            field=models.TimeField(
                blank=True,
                null=True,
                help_text='Scheduled shift start time (for late arrival detection).',
            ),
        ),
        migrations.AddField(
            model_name='employee',
            name='shift_end',
            field=models.TimeField(
                blank=True,
                null=True,
                help_text='Scheduled shift end time (for early departure detection).',
            ),
        ),
        migrations.AddField(
            model_name='employee',
            name='notes',
            field=models.TextField(
                blank=True,
                default='',
                help_text='HR notes (medical leave, special access, etc.).',
            ),
        ),

        # ── Camera: fps_target field ─────────────────────────────────────────
        migrations.AddField(
            model_name='camera',
            name='fps_target',
            field=models.PositiveSmallIntegerField(
                default=5,
                help_text='Target frames-per-second for recognition processing. Higher = more CPU.',
            ),
        ),

        # ── AttendanceLog: quality_score field ───────────────────────────────
        migrations.AddField(
            model_name='attendancelog',
            name='quality_score',
            field=models.FloatField(
                blank=True,
                null=True,
                help_text='FaceQualityGate composite score at time of recognition (0-1).',
            ),
        ),
        migrations.AddIndex(
            model_name='attendancelog',
            index=models.Index(fields=['is_flagged_spoof', 'recognized_at'], name='att_spoof_time_idx'),
        ),

        # ── SystemAlert: new model ───────────────────────────────────────────
        migrations.CreateModel(
            name='SystemAlert',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('severity', models.CharField(
                    choices=[('INFO', 'Info'), ('WARNING', 'Warning'), ('CRITICAL', 'Critical')],
                    db_index=True, default='INFO', max_length=10,
                )),
                ('category', models.CharField(
                    choices=[
                        ('CAMERA', 'Camera'), ('INDEX', 'Recognition Index'),
                        ('SPOOF', 'Spoof Attempt'), ('SECURITY', 'Security'), ('SYSTEM', 'System'),
                    ],
                    db_index=True, default='SYSTEM', max_length=20,
                )),
                ('title', models.CharField(max_length=200)),
                ('message', models.TextField()),
                ('source', models.CharField(blank=True, max_length=100)),
                ('is_resolved', models.BooleanField(db_index=True, default=False)),
                ('resolved_by', models.CharField(blank=True, max_length=100)),
                ('resolved_at', models.DateTimeField(blank=True, null=True)),
                ('created_at', models.DateTimeField(auto_now_add=True, db_index=True)),
                ('camera', models.ForeignKey(
                    blank=True, null=True,
                    on_delete=django.db.models.deletion.SET_NULL,
                    to='employees.camera',
                )),
                ('attendance_log', models.ForeignKey(
                    blank=True, null=True,
                    on_delete=django.db.models.deletion.SET_NULL,
                    to='employees.attendancelog',
                )),
            ],
            options={
                'ordering': ['-created_at'],
            },
        ),
        migrations.AddIndex(
            model_name='systemalert',
            index=models.Index(
                fields=['severity', 'is_resolved', 'created_at'],
                name='alert_sev_res_idx',
            ),
        ),
    ]
