# Generated migration for Phase 3 schema changes
# Changes:
#  - FaceSample.embedding: JSONField → BinaryField (lossless, faster)
#  - AttendanceLog.recognized_at: new DateTimeField (actual recognition time)
#  - AttendanceLog.liveness_score, is_flagged_spoof: new fields
#  - AttendanceLog: new DB indexes
#  - Employee.is_active, department: new fields
#  - FaceSample: quality_score, pose_yaw, pose_pitch, is_active fields
#  - Camera: direction, branch, similarity_threshold_override fields
#  - Department: new model
#  - EnrollmentAudit: new model

import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('employees', '0002_camera_last_heartbeat_camera_last_status_and_more'),
    ]

    operations = [
        # ------------------------------------------------------------------
        # Department model
        # ------------------------------------------------------------------
        migrations.CreateModel(
            name='Department',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('name', models.CharField(max_length=100)),
                ('branch', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name='departments', to='employees.branch')),
            ],
            options={
                'ordering': ['name'],
                'unique_together': {('name', 'branch')},
            },
        ),

        # ------------------------------------------------------------------
        # Branch additions
        # ------------------------------------------------------------------
        migrations.AddField(
            model_name='branch',
            name='code',
            field=models.CharField(blank=True, default='', max_length=20, unique=True),
        ),
        migrations.AddField(
            model_name='branch',
            name='is_active',
            field=models.BooleanField(default=True),
        ),

        # ------------------------------------------------------------------
        # Employee additions
        # ------------------------------------------------------------------
        migrations.AddField(
            model_name='employee',
            name='department',
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name='employees', to='employees.department'),
        ),
        migrations.AddField(
            model_name='employee',
            name='is_active',
            field=models.BooleanField(default=True, help_text='Inactive employees are excluded from the recognition index.'),
        ),
        migrations.AddField(
            model_name='employee',
            name='updated_at',
            field=models.DateTimeField(auto_now=True),
        ),
        migrations.AddField(
            model_name='employee',
            name='biometric_consent_withdrawn',
            field=models.BooleanField(default=False),
        ),
        migrations.AddField(
            model_name='employee',
            name='biometric_consent_withdrawn_date',
            field=models.DateTimeField(blank=True, null=True),
        ),

        # ------------------------------------------------------------------
        # FaceSample changes
        # ------------------------------------------------------------------
        # Change embedding from JSONField to BinaryField
        migrations.RemoveField(model_name='facesample', name='embedding'),
        migrations.AddField(
            model_name='facesample',
            name='embedding',
            field=models.BinaryField(
                blank=True, null=True,
                help_text='512-d ArcFace embedding as raw float32 bytes.'
            ),
        ),
        migrations.AddField(
            model_name='facesample',
            name='is_active',
            field=models.BooleanField(default=True),
        ),
        migrations.AddField(
            model_name='facesample',
            name='quality_score',
            field=models.FloatField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name='facesample',
            name='pose_yaw',
            field=models.FloatField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name='facesample',
            name='pose_pitch',
            field=models.FloatField(blank=True, null=True),
        ),
        migrations.AddIndex(
            model_name='facesample',
            index=models.Index(fields=['employee', 'is_active'], name='facesample_emp_active_idx'),
        ),

        # ------------------------------------------------------------------
        # Camera additions
        # ------------------------------------------------------------------
        migrations.AddField(
            model_name='camera',
            name='branch',
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name='cameras', to='employees.branch'),
        ),
        migrations.AddField(
            model_name='camera',
            name='direction',
            field=models.CharField(choices=[('IN', 'Entry'), ('OUT', 'Exit'), ('BOTH', 'Both')], default='BOTH', max_length=4),
        ),
        migrations.AddField(
            model_name='camera',
            name='similarity_threshold_override',
            field=models.FloatField(blank=True, null=True),
        ),
        migrations.AlterField(
            model_name='camera',
            name='rtsp_url',
            field=models.CharField(max_length=500),
        ),
        migrations.AlterField(
            model_name='camera',
            name='last_status_detail',
            field=models.CharField(blank=True, max_length=500),
        ),

        # ------------------------------------------------------------------
        # AttendanceLog additions
        # ------------------------------------------------------------------
        migrations.AddField(
            model_name='attendancelog',
            name='recognized_at',
            field=models.DateTimeField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name='attendancelog',
            name='liveness_score',
            field=models.FloatField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name='attendancelog',
            name='is_flagged_spoof',
            field=models.BooleanField(default=False),
        ),
        migrations.AlterField(
            model_name='attendancelog',
            name='snapshot_image',
            field=models.ImageField(blank=True, null=True, upload_to='attendance_snapshots/%Y/%m/%d/'),
        ),
        migrations.AddIndex(
            model_name='attendancelog',
            index=models.Index(fields=['recognized_at'], name='attendancelog_recog_at_idx'),
        ),
        migrations.AddIndex(
            model_name='attendancelog',
            index=models.Index(fields=['camera', 'recognized_at'], name='attendancelog_cam_recog_idx'),
        ),
        migrations.AddIndex(
            model_name='attendancelog',
            index=models.Index(fields=['is_recognized'], name='attendancelog_is_recog_idx'),
        ),

        # ------------------------------------------------------------------
        # EnrollmentAudit model
        # ------------------------------------------------------------------
        migrations.CreateModel(
            name='EnrollmentAudit',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('emp_code_snapshot', models.CharField(max_length=20)),
                ('action', models.CharField(choices=[
                    ('ENROLL', 'Initial Enrollment'),
                    ('RE_ENROLL', 'Re-Enrollment'),
                    ('SAMPLE_ADD', 'Sample Added'),
                    ('SAMPLE_REMOVE', 'Sample Removed'),
                    ('CONSENT_GIVEN', 'Consent Given'),
                    ('CONSENT_WITHDRAWN', 'Consent Withdrawn'),
                    ('DELETE', 'Employee Deleted'),
                ], max_length=30)),
                ('performed_by', models.CharField(blank=True, max_length=100)),
                ('performed_at', models.DateTimeField(auto_now_add=True)),
                ('ip_address', models.GenericIPAddressField(blank=True, null=True)),
                ('notes', models.TextField(blank=True)),
                ('employee', models.ForeignKey(null=True, on_delete=django.db.models.deletion.SET_NULL, related_name='audit_logs', to='employees.employee')),
            ],
            options={'ordering': ['-performed_at']},
        ),
        migrations.AddIndex(
            model_name='enrollmentaudit',
            index=models.Index(fields=['emp_code_snapshot', 'performed_at'], name='enrollaudit_code_at_idx'),
        ),
    ]
