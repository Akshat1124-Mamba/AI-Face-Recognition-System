from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    dependencies = [
        ('employees', '0008_camera_roi_config'),
    ]

    operations = [
        migrations.AddField(
            model_name='groupcapture',
            name='correlation_id',
            field=models.CharField(blank=True, db_index=True, max_length=64, null=True),
        ),
        migrations.AddField(
            model_name='groupcapture',
            name='is_attendance_linked',
            field=models.BooleanField(
                default=False,
                help_text=(
                    "True only for captures written by log_attendance_with_capture_task "
                    "(SYNC-1) — i.e. this capture is guaranteed to have a matching "
                    "AttendanceLog row. False for general foot-traffic captures saved by "
                    "the periodic _maybe_save_group_capture() path, which may contain "
                    "unenrolled/visitor faces with no attendance row at all."
                ),
            ),
        ),
        migrations.AddField(
            model_name='attendancelog',
            name='correlation_id',
            field=models.CharField(blank=True, db_index=True, max_length=64, null=True),
        ),
        migrations.AddField(
            model_name='attendancelog',
            name='group_capture',
            field=models.ForeignKey(
                blank=True,
                help_text=(
                    "The wide-frame GroupCapture written atomically alongside this log "
                    "(SYNC-1). A recognized (is_recognized=True) row is guaranteed to "
                    "have one — they are written in the same DB transaction."
                ),
                null=True,
                on_delete=django.db.models.deletion.SET_NULL,
                related_name='attendance_logs',
                to='employees.groupcapture',
            ),
        ),
    ]
