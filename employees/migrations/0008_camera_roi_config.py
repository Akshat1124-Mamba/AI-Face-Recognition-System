from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('employees', '0007_camera_cooldown_seconds_camera_location_type_and_more'),
    ]

    operations = [
        migrations.AddField(
            model_name='camera',
            name='roi_config',
            field=models.JSONField(
                blank=True,
                default=None,
                help_text=(
                    'Region of interest as percentage fractions of frame size: '
                    '{"x1_pct": 0.0, "y1_pct": 0.0, "x2_pct": 1.0, "y2_pct": 1.0}. '
                    'Null = full frame. Values must be in [0, 1].'
                ),
                null=True,
            ),
        ),
    ]
