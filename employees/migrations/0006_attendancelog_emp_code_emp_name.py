# Generated manually to match Django 5.2.16 conventions on 2026-07-31

from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('employees', '0005_group_capture'),
    ]

    operations = [
        migrations.AddField(
            model_name='attendancelog',
            name='emp_code',
            field=models.CharField(blank=True, db_index=True, max_length=20, null=True),
        ),
        migrations.AddField(
            model_name='attendancelog',
            name='emp_name',
            field=models.CharField(blank=True, max_length=100, null=True),
        ),
    ]
