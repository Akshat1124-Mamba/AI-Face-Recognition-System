"""
admin.py — Enterprise Attendance System Enterprise Admin (FIXED)
----------------------------------------------------------
Fixed: format_html does not support {:.2f} format specs on SafeString args.
       All float formatting now pre-formatted as strings before passing to format_html.
"""
from django.contrib import admin
from django.contrib import messages
from django.db.models import Q
from django.utils.html import format_html
from django.utils.safestring import mark_safe
from django.utils import timezone

from employees.models import (
    Branch, Department, Employee, FaceSample,
    Camera, AttendanceLog, EnrollmentAudit, GroupCapture, SystemAlert
)


# ── Branch ────────────────────────────────────────────────────────────────────
@admin.register(Branch)
class BranchAdmin(admin.ModelAdmin):
    list_display = ['code', 'name', 'is_active', 'employee_count']
    list_filter  = ['is_active']
    search_fields = ['name', 'code']
    list_editable = ['is_active']
    ordering = ['name']

    @admin.display(description='Employees')
    def employee_count(self, obj):
        count = Employee.objects.filter(branch=obj, is_active=True).count()
        return format_html('<span style="font-weight:700;color:#2563eb;">{}</span>', count)


# ── Department ────────────────────────────────────────────────────────────────
@admin.register(Department)
class DepartmentAdmin(admin.ModelAdmin):
    list_display  = ['name', 'branch', 'employee_count']
    list_filter   = ['branch']
    search_fields = ['name']
    ordering = ['branch__name', 'name']

    @admin.display(description='Employees')
    def employee_count(self, obj):
        count = Employee.objects.filter(department=obj, is_active=True).count()
        return format_html('<span style="font-weight:600;">{}</span>', count)


# ── FaceSample inline ─────────────────────────────────────────────────────────
class FaceSampleInline(admin.TabularInline):
    model  = FaceSample
    extra  = 0
    readonly_fields = ['thumb', 'quality_score', 'pose_yaw', 'pose_pitch', 'created_at', 'is_active']
    fields = ['thumb', 'is_active', 'quality_score', 'pose_yaw', 'pose_pitch', 'created_at']
    can_delete = False

    @admin.display(description='Preview')
    def thumb(self, obj):
        if obj.image:
            return format_html(
                '<img src="{}" style="width:60px;height:60px;object-fit:cover;'
                'border-radius:6px;border:2px solid #e2e8f0;">',
                obj.image.url
            )
        return '—'


# ── Multi-Select Contractor Filter ───────────────────────────────────────────
class MultiContractorFilter(admin.SimpleListFilter):
    title = 'contractor name'
    parameter_name = 'contractor_name'
    template = 'admin/multi_contractor_filter.html'
    field_lookup = 'contractor_name'

    def __init__(self, request, params, model, model_admin):
        self.selected_contractors = []
        if self.parameter_name in params:
            raw = params.get(self.parameter_name)
            if isinstance(raw, (list, tuple)):
                for r in raw:
                    for v in str(r).split(','):
                        v_s = v.strip()
                        if v_s and v_s not in self.selected_contractors:
                            self.selected_contractors.append(v_s)
            elif raw:
                for v in str(raw).split(','):
                    v_s = v.strip()
                    if v_s and v_s not in self.selected_contractors:
                        self.selected_contractors.append(v_s)
        super().__init__(request, params, model, model_admin)
        if self.selected_contractors:
            self.used_parameters[self.parameter_name] = self.selected_contractors

    def lookups(self, request, model_admin):
        contractors = (
            Employee.objects.exclude(contractor_name__isnull=True)
            .exclude(contractor_name='')
            .values_list('contractor_name', flat=True)
            .distinct()
            .order_by('contractor_name')
        )
        items = [(c, c) for c in contractors]
        items.insert(0, ('__none__', '(No Contractor / In-house)'))
        return items

    def queryset(self, request, queryset):
        if not self.selected_contractors:
            return queryset
        has_none = '__none__' in self.selected_contractors
        clean_names = [c for c in self.selected_contractors if c != '__none__']
        q = Q()
        if clean_names:
            lookup_in = f'{self.field_lookup}__in'
            q |= Q(**{lookup_in: clean_names})
        if has_none:
            lookup_null = f'{self.field_lookup}__isnull'
            lookup_exact = f'{self.field_lookup}'
            q |= Q(**{lookup_null: True}) | Q(**{lookup_exact: ''})
        return queryset.filter(q)

    def choices(self, changelist):
        for lookup, title in self.lookup_choices:
            yield {
                'selected': lookup in self.selected_contractors,
                'query_string': changelist.get_query_string({self.parameter_name: lookup}),
                'display': title,
                'value': lookup,
            }


class MultiContractorLogFilter(MultiContractorFilter):
    title = 'contractor name'
    parameter_name = 'contractor_name'
    field_lookup = 'employee__contractor_name'


# ── Employee ──────────────────────────────────────────────────────────────────
@admin.register(Employee)
class EmployeeAdmin(admin.ModelAdmin):
    class Media:
        js = ('js/select_all_btn.js',)

    list_display = [
        'avatar_thumb', 'emp_code', 'name', 'contractor_name', 'branch', 'department',
        'sample_count_badge', 'recognition_badge', 'active_badge',
        'consent_badge', 'created_at',
    ]
    list_display_links = ['emp_code', 'name']
    list_filter  = [MultiContractorFilter, 'branch', 'department', 'is_trained', 'is_active', 'biometric_consent_given']
    search_fields = ['emp_code', 'name', 'contractor_name']
    inlines = [FaceSampleInline]
    readonly_fields = ['created_at', 'updated_at', 'biometric_consent_date',
                       'biometric_consent_withdrawn_date', 'avatar_large']
    actions = ['withdraw_biometric_consent_action', 'force_retrain_action',
               'mark_active', 'mark_inactive', 'camera_reenroll_action',
               'export_to_excel_action']
    ordering = ['emp_code']
    date_hierarchy = 'created_at'
    list_per_page = 50

    fieldsets = (
        ('👤 Employee Details', {
            'fields': ('emp_code', 'name', 'contractor_name', 'contractor_code', 'branch', 'department', 'is_active', 'avatar_large'),
        }),
        ('🔒 Biometric Consent (GDPR/DPDP)', {
            'fields': ('biometric_consent_given', 'biometric_consent_date',
                       'biometric_consent_withdrawn_date'),
            'classes': ('collapse',),
        }),
        ('🤖 Recognition Status', {
            'fields': ('is_trained',),
            'classes': ('collapse',),
        }),
        ('📅 Timestamps', {
            'fields': ('created_at', 'updated_at'),
            'classes': ('collapse',),
        }),
    )

    @admin.display(description='')
    def avatar_thumb(self, obj):
        sample = obj.face_samples.filter(is_active=True).first()
        if sample and sample.image:
            return format_html(
                '<img src="{}" style="width:40px;height:40px;object-fit:cover;'
                'border-radius:50%;border:2px solid #e2e8f0;">',
                sample.image.url
            )
        initials = (obj.name or '?')[0].upper()
        return format_html(
            '<div style="width:40px;height:40px;border-radius:50%;background:#2563eb;'
            'color:#fff;display:flex;align-items:center;justify-content:center;'
            'font-weight:800;font-size:15px;">{}</div>',
            initials
        )

    @admin.display(description='Preview')
    def avatar_large(self, obj):
        sample = obj.face_samples.filter(is_active=True).first()
        if sample and sample.image:
            return format_html(
                '<img src="{}" style="width:120px;height:120px;object-fit:cover;'
                'border-radius:10px;border:2px solid #e2e8f0;">',
                sample.image.url
            )
        return '—'

    @admin.display(description='Samples')
    def sample_count_badge(self, obj):
        count = obj.face_samples.filter(is_active=True).count()
        color = '#059669' if count >= 3 else ('#d97706' if count > 0 else '#dc2626')
        return format_html(
            '<span style="background:{};color:#fff;padding:2px 10px;border-radius:999px;'
            'font-size:12px;font-weight:700;">{}</span>',
            color, str(count)
        )

    @admin.display(description='Recognition')
    def recognition_badge(self, obj):
        if obj.is_trained:
            return mark_safe(
                '<span style="background:#d1fae5;color:#059669;padding:2px 10px;'
                'border-radius:999px;font-size:12px;font-weight:700;">✓ Trained</span>'
            )
        return mark_safe(
            '<span style="background:#fee2e2;color:#dc2626;padding:2px 10px;'
            'border-radius:999px;font-size:12px;font-weight:700;">Not trained</span>'
        )

    @admin.display(description='Status')
    def active_badge(self, obj):
        if obj.is_active:
            return mark_safe(
                '<span style="background:#d1fae5;color:#059669;padding:2px 10px;'
                'border-radius:999px;font-size:12px;font-weight:700;">Active</span>'
            )
        return mark_safe(
            '<span style="background:#f1f5f9;color:#64748b;padding:2px 10px;'
            'border-radius:999px;font-size:12px;font-weight:700;">Inactive</span>'
        )

    @admin.display(description='Consent')
    def consent_badge(self, obj):
        if obj.biometric_consent_given:
            return mark_safe('<span style="color:#059669;font-weight:700;">✓ Given</span>')
        return mark_safe('<span style="color:#dc2626;font-weight:700;">✗ No</span>')

    @admin.action(description='✓ Mark selected employees as Active')
    def mark_active(self, request, queryset):
        updated = queryset.update(is_active=True)
        self.message_user(request, f'{updated} employee(s) marked active.', messages.SUCCESS)

    @admin.action(description='✗ Mark selected employees as Inactive')
    def mark_inactive(self, request, queryset):
        updated = queryset.update(is_active=False)
        self.message_user(request, f'{updated} employee(s) marked inactive.', messages.WARNING)

    @admin.action(description='[Camera] Re-enroll from IP camera (run in terminal for progress)')
    def camera_reenroll_action(self, request, queryset):
        import subprocess, sys, os
        camera = Camera.objects.filter(is_active=True).first()
        if not camera:
            self.message_user(request, 'No active camera found.', messages.ERROR)
            return
        launched = 0
        for emp in queryset:
            cmd = [
                sys.executable, 'manage.py', 'enroll_from_camera',
                '--emp_code', emp.emp_code,
                '--camera_id', str(camera.id),
                '--samples', '10', '--replace', '--no_wait',
            ]
            subprocess.Popen(cmd, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            launched += 1
        self.message_user(
            request,
            f'Camera re-enrollment started for {launched} employee(s) from camera "{camera.name}". '
            f'Check the terminal running the Django server for progress.',
            messages.SUCCESS
        )

    @admin.action(description='🔒 Withdraw biometric consent (archives all face samples)')
    def withdraw_biometric_consent_action(self, request, queryset):
        count = 0
        for emp in queryset:
            emp.withdraw_biometric_consent()
            count += 1
        self.message_user(
            request,
            f'Biometric consent withdrawn for {count} employee(s).',
            messages.WARNING
        )

    @admin.action(description='🔄 Force re-train recognition index for ALL employees')
    def force_retrain_action(self, request, queryset):
        try:
            from employees.tasks import retrain_recognizer_task
            retrain_recognizer_task.delay()
            self.message_user(request, '✓ Recognition index rebuild queued (background).', messages.SUCCESS)
        except Exception:
            from employees.face_engine import train_recognizer
            train_recognizer()
            self.message_user(request, '✓ Recognition index rebuilt synchronously.', messages.SUCCESS)

    @admin.action(description='📊 Export selected to Excel')
    def export_to_excel_action(self, request, queryset):
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
        from django.http import HttpResponse
        
        # =========================================================================
        # STYLE CONSTANTS — restrained enterprise visual language
        # =========================================================================
        NAVY = 'FF1F2937'
        NAVY_ACCENT = 'FF2C3E63'
        SOFT_GREEN = 'FFD9F2E0'
        SOFT_GREEN_TEXT = 'FF166534'
        SOFT_RED = 'FFFAD9D9'
        SOFT_RED_TEXT = 'FF9B1C1C'
        ALT_ROW = 'FFF7F8FA'
        WHITE = 'FFFFFFFF'

        FONT_NAME = 'Calibri'
        thin = Side(style='thin', color='FFD9D9D9')
        thin_border = Border(left=thin, right=thin, top=thin, bottom=thin)

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Employees"
        
        generated_on = timezone.localtime(timezone.now()).strftime('%d-%b-%Y %I:%M %p')

        TABLE_COLS = [
            ('Sr. No.', 8),
            ('Emp Code', 14),
            ('Name', 28),
            ('Contractor', 20),
            ('Branch', 20),
            ('Department', 20),
            ('Is Active', 12),
            ('Is Trained', 16),
            ('Biometric Consent', 18),
            ('Samples', 12),
            ('Created At', 22),
        ]
        N_COLS = len(TABLE_COLS)

        # ---- Row 1: Company name
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N_COLS)
        c = ws.cell(row=1, column=1, value='ENTERPRISE ATTENDANCE')
        c.font = Font(name=FONT_NAME, size=16, bold=True, color=WHITE)
        c.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[1].height = 28
        for col in range(1, N_COLS + 1):
            ws.cell(row=1, column=col).fill = PatternFill('solid', fgColor=NAVY)

        # ---- Row 2: System name
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=N_COLS)
        c = ws.cell(row=2, column=1, value='AI FACE RECOGNITION ATTENDANCE SYSTEM')
        c.font = Font(name=FONT_NAME, size=11, bold=True, color=WHITE)
        c.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[2].height = 18
        for col in range(1, N_COLS + 1):
            ws.cell(row=2, column=col).fill = PatternFill('solid', fgColor=NAVY_ACCENT)

        # ---- Row 3: Report title
        ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=N_COLS)
        c = ws.cell(row=3, column=1, value='EMPLOYEE MASTER DATA REPORT')
        c.font = Font(name=FONT_NAME, size=13, bold=True, color='FF1F2937')
        c.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[3].height = 22

        # ---- Row 4: Generated On
        ws.merge_cells(start_row=4, start_column=1, end_row=4, end_column=N_COLS)
        c = ws.cell(row=4, column=1, value=f'Generated On: {generated_on}')
        c.font = Font(name=FONT_NAME, size=10, italic=True, color='FF444444')
        c.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[4].height = 16

        ws.row_dimensions[5].height = 8 # spacer

        # ---- Row 6: Summary Cards
        summary_row = 6
        active_count = queryset.filter(is_active=True).count()
        trained_count = queryset.filter(is_trained=True).count()
        
        cards = [
            ('SELECTED EMPLOYEES', queryset.count(), 'FFDCEAFB', 'FF1D4ED8'),
            ('ACTIVE EMPLOYEES', active_count, SOFT_GREEN, SOFT_GREEN_TEXT),
            ('TRAINED (ENROLLED)', trained_count, SOFT_GREEN, SOFT_GREEN_TEXT),
        ]
        
        n_cards = len(cards)
        base_width = N_COLS // n_cards
        remainder = N_COLS % n_cards
        col_cursor = 1
        for i, (label, value, fill_color, text_color) in enumerate(cards):
            span = base_width + (1 if i < remainder else 0)
            end_col = col_cursor + span - 1
            ws.merge_cells(start_row=summary_row, start_column=col_cursor,
                            end_row=summary_row, end_column=end_col)
            ws.merge_cells(start_row=summary_row + 1, start_column=col_cursor,
                            end_row=summary_row + 1, end_column=end_col)

            label_cell = ws.cell(row=summary_row, column=col_cursor, value=label)
            label_cell.font = Font(name=FONT_NAME, size=9, bold=True, color='FF6B7280')
            label_cell.alignment = Alignment(horizontal='center')

            value_cell = ws.cell(row=summary_row + 1, column=col_cursor, value=value)
            value_cell.font = Font(name=FONT_NAME, size=16, bold=True, color=text_color)
            value_cell.alignment = Alignment(horizontal='center')

            for r_ in (summary_row, summary_row + 1):
                for col in range(col_cursor, end_col + 1):
                    cell = ws.cell(row=r_, column=col)
                    cell.fill = PatternFill('solid', fgColor=fill_color)
                    cell.border = thin_border

            col_cursor = end_col + 1

        ws.row_dimensions[summary_row].height = 16
        ws.row_dimensions[summary_row + 1].height = 26
        ws.row_dimensions[summary_row + 2].height = 8

        # ---- Table Header
        header_row = summary_row + 3
        for idx, (col_name, width) in enumerate(TABLE_COLS, start=1):
            cell = ws.cell(row=header_row, column=idx, value=col_name)
            cell.font = Font(name=FONT_NAME, size=10, bold=True, color=WHITE)
            cell.fill = PatternFill('solid', fgColor=NAVY)
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = thin_border
            ws.column_dimensions[get_column_letter(idx)].width = width
        ws.row_dimensions[header_row].height = 22

        # ---- Table Data
        data_start_row = header_row + 1
        for i, emp in enumerate(queryset):
            row_idx = data_start_row + i
            
            branch_name = emp.branch.name if emp.branch else '-'
            dept_name = emp.department.name if emp.department else '-'
            sample_count = emp.face_samples.filter(is_active=True).count()
            
            created_str = ''
            if emp.created_at:
                created_str = timezone.localtime(emp.created_at).strftime('%Y-%m-%d %H:%M:%S')

            row_values = [
                i + 1,
                emp.emp_code,
                emp.name,
                emp.contractor_name or '-',
                branch_name,
                dept_name,
                'Yes' if emp.is_active else 'No',
                'Yes' if emp.is_trained else 'No',
                'Yes' if emp.biometric_consent_given else 'No',
                sample_count,
                created_str
            ]

            is_alt = (i % 2 == 1)
            row_fill = PatternFill('solid', fgColor=ALT_ROW) if is_alt else PatternFill('solid', fgColor=WHITE)

            for col_idx, value in enumerate(row_values, start=1):
                cell = ws.cell(row=row_idx, column=col_idx, value=value)
                cell.font = Font(name=FONT_NAME, size=10, bold=(col_idx == 3))
                cell.border = thin_border
                cell.alignment = Alignment(horizontal='center', vertical='center')
                
                # Special styling for Is Trained
                if col_idx == 8:  # Is Trained
                    if emp.is_trained:
                        cell.fill = PatternFill('solid', fgColor=SOFT_GREEN)
                        cell.font = Font(name=FONT_NAME, size=10, bold=True, color=SOFT_GREEN_TEXT)
                    else:
                        cell.fill = PatternFill('solid', fgColor=SOFT_RED)
                        cell.font = Font(name=FONT_NAME, size=10, bold=True, color=SOFT_RED_TEXT)
                else:
                    cell.fill = row_fill

            ws.row_dimensions[row_idx].height = 20

        # Freeze panes so header remains visible when scrolling down
        ws.freeze_panes = ws.cell(row=data_start_row, column=1)

        response = HttpResponse(content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        response['Content-Disposition'] = 'attachment; filename="employee_master_export.xlsx"'
        wb.save(response)
        return response


# ── Camera ────────────────────────────────────────────────────────────────────
@admin.register(Camera)
class CameraAdmin(admin.ModelAdmin):
    list_display = ['name', 'location', 'branch', 'direction', 'is_active',
                    'health_badge', 'last_heartbeat', 'similarity_threshold_override']
    list_filter   = ['is_active', 'last_status', 'branch', 'direction']
    readonly_fields = ['last_heartbeat', 'last_status', 'last_status_detail']
    search_fields = ['name', 'location']
    list_editable = ['is_active', 'direction']
    ordering = ['branch__name', 'name']

    @admin.display(description='Health')
    def health_badge(self, obj):
        stale = obj.last_heartbeat is None or (timezone.now() - obj.last_heartbeat).total_seconds() > 60
        if stale:
            return mark_safe(
                '<span style="background:#fee2e2;color:#dc2626;padding:2px 10px;'
                'border-radius:999px;font-size:12px;font-weight:700;">● Offline</span>'
            )
        status_colors = {
            'OK':           ('#d1fae5', '#059669'),
            'DISCONNECTED': ('#fee2e2', '#dc2626'),
            'ERROR':        ('#fee2e2', '#dc2626'),
            'UNKNOWN':      ('#fef3c7', '#d97706'),
        }
        bg, fg = status_colors.get(obj.last_status, ('#fef3c7', '#d97706'))
        label = obj.last_status or 'UNKNOWN'
        return format_html(
            '<span style="background:{};color:{};padding:2px 10px;border-radius:999px;'
            'font-size:12px;font-weight:700;">● {}</span>',
            bg, fg, label
        )


# ── AttendanceLog ─────────────────────────────────────────────────────────────
@admin.register(AttendanceLog)
class AttendanceLogAdmin(admin.ModelAdmin):
    list_display = [
        'snapshot_col', 'employee_col', 'contractor_col', 'direction_badge', 'camera',
        'time_col', 'confidence_bar', 'status_col', 'is_flagged_spoof',
    ]
    list_display_links = ['employee_col']
    list_filter   = [MultiContractorLogFilter, 'direction', 'is_recognized', 'is_flagged_spoof', 'camera',
                     ('recognized_at', admin.DateFieldListFilter)]
    date_hierarchy = 'timestamp'
    search_fields  = ['employee__emp_code', 'employee__name', 'employee__contractor_name']
    readonly_fields = ['timestamp', 'recognized_at', 'snapshot_preview']
    ordering = ['-recognized_at', '-timestamp']
    list_per_page  = 100
    list_select_related = ['employee', 'employee__branch', 'camera']

    @admin.display(description='Photo')
    def snapshot_col(self, obj):
        url = obj.fallback_photo_url
        if url:
            return format_html(
                '<a href="{}" target="_blank">'
                '<img src="{}" style="width:52px;height:52px;object-fit:cover;'
                'border-radius:6px;border:2px solid #e2e8f0;" '
                'onerror="this.onerror=null;this.style.display=\'none\';"></a>',
                url, url
            )
        return format_html(
            '<div style="width:52px;height:52px;border-radius:6px;background:#f1f5f9;'
            'display:flex;align-items:center;justify-content:center;font-size:20px;">{}</div>',
            '📷'
        )

    @admin.display(description='Snapshot')
    def snapshot_preview(self, obj):
        url = obj.fallback_photo_url
        if url:
            return format_html(
                '<img src="{}" style="max-width:400px;max-height:400px;border-radius:10px;" '
                'onerror="this.onerror=null;this.style.display=\'none\';">',
                url
            )
        return '—'

    @admin.display(description='Employee')
    def employee_col(self, obj):
        if obj.employee:
            sample = obj.employee.face_samples.filter(is_active=True).first()
            avatar_html = ''
            if sample and sample.image:
                avatar_html = format_html(
                    '<img src="{}" style="width:32px;height:32px;object-fit:cover;'
                    'border-radius:50%;margin-right:8px;border:1px solid #e2e8f0;vertical-align:middle;">',
                    sample.image.url
                )
            return format_html(
                '{}<strong>{}</strong><br>'
                '<span style="font-size:11px;color:#64748b;font-family:monospace;">{}</span>',
                avatar_html, obj.employee.name, obj.employee.emp_code
            )
        return mark_safe(
            '<span style="color:#dc2626;font-weight:600;">Unknown Person</span>'
        )

    @admin.display(description='Contractor')
    def contractor_col(self, obj):
        if obj.employee and obj.employee.contractor_name:
            return obj.employee.contractor_name
        return '—'

    @admin.display(description='Direction')
    def direction_badge(self, obj):
        if obj.direction == 'IN':
            return mark_safe(
                '<span style="background:#d1fae5;color:#059669;padding:3px 12px;'
                'border-radius:999px;font-size:12px;font-weight:700;">▶ IN</span>'
            )
        elif obj.direction == 'OUT':
            return mark_safe(
                '<span style="background:#fef3c7;color:#d97706;padding:3px 12px;'
                'border-radius:999px;font-size:12px;font-weight:700;">◀ OUT</span>'
            )
        return '—'

    @admin.display(description='Time')
    def time_col(self, obj):
        t = obj.recognized_at or obj.timestamp
        if not t:
            return '—'
        local_t = timezone.localtime(t)
        return format_html(
            '<strong style="font-size:14px;">{}</strong><br>'
            '<span style="font-size:11px;color:#64748b;">{}</span>',
            local_t.strftime('%H:%M:%S'),
            local_t.strftime('%d %b %Y')
        )

    @admin.display(description='Confidence')
    def confidence_bar(self, obj):
        if obj.confidence_score is None:
            return '—'
        s = float(obj.confidence_score)
        pct = int(min(100, round(s * 100)))
        # Pre-format float as string — format_html cannot use {:.2f} on SafeString
        s_str = '{:.2f}'.format(s)
        color = '#059669' if s >= 0.70 else ('#d97706' if s >= 0.52 else '#dc2626')
        return format_html(
            '<div style="display:flex;flex-direction:column;gap:2px;min-width:80px;">'
            '<span style="font-weight:700;color:{};font-size:13px;">{}</span>'
            '<div style="height:4px;background:#f1f5f9;border-radius:999px;overflow:hidden;width:80px;">'
            '<div style="width:{}%;height:4px;background:{};border-radius:999px;"></div>'
            '</div></div>',
            color, s_str, str(pct), color
        )

    @admin.display(description='Status')
    def status_col(self, obj):
        if obj.is_flagged_spoof:
            return mark_safe(
                '<span style="background:#fff1f2;color:#be123c;padding:2px 10px;'
                'border-radius:999px;font-size:12px;font-weight:700;">⚠ Spoof?</span>'
            )
        if obj.is_recognized and obj.employee:
            return mark_safe(
                '<span style="background:#eff6ff;color:#2563eb;padding:2px 10px;'
                'border-radius:999px;font-size:12px;font-weight:700;">✓ Confirmed</span>'
            )
        return mark_safe(
            '<span style="background:#fee2e2;color:#dc2626;padding:2px 10px;'
            'border-radius:999px;font-size:12px;font-weight:700;">Needs Review</span>'
        )


# ── FaceSample standalone ─────────────────────────────────────────────────────
@admin.register(FaceSample)
class FaceSampleAdmin(admin.ModelAdmin):
    list_display  = ['thumb', 'employee', 'quality_badge', 'pose_info', 'is_active', 'created_at']
    list_filter   = ['is_active', 'employee__branch']
    search_fields = ['employee__emp_code', 'employee__name']
    readonly_fields = ['created_at', 'thumb']
    ordering = ['-created_at']
    list_per_page = 50

    @admin.display(description='Preview')
    def thumb(self, obj):
        if obj.image:
            return format_html(
                '<img src="{}" style="width:56px;height:56px;object-fit:cover;'
                'border-radius:8px;border:2px solid #e2e8f0;">',
                obj.image.url
            )
        return '—'

    @admin.display(description='Quality')
    def quality_badge(self, obj):
        if obj.quality_score is None:
            return '—'
        s = float(obj.quality_score)
        s_str = '{:.2f}'.format(s)
        color = '#059669' if s >= 0.85 else ('#d97706' if s >= 0.70 else '#dc2626')
        return format_html('<span style="color:{};font-weight:700;">{}</span>', color, s_str)

    @admin.display(description='Pose (Yaw / Pitch)')
    def pose_info(self, obj):
        if obj.pose_yaw is not None:
            yaw_str   = '{:.0f}'.format(obj.pose_yaw or 0)
            pitch_str = '{:.0f}'.format(obj.pose_pitch or 0)
            return format_html(
                '<span style="font-family:monospace;font-size:12px;">'
                'Yaw: {}° / Pitch: {}°</span>',
                yaw_str, pitch_str
            )
        return '—'


# ── EnrollmentAudit ───────────────────────────────────────────────────────────
@admin.register(EnrollmentAudit)
class EnrollmentAuditAdmin(admin.ModelAdmin):
    list_display  = ['emp_code_snapshot', 'action_badge', 'performed_by',
                     'ip_address', 'performed_at', 'notes_short']
    list_filter   = ['action']
    search_fields = ['emp_code_snapshot', 'performed_by']
    date_hierarchy = 'performed_at'
    readonly_fields = ['performed_at']
    ordering = ['-performed_at']
    list_per_page = 100

    @admin.display(description='Action')
    def action_badge(self, obj):
        colors = {
            'ENROLL':    ('#d1fae5', '#059669'),
            'RE_ENROLL': ('#eff6ff', '#2563eb'),
            'WITHDRAW':  ('#fee2e2', '#dc2626'),
            'DELETE':    ('#fef2f2', '#b91c1c'),
        }
        bg, fg = colors.get(obj.action, ('#f1f5f9', '#64748b'))
        return format_html(
            '<span style="background:{};color:{};padding:2px 10px;border-radius:999px;'
            'font-size:12px;font-weight:700;">{}</span>',
            bg, fg, obj.action
        )

    @admin.display(description='Notes')
    def notes_short(self, obj):
        if obj.notes:
            return obj.notes[:80] + ('…' if len(obj.notes) > 80 else '')
        return '—'


# ── GroupCapture ──────────────────────────────────────────────────────────────
@admin.register(GroupCapture)
class GroupCaptureAdmin(admin.ModelAdmin):
    list_display = ['snapshot_col', 'id', 'captured_at', 'camera', 'face_count', 'recognized_count']
    list_display_links = ['id']
    list_filter = ['camera']
    date_hierarchy = 'captured_at'
    ordering = ['-captured_at']
    list_per_page = 100
    readonly_fields = ['captured_at', 'snapshot_preview']

    @admin.display(description='Photo')
    def snapshot_col(self, obj):
        if obj.snapshot_image:
            return format_html(
                '<a href="{}" target="_blank">'
                '<img src="{}" style="width:52px;height:52px;object-fit:cover;'
                'border-radius:6px;border:2px solid #e2e8f0;"></a>',
                obj.snapshot_image.url, obj.snapshot_image.url
            )
        return format_html(
            '<div style="width:52px;height:52px;border-radius:6px;background:#f1f5f9;'
            'display:flex;align-items:center;justify-content:center;font-size:20px;">{}</div>',
            '👥'
        )

    @admin.display(description='Snapshot')
    def snapshot_preview(self, obj):
        if obj.snapshot_image:
            return format_html(
                '<img src="{}" style="max-width:600px;max-height:600px;border-radius:10px;">',
                obj.snapshot_image.url
            )
        return '—'



# ── SystemAlert ───────────────────────────────────────────────────────────────
@admin.register(SystemAlert)
class SystemAlertAdmin(admin.ModelAdmin):
    list_display = ['created_at', 'severity', 'category', 'title', 'is_resolved']
    list_filter = ['severity', 'category', 'is_resolved']
    search_fields = ['title', 'message', 'source']
    date_hierarchy = 'created_at'
    ordering = ['-created_at']
    list_per_page = 100