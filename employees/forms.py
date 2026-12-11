from django import forms
from .models import Employee, Department


class EmployeeForm(forms.ModelForm):
    class Meta:
        model = Employee
        fields = ['emp_code', 'name', 'branch', 'department', 'contractor_code', 'contractor_name']
        widgets = {
            'emp_code': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'e.g. EMP0231',
                'autocomplete': 'off',
            }),
            'name': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'Employee full name',
            }),
            'branch': forms.Select(attrs={'class': 'form-control'}),
            'department': forms.Select(attrs={
                'class': 'form-select',
            }),
            'contractor_code': forms.HiddenInput(),
            'contractor_name': forms.HiddenInput(),
        }

    def clean_emp_code(self):
        """Normalize emp_code to uppercase, no extra whitespace."""
        value = self.cleaned_data.get('emp_code', '')
        return value.strip().upper()
