from django.contrib import admin
from .models import CodeExecution, ToolFeedback


@admin.register(CodeExecution)
class CodeExecutionAdmin(admin.ModelAdmin):
    list_display = ('id', 'created_at', 'status')
    list_filter = ('status', 'created_at')
    search_fields = ('code',)
    readonly_fields = ('created_at',)


@admin.register(ToolFeedback)
class ToolFeedbackAdmin(admin.ModelAdmin):
    list_display = ('id', 'name', 'email', 'category', 'rating', 'dpdp_consent', 'created_at')
    list_filter = ('category', 'rating', 'dpdp_consent', 'created_at')
    search_fields = ('name', 'email', 'message')
    readonly_fields = ('dpdp_consent_timestamp', 'created_at')
