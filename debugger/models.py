from django.db import models


class CodeExecution(models.Model):
    """Model to store code execution history"""
    code = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
    execution_output = models.TextField(blank=True)
    miri_trace = models.JSONField(null=True, blank=True)
    status = models.CharField(max_length=50, default='pending')
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"Execution {self.id} - {self.created_at}"


class ToolFeedback(models.Model):
    """Stores user feedback for the Rust Visual Memory Debugger with DPDP Act 2023 consent."""
    name = models.CharField(max_length=100)
    email = models.EmailField()
    category = models.CharField(max_length=80, default='General Feedback')
    rating = models.PositiveSmallIntegerField(default=5)
    message = models.TextField(max_length=3000)
    dpdp_consent = models.BooleanField(default=False)
    dpdp_consent_timestamp = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.name} ({self.rating}/5 - {self.category}) - {self.created_at:%Y-%m-%d}"
