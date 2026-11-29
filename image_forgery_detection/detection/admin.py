from django.contrib import admin
from .models import ImageAnalysis


@admin.register(ImageAnalysis)
class ImageAnalysisAdmin(admin.ModelAdmin):
    list_display = ("id", "original_filename", "user", "status", "model_available", "created_at")
    list_filter = ("status", "model_available", "created_at")
    search_fields = ("original_filename", "user__email")
    readonly_fields = ("file_size", "created_at")
