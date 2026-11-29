from pathlib import Path
import uuid

from django.conf import settings
from django.db import models


def analysis_upload_path(instance, filename):
    extension = Path(filename).suffix.lower()
    return f"analyses/{instance.user_id}/{uuid.uuid4().hex}{extension}"


class ImageAnalysis(models.Model):
    class Status(models.TextChoices):
        ORIGINAL = "original", "Original"
        FORGED = "forged", "Forged"
        INCONCLUSIVE = "inconclusive", "Inconclusive"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="image_analyses",
    )
    image = models.ImageField(upload_to=analysis_upload_path)
    original_filename = models.CharField(max_length=255)
    file_size = models.PositiveBigIntegerField()
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.INCONCLUSIVE,
    )
    model_available = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["user", "-created_at"])]

    def __str__(self):
        return f"{self.original_filename} ({self.get_status_display()})"
