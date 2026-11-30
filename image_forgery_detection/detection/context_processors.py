from pathlib import Path

from django.conf import settings


def integration_status(request):
    """Expose configuration presence without loading weights on every page."""
    model_path = Path(settings.FORGERY_MODEL_PATH)
    if not model_path.is_absolute():
        model_path = settings.BASE_DIR / model_path
    return {
        "forgery_checkpoint_configured": model_path.is_file(),
        "google_login_enabled": settings.GOOGLE_LOGIN_ENABLED,
    }
