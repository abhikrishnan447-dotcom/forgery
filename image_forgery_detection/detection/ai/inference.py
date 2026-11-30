"""Optional Django inference adapter for a trained local checkpoint.

PyTorch is imported only when a checkpoint is configured, so the website remains
usable while the training environment and weights are still being prepared.
"""

from io import BytesIO
import logging
from pathlib import Path
import threading

from PIL import Image, ImageOps

from django.conf import settings
from django.core.files.base import ContentFile

from ..models import ImageAnalysis


CLASS_NAMES = ("original", "copy_move", "splicing")


logger = logging.getLogger(__name__)
_MODEL_CACHE = None
_MODEL_LOCK = threading.Lock()


def _checkpoint_path():
    path = Path(settings.FORGERY_MODEL_PATH)
    return path if path.is_absolute() else settings.BASE_DIR / path


def _load_model():
    global _MODEL_CACHE
    path = _checkpoint_path()
    if not path.is_file():
        return None
    signature = (str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size)
    with _MODEL_LOCK:
        if _MODEL_CACHE and _MODEL_CACHE[0] == signature:
            return _MODEL_CACHE[1:]

        import torch
        from .network import MultiTaskForensicsNet

        configured_device = settings.FORGERY_MODEL_DEVICE
        if configured_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA inference was requested but is unavailable.")
        device = torch.device(
            "cuda" if configured_device == "cuda" or (configured_device == "auto" and torch.cuda.is_available()) else "cpu"
        )
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint.get("architecture") != "MultiTaskForensicsNet-v1":
            raise ValueError("Unsupported model architecture.")
        class_names = tuple(checkpoint.get("class_names", ()))
        if (
            len(class_names) < 2
            or len(set(class_names)) != len(class_names)
            or any(name not in CLASS_NAMES for name in class_names)
            or "original" not in class_names
        ):
            raise ValueError("Checkpoint classes do not match this application.")
        image_size = int(checkpoint.get("image_size", 0))
        if image_size < 128 or image_size > 2048:
            raise ValueError("Checkpoint image size is invalid.")
        temperature = float(checkpoint.get("temperature", 1.0))
        mask_threshold = float(checkpoint.get("mask_threshold", 1.01))
        if temperature <= 0 or not 0 <= mask_threshold <= 1:
            raise ValueError("Checkpoint calibration metadata is invalid.")
        thresholds = checkpoint.get("confidence_thresholds", {})
        if any(name not in thresholds for name in class_names):
            raise ValueError("Checkpoint is missing calibrated class thresholds.")
        model = MultiTaskForensicsNet(num_classes=len(class_names))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(device)
        model.eval()
        _MODEL_CACHE = (signature, model, torch, device, image_size, temperature,
                        float(mask_threshold), thresholds, str(checkpoint.get("model_version", "trained-model")),
                        class_names)
        return _MODEL_CACHE[1:]


def _letterbox_geometry(width, height, size):
    scale = min(size / width, size / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    return new_width, new_height, (size - new_width) // 2, (size - new_height) // 2


def _heatmap_png(image, mask_probabilities, image_size, threshold):
    import numpy as np

    width, height = image.size
    resized_width, resized_height, left, top = _letterbox_geometry(width, height, image_size)
    probabilities = Image.fromarray(
        np.clip(mask_probabilities * 255, 0, 255).astype(np.uint8), mode="L"
    )
    probabilities = probabilities.crop((left, top, left + resized_width, top + resized_height))
    probabilities = probabilities.resize((width, height), Image.Resampling.BILINEAR)
    values = np.asarray(probabilities, dtype=np.float32) / 255.0
    selected = values >= threshold
    if not selected.any():
        return None

    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    alpha = np.where(selected, 0.22 + 0.5 * np.clip((values - threshold) / max(1 - threshold, 1e-6), 0, 1), 0)
    forensic_color = np.zeros_like(base)
    forensic_color[..., 0] = 255
    forensic_color[..., 1] = 56
    forensic_color[..., 2] = 48
    composite = np.clip(base * (1 - alpha[..., None]) + forensic_color * alpha[..., None], 0, 255)
    output = BytesIO()
    Image.fromarray(composite.astype(np.uint8), mode="RGB").save(output, format="PNG")
    return output.getvalue()


def _mark_unavailable(analysis):
    analysis.status = ImageAnalysis.Status.INCONCLUSIVE
    analysis.model_available = False
    analysis.forgery_type = ""
    analysis.confidence_score = None
    analysis.model_version = ""
    analysis.heatmap = ""
    analysis.save(update_fields=[
        "status", "model_available", "forgery_type", "confidence_score", "model_version", "heatmap"
    ])
    return analysis


def run_analysis(analysis):
    """Run inference when safe weights exist; otherwise preserve an honest result."""
    try:
        loaded = _load_model()
    except ImportError:
        logger.info("PyTorch is not installed; analysis %s remains inconclusive.", analysis.pk)
        return _mark_unavailable(analysis)
    except Exception:
        logger.error("The configured forgery model could not be loaded for analysis %s.", analysis.pk)
        return _mark_unavailable(analysis)
    if loaded is None:
        return _mark_unavailable(analysis)

    model, torch, device, image_size, temperature, mask_threshold, confidence_thresholds, model_version, class_names = loaded
    try:
        import numpy as np

        with analysis.image.open("rb") as source:
            with Image.open(source) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = image.size
        resized_width, resized_height, left, top = _letterbox_geometry(width, height, image_size)
        resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (image_size, image_size), (127, 127, 127))
        canvas.paste(resized, (left, top))
        input_array = np.asarray(canvas, dtype=np.float32) / 255.0
        input_tensor = torch.from_numpy(input_array.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        with torch.inference_mode():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs["class_logits"] / temperature, dim=1)[0]
            confidence, predicted_index = probabilities.max(dim=0)
            mask_probabilities = torch.sigmoid(outputs["mask_logits"])[0, 0].cpu().numpy()

        predicted_name = class_names[int(predicted_index)]
        confidence_value = float(confidence) * 100
        accepted = float(confidence) >= float(confidence_thresholds[predicted_name])
        analysis.model_available = True
        analysis.model_version = model_version[:80]
        analysis.confidence_score = confidence_value
        analysis.forgery_type = ""
        analysis.heatmap = ""
        if not accepted:
            analysis.status = ImageAnalysis.Status.INCONCLUSIVE
        elif predicted_name == "original":
            analysis.status = ImageAnalysis.Status.ORIGINAL
        else:
            analysis.status = ImageAnalysis.Status.FORGED
            analysis.forgery_type = predicted_name
            heatmap = _heatmap_png(image, mask_probabilities, image_size, mask_threshold)
            if heatmap is not None:
                analysis.heatmap.save("localization.png", ContentFile(heatmap), save=False)

        analysis.save(update_fields=[
            "status", "model_available", "forgery_type", "confidence_score", "model_version", "heatmap"
        ])
        return analysis
    except Exception:
        logger.error("Inference failed for analysis %s; returning an inconclusive result.", analysis.pk)
        return _mark_unavailable(analysis)
