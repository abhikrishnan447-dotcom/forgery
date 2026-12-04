"""Run binary CASIA MobileNetV2 inference on one image; no localization output."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from .mobilenetv2 import CLASS_NAMES, MODEL_VERSION, build_model, image_tensor


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def predict(image_path, checkpoint_path, device_name="cpu"):
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; refusing to silently use CPU.")
    device = torch.device(device_name)
    image_path, checkpoint_path = Path(image_path), Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != "torchvision-mobilenet_v2-casia1-binary-v1":
        raise ValueError("Unsupported CASIA MobileNetV2 checkpoint architecture.")
    if checkpoint.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Checkpoint classes do not match this predictor.")
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    with Image.open(image_path) as opened:
        opened.load()
        tensor = image_tensor(opened).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor)[0], dim=0)
        confidence, index = probabilities.max(dim=0)
    result = {
        "prediction": CLASS_NAMES[int(index)],
        "confidence_score": float(confidence) * 100.0,
        "score_type": "raw softmax top-class score; not calibrated and not a guarantee",
        "model_version": checkpoint.get("model_version", MODEL_VERSION),
        "forgery_type": None,
        "localization": None,
        "localization_note": "Not trained: CASIA 1.0 Gt masks were unavailable.",
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "trained_models" / "casia1-mobilenetv2" / "best_model.pt")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(json.dumps(predict(args.image, args.checkpoint, args.device), indent=2))


if __name__ == "__main__":
    main()
