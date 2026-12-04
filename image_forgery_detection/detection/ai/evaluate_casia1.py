"""Re-evaluate a saved CASIA 1.0 checkpoint on the held-out test split."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .casia1_data import Casia1Dataset, read_manifest
from .casia1_metrics import evaluate_loader
from .mobilenetv2 import CLASS_NAMES, MODEL_VERSION, build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def evaluate(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; refusing to silently use CPU.")
    device = torch.device(args.device)
    rows = read_manifest(args.manifest)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != "torchvision-mobilenet_v2-casia1-binary-v1":
        raise ValueError("Unsupported CASIA MobileNetV2 checkpoint architecture.")
    if checkpoint.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Checkpoint binary classes do not match this project.")
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    test_data = Casia1Dataset(rows, args.data_root, "test", training=False)
    loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    metrics = evaluate_loader(model, loader, device)
    metrics.update({
        "model_version": checkpoint.get("model_version", MODEL_VERSION),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "test_used_for_training_or_selection": False,
    })
    output = Path(args.output) if args.output else Path(args.checkpoint).with_name("metrics.json")
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"metrics_file": str(output.resolve()), "metrics": metrics}, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "training_data" / "casia1" / "manifest.csv")
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\downloads\CASIA 1.0 dataset"))
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "trained_models" / "casia1-mobilenetv2" / "best_model.pt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
