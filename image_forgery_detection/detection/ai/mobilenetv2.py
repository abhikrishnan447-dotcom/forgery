"""Shared MobileNetV2 architecture and preprocessing for CASIA 1.0."""

from PIL import Image, ImageOps


CLASS_NAMES = ("genuine", "forged")
MODEL_VERSION = "casia1-mobilenetv2-v1"
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def letterbox_image(image, size=IMAGE_SIZE):
    """Resize without changing aspect ratio, then center-pad to a square."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((size, size), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (127, 127, 127))
    offset = ((size - image.width) // 2, (size - image.height) // 2)
    canvas.paste(image, offset)
    return canvas


def build_transform(training=False):
    """ImageNet-normalized preprocessing; augmentation is train-split only."""
    from torchvision import transforms

    operations = [transforms.Lambda(lambda image: letterbox_image(image, IMAGE_SIZE))]
    if training:
        operations.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=5, fill=(127, 127, 127)),
            transforms.ColorJitter(brightness=0.05, contrast=0.05),
        ])
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return transforms.Compose(operations)


def build_model(pretrained=False):
    """Build a two-class torchvision MobileNetV2 model."""
    from torch import nn
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(CLASS_NAMES))
    return model


def image_tensor(image):
    """Return a normalized 1x3x224x224 tensor for inference."""
    import torch

    return build_transform(training=False)(image).unsqueeze(0)
