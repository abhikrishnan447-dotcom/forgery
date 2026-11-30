"""Multi-task RGB and forensic-residual network for image tampering."""

import torch
from torch import nn
from torch.nn import functional as F


NUM_CLASSES = 3
CLASS_NAMES = ("original", "copy_move", "splicing")


def _groups(channels):
    return min(8, channels)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, inputs):
        return self.layers(inputs)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(channels), channels),
        )
        self.activation = nn.GELU()

    def forward(self, inputs):
        return self.activation(inputs + self.block(inputs))


class MultiTaskForensicsNet(nn.Module):
    """Predict image authenticity/type and a pixel-level tamper mask.

    The input is RGB in [0, 1]. A fixed high-pass residual view is concatenated
    with RGB so the shared encoder can learn both semantic and editing cues.
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.stem = ConvBlock(6, 32)
        self.enc1 = ResidualBlock(32)
        self.down2 = ConvBlock(32, 64, stride=2)
        self.enc2 = ResidualBlock(64)
        self.down3 = ConvBlock(64, 128, stride=2)
        self.enc3 = ResidualBlock(128)
        self.down4 = ConvBlock(128, 256, stride=2)
        self.enc4 = ResidualBlock(256)

        self.dec3 = ConvBlock(256 + 128, 128)
        self.dec2 = ConvBlock(128 + 64, 64)
        self.dec1 = ConvBlock(64 + 32, 32)
        self.mask_head = nn.Conv2d(32, 1, kernel_size=1)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("Expected an NCHW RGB tensor with 3 channels.")
        low_frequency = F.avg_pool2d(rgb, kernel_size=5, stride=1, padding=2)
        forensic_view = rgb - low_frequency
        shared = torch.cat((rgb, forensic_view), dim=1)

        skip1 = self.enc1(self.stem(shared))
        skip2 = self.enc2(self.down2(skip1))
        skip3 = self.enc3(self.down3(skip2))
        deepest = self.enc4(self.down4(skip3))

        decoded = F.interpolate(deepest, size=skip3.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.dec3(torch.cat((decoded, skip3), dim=1))
        decoded = F.interpolate(decoded, size=skip2.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.dec2(torch.cat((decoded, skip2), dim=1))
        decoded = F.interpolate(decoded, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.dec1(torch.cat((decoded, skip1), dim=1))

        mask_logits = self.mask_head(decoded)
        class_logits = self.classifier(deepest)
        return {"class_logits": class_logits, "mask_logits": mask_logits}
