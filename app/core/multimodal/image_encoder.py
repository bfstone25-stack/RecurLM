# app/core/multimodal/image_encoder.py

import torch
import torch.nn as nn
from torch import Tensor


class ImageEncoder(nn.Module):
    """
    Small CNN-based visual encoder.
    Replace with ViT, CLIP-ImageEncoder, etc.
    """

    def __init__(self, output_dim: int = 512):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.proj = nn.Linear(128, output_dim)

    def forward(self, img: Tensor) -> Tensor:
        """
        img: (B, 3, H, W)
        returns (B, output_dim)
        """
        feat = self.cnn(img).view(img.size(0), -1)
        return self.proj(feat)
