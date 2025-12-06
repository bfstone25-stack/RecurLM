# app/core/multimodal/audio_encoder.py

import torch
import torch.nn as nn
from torch import Tensor


class AudioEncoder(nn.Module):
    """
    Minimal audio encoder.
    Input: mel-spectrogram (B, 1, T, F)
    """

    def __init__(self, output_dim: int = 512):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.proj = nn.Linear(128, output_dim)

    def forward(self, audio: Tensor) -> Tensor:
        x = self.net(audio).view(audio.size(0), -1)
        return self.proj(x)
