# app/core/multimodal/projections.py

import torch
import torch.nn as nn
from torch import Tensor


class ModalProjector(nn.Module):
    """
    Projects visual/audio embeddings into LM hidden dimension.
    """

    def __init__(self, input_dim: int, text_dim: int):
        super().__init__()
        self.proj = nn.Linear(input_dim, text_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)
