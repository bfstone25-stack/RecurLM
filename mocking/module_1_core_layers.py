
"""
Module 1: Core Layers (Fixed-Point Attention Wrapper)

This module implements a *Self-Adaptive Iterative Depth* (SAID) wrapper that can sit on top
of **any** Transformer-like block `T(z)`. It repeatedly applies T until a halting condition
is met or a maximum number of steps is reached.

Key ideas:
- Fixed-point iteration: z_{m+1} = lambda * T(z_m) + (1 - lambda) * z_m
- Token-level halting via an L2 threshold (applied to the entire batch tensor for simplicity)
- Returns both the final tensor and the effective iteration count m_bar
"""

from __future__ import annotations

from typing import Protocol, Tuple
import torch
import torch.nn as nn
from torch import Tensor


class StandardBlock(Protocol):
    """Protocol for a standard transformer-style block: attention + ffn.
    In practice, this can be a nn.Module with __call__/forward signature (x: Tensor) -> Tensor."""
    def __call__(self, x: Tensor) -> Tensor: ...


class DummyTransformerBlock(nn.Module):
    """A tiny transformer-like block for demos/tests.
    Replace with a real attention+FFN stack in production."""
    def __init__(self, d_model: int):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.ffn(x)  # residual-style update


class FixedPointAttentionLayer(nn.Module):
    """
    Self-Adaptive Iterative Depth (SAID) wrapper.

    Args:
        transformer_layer: the operator T(z)
        m_max: maximum iterations
        epsilon: halting threshold on ||z_{m+1} - z_m||_2
        lambda_: relaxation factor in the fixed-point update
    """
    def __init__(
        self,
        transformer_layer: StandardBlock,
        m_max: int = 6,
        epsilon: float = 1e-4,
        lambda_: float = 0.5,
    ) -> None:
        super().__init__()
        self.transformer_layer = transformer_layer
        self.m_max = int(m_max)
        self.epsilon = float(epsilon)
        self.lambda_ = float(lambda_)

    def forward(self, h_t: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Runs the iterative thinking loop:
            z^(0) = h_t
            z^(m+1) = lambda * T(z^(m)) + (1 - lambda) * z^(m)

        Returns:
            (z, m_bar): final tensor and number of iterations actually taken.
        """
        z = h_t
        m_bar = self.m_max  # default to max, will be lowered if we halt early

        for m in range(self.m_max):
            z_prime = self.transformer_layer(z)
            z_next = self.lambda_ * z_prime + (1.0 - self.lambda_) * z

            # Compute a global delta (could be per-token in an advanced version).
            delta = torch.linalg.vector_norm((z_next - z).reshape(z.shape[0], -1), ord=2).mean()

            if delta.item() < self.epsilon:
                m_bar = m + 1
                z = z_next
                break

            z = z_next

        return z, torch.tensor(float(m_bar), device=z.device)
