import torch
import torch.nn as nn
from torch import Tensor
from typing import Tuple


class SAIDTransformerBlock(nn.Module):
    """
    A minimal Transformer block used inside SAID iteration.
    This avoids TransformerEncoderLayer's internal residual loops,
    keeping the fixed-point operator well-defined.
    """
    def __init__(self, d_model: int, nhead: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, 4 * d_model)
        self.linear2 = nn.Linear(4 * d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        attn_out, _ = self.attn(x, x, x)
        x = x + self.dropout(attn_out)
        x = self.norm1(x)

        ff = self.linear2(torch.relu(self.linear1(x)))
        x = x + self.dropout(ff)
        x = self.norm2(x)

        return x


class FixedPointAttentionLayer(nn.Module):
    """
    Full SAID implementation with per-token halting.
    Tracks halting steps and freezes tokens that converge early.
    """
    def __init__(self, d_model: int, m_max: int = 6,
                 epsilon: float = 1e-4, lambda_: float = 0.5,
                 nhead: int = 8):
        super().__init__()
        self.m_max = m_max
        self.epsilon = epsilon
        self.lambda_ = lambda_
        self.block = SAIDTransformerBlock(d_model, nhead=nhead)

    def forward(self, h_t: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        h_t: (B, L, D)
        Returns:
            z: final representation
            halting_steps: (B, L)
            halting_mask:  (B, L) boolean mask
        """
        B, L, D = h_t.shape
        z = h_t

        halting_steps = torch.zeros(B, L, device=h_t.device)
        active_mask = torch.ones(B, L, dtype=torch.bool, device=h_t.device)

        for m in range(self.m_max):

            z_prime = self.block(z)

            z_next = self.lambda_ * z_prime + (1 - self.lambda_) * z

            delta = torch.norm((z_next - z), dim=-1)  # (B, L)

            newly_halted = (delta < self.epsilon) & active_mask

            halting_steps[newly_halted] = m + 1
            active_mask = active_mask & (~newly_halted)

            # Freeze halted tokens
            z = torch.where(
                active_mask.unsqueeze(-1),
                z_next,
                z
            )

            if not active_mask.any():
                break

        # For tokens that never halted
        halting_steps[halting_steps == 0] = float(self.m_max)

        return z, halting_steps, (~active_mask)
