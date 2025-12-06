import torch
import torch.nn as nn
from torch import Tensor
from typing import List, Tuple


class TopKRouter(nn.Module):
    """
    Router that computes softmax gate and selects Top-r experts.
    """
    def __init__(self, d_model: int, num_experts: int, top_r: int = 2, capacity_factor: float = 1.0):
        super().__init__()
        self.num_experts = num_experts
        self.top_r = top_r
        self.capacity_factor = capacity_factor

        self.router = nn.Linear(d_model, num_experts)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        x : (B, L, D)

        Returns:
          selected_experts: (B, L, top_r)
          gates: (B, L, top_r)
          capacity: int
        """
        B, L, D = x.shape

        logits = self.router(x)            # (B, L, E)
        gates = torch.softmax(logits, dim=-1)

        top_gates, top_indices = torch.topk(gates, self.top_r, dim=-1)  # (B,L,r)

        # Capacity = how many tokens per expert
        capacity = int(self.capacity_factor * (B * L / self.num_experts))

        return top_indices, top_gates, capacity


class FFNExpert(nn.Module):
    """
    A simple FFN expert: MLP with a hidden dimension multiplier.
    """
    def __init__(self, d_model: int, expansion: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, expansion * d_model),
            nn.ReLU(),
            nn.Linear(expansion * d_model, d_model)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class SparseMoE(nn.Module):
    """
    Mix-of-Experts module applying Top-r routing.

    Implements:
      - Token dispatch
      - Expert execution
      - Weighted output combine
      - Load balancing loss tracking
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int = 16,
        top_r: int = 2,
        capacity_factor: float = 1.0,
        expansion: int = 4
    ):
        super().__init__()

        self.router = TopKRouter(
            d_model=d_model,
            num_experts=num_experts,
            top_r=top_r,
            capacity_factor=capacity_factor,
        )

        self.experts = nn.ModuleList([
            FFNExpert(d_model, expansion=expansion)
            for _ in range(num_experts)
        ])

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        x : (B, L, D)
        Returns:
           out: (B, L, D)
           load_balancing_loss: scalar tensor
        """

        B, L, D = x.shape

        top_idx, top_gates, capacity = self.router(x)  # (B,L,r), (B,L,r)

        # Compute load balancing loss (Shazeer et al. 2017)
        router_probs = torch.softmax(self.router.router(x), dim=-1).mean(dim=(0, 1))
        expert_usage = router_probs * self.router.num_experts
        load_balancing_loss = (expert_usage * router_probs).sum()

        # Prepare output buffer
        out = torch.zeros_like(x)

        # Dispatch + compute + combine
        for r in range(self.router.top_r):

            expert_idx = top_idx[:, :, r]       # (B,L)
            gate = top_gates[:, :, r].unsqueeze(-1)  # (B,L,1)

            for expert_id in range(self.router.num_experts):

                mask = (expert_idx == expert_id)  # (B,L)

                if not mask.any():
                    continue

                selected_tokens = x[mask]  # (N,D)

                expert_out = self.experts[expert_id](selected_tokens)

                # Scatter back to output
                out[mask] += gate[mask] * expert_out

        return out, load_balancing_loss
