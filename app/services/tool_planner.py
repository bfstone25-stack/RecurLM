import torch
import torch.nn as nn
from torch import Tensor
from typing import Dict, Tuple


class ToolPlanner(nn.Module):
    """π(a|s) = softmax(U [h_t ; o_ltm]) — picks which tool to call."""

    def __init__(self, d_model: int, tool_list: Dict[str, int]):
        super().__init__()
        self.tool_list = tool_list
        self.num_tools = len(tool_list) + 1  # +1 for NO_TOOL

        self.mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, self.num_tools),
        )

    def forward(self, h_t: Tensor, o_ltm: Tensor) -> Tuple[str, float]:
        """
        h_t:   (B, D)
        o_ltm: (B, D)
        Returns tool_name, confidence for the first batch element.
        """
        fused = torch.cat([h_t, o_ltm], dim=-1)   # (B, 2D)
        logits = self.mlp(fused)                   # (B, num_tools)
        probs  = torch.softmax(logits, dim=-1)     # (B, num_tools)

        # Bug 4 fix: argmax returns (B,) when batched; use [0] to get scalar
        top_idx = int(probs.argmax(dim=-1)[0].item())
        conf    = float(probs[0, top_idx].item())

        for name, idx in self.tool_list.items():
            if idx == top_idx:
                return name, conf

        return "NO_TOOL", conf
