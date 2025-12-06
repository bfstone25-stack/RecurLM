# services/tool_planner.py

import torch
import torch.nn as nn
from torch import Tensor
from typing import Dict, Tuple, Optional


class ToolPlanner(nn.Module):
    """
    Decides whether to call a tool and which tool to call.
    π(a|s) = softmax(U [h_t ; o_ltm])
    """

    def __init__(self, d_model: int, tool_list: Dict[str, int]):
        super().__init__()
        self.tool_list = tool_list
        self.num_tools = len(tool_list) + 1  # +1 for "NO_TOOL"

        self.mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, self.num_tools)
        )

    def forward(self, h_t: Tensor, o_ltm: Tensor) -> Tuple[str, float]:
        """
        h_t:  (B, D) pooled hidden state
        o_ltm: (B, D)
        Returns:
            tool_name (str)
            confidence (float)
        """
        B, D = h_t.shape

        fused = torch.cat([h_t, o_ltm], dim=-1)      # (B, 2D)
        logits = self.mlp(fused)                     # (B, num_tools)
        probs = torch.softmax(logits, dim=-1)

        top_idx = probs.argmax(dim=-1).item()
        conf = probs.max().item()

        # Map index → tool name
        for name, idx in self.tool_list.items():
            if idx == top_idx:
                return name, conf

        return "NO_TOOL", conf
