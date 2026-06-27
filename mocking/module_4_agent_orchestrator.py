
"""
Module 4: Agent & Tooling Layer (Sandboxed tool execution)

Implements:
- A minimal SandboxedToolExecutor with a very restricted calculator
- AgentOrchestrator that decides whether to call a tool and returns the structured result
"""

from __future__ import annotations

from typing import List, Optional
import json
import math

import torch
import torch.nn as nn
from torch import Tensor


class ToolExecutionError(Exception):
    pass


class SandboxedToolExecutor:
    """Extremely restricted calculator; replace with a real sandbox for production.
    This evaluates only basic arithmetic on numbers and + - * / () ** with a tiny whitelist.
    """

    _ALLOWED_NAMES = {
        # Only safe math constants/functions you want to expose:
        "pi": math.pi,
        "e": math.e,
        # Add selected functions if desired, e.g., "sqrt": math.sqrt
    }

    def __init__(self, timeout_sec: float = 1.5) -> None:
        self.timeout_sec = timeout_sec

    def calculator(self, expr: str) -> str:
        # Remove whitespace; forbid suspicious chars
        if any(x in expr for x in ["__", "import", "exec", "eval", "os.", "sys.", "`", ";"]):
            raise ToolExecutionError("Unsafe expression")
        # Evaluate with empty builtins
        try:
            val = eval(expr, {"__builtins__": {}}, self._ALLOWED_NAMES.copy())
            return str(val)
        except Exception as e:
            raise ToolExecutionError(str(e))


class DummyPolicyHead(nn.Module):
    """A tiny policy head stub: returns logits over actions for demo/testing.
    action_vocab example: ['<NO_TOOL>', 'calculator']
    """
    def __init__(self, d_model: int, num_actions: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, num_actions)

    def forward(self, h_t: Tensor, o_ltm: Tensor, c_history: Tensor) -> Tensor:
        fused = h_t + 0.1 * o_ltm.unsqueeze(0)  # naive fuse
        return self.proj(fused.mean(dim=1))  # [B, num_actions]


class AgentOrchestrator:
    def __init__(self, policy_head: nn.Module, action_vocab: List[str]) -> None:
        self.policy_head = policy_head
        self.action_vocab = action_vocab
        self.idx_to_action = {i: a for i, a in enumerate(action_vocab)}
        self.no_tool_id = action_vocab.index("<NO_TOOL>")
        self.exec = SandboxedToolExecutor()

    def execute_step(self, h_t: Tensor, o_ltm: Tensor, c_history: Tensor) -> Optional[str]:
        logits = self.policy_head(h_t, o_ltm, c_history)
        action_idx = int(torch.argmax(logits, dim=-1).item())
        action_name = self.idx_to_action[action_idx]

        if action_idx == self.no_tool_id:
            return None

        if action_name == "calculator":
            # In a real system, args would come from model tokens (JSON)
            expr = "2*3+4"
            try:
                out = self.exec.calculator(expr)
                return f"<TOOL_RESULT>{out}</TOOL_RESULT>"
            except ToolExecutionError as e:
                return f"<TOOL_ERROR>{str(e)[:100]}</TOOL_ERROR>"

        # Unknown action -> no-op
        return None
