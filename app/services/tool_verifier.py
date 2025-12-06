# services/tool_verifier.py

import torch
from typing import Dict


class ToolVerifier:
    """
    Checks tool output and computes execution consistency loss L_exec.
    """

    def __init__(self):
        self.loss_fn = torch.nn.MSELoss()

    def verify(self, model_pred: str, tool_output: Dict) -> float:
        """
        Computes whether the model’s claim aligns with the tool output.
        For now, numeric consistency only.
        """
        if not tool_output.get("ok", False):
            return 0.0  # no penalty for tool error cases

        try:
            model_val = float(model_pred)
            tool_val = float(tool_output["output"])
            loss = (model_val - tool_val) ** 2
            return loss
        except Exception:
            return 0.0
