# services/tool_executor.py

from typing import Tuple, Dict, Any
from app.services.agent_tools import TOOL_REGISTRY


class ToolExecutor:
    """
    Unified interface for calling tools.
    Returns structured tokens ready to inject into the model.
    """

    def __init__(self):
        self.registry = TOOL_REGISTRY

    def execute(self, tool_name: str, argument: str) -> Tuple[str, Dict[str, Any]]:
        """
        Runs the tool and returns a structured token dictionary.
        """
        if tool_name not in self.registry:
            return "[TOOL_ERROR: Unknown tool]", {"tool": tool_name, "ok": False}

        tool_fn = self.registry[tool_name]

        try:
            output = tool_fn(argument)

            structured = {
                "tool": tool_name,
                "argument": argument,
                "output": output,
                "ok": True,
            }

            # A readable token injected into LLM stream
            token_text = f"<tool:{tool_name}> {argument} -> {output} </tool>"

            return token_text, structured

        except Exception as e:
            return f"<tool_error:{tool_name}> {str(e)} </tool_error>", {
                "tool": tool_name,
                "error": str(e),
                "ok": False,
            }
