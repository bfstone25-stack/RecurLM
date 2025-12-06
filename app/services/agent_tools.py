# app/services/agent_tools.py

import math

class ToolExecutionError(Exception):
    pass


# -----------------------------
# 1. Individual Tool Functions
# -----------------------------
def calculator(expr: str) -> str:
    """Safe math evaluator."""
    allowed = {"pi": math.pi, "e": math.e}
    if any(x in expr for x in ["__", "import", "exec", "eval", "os.", "sys.", "`", ";"]):
        raise ToolExecutionError("Unsafe expression")
    try:
        val = eval(expr, {"__builtins__": {}}, allowed.copy())
        return str(val)
    except Exception as e:
        return f"Error: {e}"


# -----------------------------
# 2. TOOL REGISTRY
# -----------------------------
TOOL_REGISTRY = {
    "calculator": calculator,
    # Later: "retriever": retriever_tool,
    # Later: "sql": sql_tool,
    # Later: "python": python_exec,
}
