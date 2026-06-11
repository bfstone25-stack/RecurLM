"""
Tool registry for Titans++ MoE+Tools module.
Each tool: (argument: str) -> str
"""
import math
from typing import Callable


class ToolExecutionError(Exception):
    pass


# ── Calculator ────────────────────────────────────────────────────────────────

def calculator(expr: str) -> str:
    allowed  = {"pi": math.pi, "e": math.e}
    forbidden = ["__", "import", "exec", "eval", "os.", "sys.", "`", ";"]
    if any(tok in expr for tok in forbidden):
        raise ToolExecutionError("Unsafe expression rejected")
    try:
        return str(eval(expr, {"__builtins__": {}}, allowed.copy()))
    except Exception as exc:
        return f"Error: {exc}"


# ── Multimodal RAG Retriever ──────────────────────────────────────────────────

def retriever_tool(query: str) -> str:
    """
    Query the multimodal knowledge base (text + images + audio).

    Argument formats:
      "What is fixed-point attention?"              → full-text search
      "modality=image|transformer architecture"     → image-only search
      "image:/path/to/img.png"                      → image-anchored search
    """
    from app.rag.retriever import get_retriever

    retriever = get_retriever()
    modalities = None

    if query.startswith("modality="):
        parts      = query.split("|", 1)
        modalities = [m.strip() for m in parts[0].replace("modality=", "").split(",")]
        query      = parts[1] if len(parts) > 1 else ""

    if query.startswith("image:"):
        results = retriever.search_by_image(query[len("image:"):].strip(), top_k=5)
    else:
        results = retriever.search(query, top_k=5, modalities=modalities)

    return retriever.format_for_injection(results)


# ── Bug 8 fix: use Callable, not bare `callable` ──────────────────────────────
TOOL_REGISTRY: dict[str, Callable[[str], str]] = {
    "calculator": calculator,
    "retriever":  retriever_tool,
}
