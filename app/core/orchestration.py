"""
LangGraph-based Titans++ decode pipeline.

Design rules that avoid previous bugs:
  1. State TypedDict contains ONLY tensors + scalars — no PyTorch modules.
  2. Model modules are captured by closure when build_graph(model) is called.
  3. node_plan_tool sets state["tool_name"]; route_tool() only reads it.
  4. All SAID layers are iterated (not just layers[0]).
"""
from __future__ import annotations

import time
from typing import Any, Optional

import torch
from torch import Tensor

from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict

from common import metrics, telemetry


# ── State schema ───────────────────────────────────────────────────────────────
# Only plain Python / tensor values — no nn.Module objects.
class DecodeState(TypedDict):
    h_t: Any            # Tensor (B, L, D)
    q: Any              # Tensor (B, D)  — pooled query, set by ltm_read
    o_ltm: Any          # Tensor (B, D)  — LTM readout
    logits: Any         # Tensor (B, D)  — final hidden (lm_head applied upstream)
    tool_name: str      # empty = no tool
    tool_result: str
    lb_loss: float
    exec_loss: float
    mm_losses: dict
    said_mean_iters: float
    moe_entropy: float


def build_graph(model: Any) -> Any:
    """
    Build a compiled LangGraph for one decode step.
    `model` is a TitansModel instance captured by closure.
    """

    # ── Node implementations (closures over `model`) ───────────────────────────

    def node_said_reasoning(state: DecodeState) -> dict:
        with telemetry.span("titans.said"):
            t0 = time.perf_counter()
            z = state["h_t"]
            total_iters = 0.0

            # Run ALL SAID layers — fixes the layers[0]-only bug
            for layer in model.layers:
                z, halting_steps, _ = layer(z)
                total_iters += halting_steps.float().mean().item()

            mean_iters = total_iters / max(len(model.layers), 1)
            elapsed = time.perf_counter() - t0

            metrics.SAID_ITERATIONS.observe(mean_iters)
            metrics.SAID_LATENCY.observe(elapsed)

        return {"h_t": z, "said_mean_iters": mean_iters}

    def node_ltm_read(state: DecodeState) -> dict:
        with telemetry.span("titans.ltm.read"):
            t0 = time.perf_counter()
            q = state["h_t"].mean(dim=1)          # (B, D)
            o_ltm = model.ltm.read(q)
            metrics.LTM_READ_LATENCY.observe(time.perf_counter() - t0)
            metrics.LTM_SIZE.set(len(model.ltm.store.keys))
        return {"q": q, "o_ltm": o_ltm}

    def node_fuse(state: DecodeState) -> dict:
        # Broadcast o_ltm across sequence length and add residually
        fused = state["h_t"] + state["o_ltm"].unsqueeze(1)
        return {"h_t": fused}

    def node_moe_dispatch(state: DecodeState) -> dict:
        with telemetry.span("titans.moe"):
            t0 = time.perf_counter()
            z_out, lb_loss = model.moe(state["h_t"])

            with torch.no_grad():
                router_probs = torch.softmax(
                    model.moe.router.router(state["h_t"]), dim=-1
                ).mean(dim=(0, 1))
                entropy = -(router_probs * (router_probs + 1e-9).log()).sum().item()

            metrics.MOE_LATENCY.observe(time.perf_counter() - t0)
            metrics.MOE_LB_LOSS.set(lb_loss.item())
            metrics.MOE_ENTROPY.set(entropy)

        return {"h_t": z_out, "lb_loss": lb_loss.item(), "moe_entropy": entropy}

    def node_plan_tool(state: DecodeState) -> dict:
        """Decides which tool to call (or none). Separated from routing function."""
        with telemetry.span("titans.tool.plan"):
            tool_name, _ = model.tool_planner(state["q"], state["o_ltm"])
        return {"tool_name": tool_name if tool_name != "NO_TOOL" else ""}

    def node_execute_tool(state: DecodeState) -> dict:
        with telemetry.span("titans.tool.execute"):
            t0 = time.perf_counter()
            tool_name = state["tool_name"]
            token_text, tool_info = model.tool_executor.execute(tool_name, "AUTO")
            elapsed = time.perf_counter() - t0

            status = "ok" if tool_info.get("ok") else "error"
            metrics.TOOL_CALLS_TOTAL.labels(tool_name=tool_name, status=status).inc()
            metrics.TOOL_LATENCY.labels(tool_name=tool_name).observe(elapsed)

        return {"tool_result": token_text, "exec_loss": 0.0}

    def node_ltm_write(state: DecodeState) -> dict:
        with telemetry.span("titans.ltm.write"):
            t0 = time.perf_counter()
            model.ltm.write(state["q"], state["o_ltm"])
            metrics.LTM_WRITE_LATENCY.observe(time.perf_counter() - t0)
            metrics.LTM_SIZE.set(len(model.ltm.store.keys))
        return {}

    def node_generate_output(state: DecodeState) -> dict:
        with telemetry.span("titans.generate"):
            logits = model.lm_head(state["h_t"][:, -1, :])
        return {"logits": logits}

    # ── Pure routing function — reads state, returns route string only ─────────
    def route_tool(state: DecodeState) -> str:
        return "execute_tool" if state["tool_name"] else "ltm_write"

    # ── Graph assembly ─────────────────────────────────────────────────────────
    g = StateGraph(DecodeState)

    g.add_node("said_reasoning",   node_said_reasoning)
    g.add_node("ltm_read",         node_ltm_read)
    g.add_node("fuse",             node_fuse)
    g.add_node("moe_dispatch",     node_moe_dispatch)
    g.add_node("plan_tool",        node_plan_tool)
    g.add_node("execute_tool",     node_execute_tool)
    g.add_node("ltm_write",        node_ltm_write)
    g.add_node("generate_output",  node_generate_output)

    g.set_entry_point("said_reasoning")
    g.add_edge("said_reasoning",  "ltm_read")
    g.add_edge("ltm_read",        "fuse")
    g.add_edge("fuse",            "moe_dispatch")
    g.add_edge("moe_dispatch",    "plan_tool")
    g.add_conditional_edges(
        "plan_tool",
        route_tool,
        {"execute_tool": "execute_tool", "ltm_write": "ltm_write"},
    )
    g.add_edge("execute_tool",    "ltm_write")
    g.add_edge("ltm_write",       "generate_output")
    g.add_edge("generate_output", END)

    return g.compile()
