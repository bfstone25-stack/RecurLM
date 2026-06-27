
"""
Module 6: Observability Client (Prometheus wrapper)

- Imports are guarded; if prometheus_client is missing, methods become no-ops.
"""

from __future__ import annotations

try:
    import prometheus_client
    from prometheus_client import Histogram, Counter, Gauge  # noqa: F401
    _HAVE_PROM = True
except Exception:
    _HAVE_PROM = False

from typing import Optional


if _HAVE_PROM:
    FIXED_POINT_STEPS = Histogram(
        "titans_fixed_point_steps_m",
        "Distribution of actual fixed-point iteration steps (m_bar)",
        buckets=[1, 2, 3, 4, 5, 6],
    )
    MOE_EXPERT_ROUTING = Counter(
        "titans_moe_expert_routing_total",
        "Total tokens routed to each expert",
        ["expert_id"],
    )
    AGENT_TOOL_CALLS = Counter(
        "titans_agent_tool_calls_total",
        "Total tool calls initiated by the agent layer",
        ["tool_name", "status"],
    )


class ObservabilityClient:
    def __init__(self, port: int = 8000) -> None:
        self.port = port
        if _HAVE_PROM:
            try:
                prometheus_client.start_http_server(port)
                print(f"[Observability] Prometheus server started on port {port}.")
            except OSError:
                print(f"[Observability] Prometheus server already running on port {port}.")
        else:
            print("[Observability] Prometheus not installed; metrics disabled.")

    def log_fixed_point_steps(self, m_bar: float) -> None:
        if _HAVE_PROM:
            FIXED_POINT_STEPS.observe(m_bar)

    def log_moe_routing(self, expert_id: int) -> None:
        if _HAVE_PROM:
            MOE_EXPERT_ROUTING.labels(expert_id=str(expert_id)).inc()

    def log_agent_tool_call(self, tool_name: str, success: bool) -> None:
        if _HAVE_PROM:
            status_str = "success" if success else "failure"
            AGENT_TOOL_CALLS.labels(tool_name=tool_name, status=status_str).inc()
