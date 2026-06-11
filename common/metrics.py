"""
Prometheus metrics for all four Titans++ modules:
  HM  — Hybrid Memory (LTM + STM)
  SAID — Self-Adaptive Iterative Depth (fixed-point)
  MoE  — Mixture-of-Experts routing
  XMod — Cross-Modal alignment
"""
from prometheus_client import Counter, Histogram, Gauge, start_http_server
import threading

_started = False
_lock = threading.Lock()


def start_metrics_server(port: int = 8001) -> None:
    global _started
    with _lock:
        if not _started:
            start_http_server(port)
            _started = True


# ── Request-level ──────────────────────────────────────────────────────────────
REQUEST_TOTAL = Counter(
    "titans_requests_total",
    "Total decode requests",
    ["status"],
)
REQUEST_LATENCY = Histogram(
    "titans_request_latency_seconds",
    "End-to-end decode latency",
    buckets=[0.1, 0.25, 0.5, 1, 2, 5, 10, 30],
)

# ── SAID (fixed-point attention) ───────────────────────────────────────────────
SAID_ITERATIONS = Histogram(
    "titans_said_iterations",
    "Fixed-point iterations per token batch",
    buckets=[1, 2, 3, 4, 5, 6],
)
SAID_LATENCY = Histogram(
    "titans_said_latency_seconds",
    "SAID module latency",
    buckets=[0.01, 0.05, 0.1, 0.5, 1, 2],
)

# ── Hybrid Memory (LTM) ────────────────────────────────────────────────────────
LTM_SIZE = Gauge(
    "titans_ltm_entries",
    "Current number of LTM key-value entries",
)
LTM_READ_LATENCY = Histogram(
    "titans_ltm_read_latency_seconds",
    "LTM attention-read latency",
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1],
)
LTM_WRITE_LATENCY = Histogram(
    "titans_ltm_write_latency_seconds",
    "LTM write+compress latency",
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1],
)

# ── MoE routing ────────────────────────────────────────────────────────────────
MOE_ENTROPY = Gauge(
    "titans_moe_routing_entropy",
    "Shannon entropy of expert routing distribution (higher = more balanced)",
)
MOE_LATENCY = Histogram(
    "titans_moe_latency_seconds",
    "MoE dispatch latency",
    buckets=[0.005, 0.01, 0.05, 0.1, 0.5],
)
MOE_LB_LOSS = Gauge(
    "titans_moe_load_balancing_loss",
    "Current MoE load-balancing regularization loss",
)

# ── Tool invocation ────────────────────────────────────────────────────────────
TOOL_CALLS_TOTAL = Counter(
    "titans_tool_calls_total",
    "Tool invocations",
    ["tool_name", "status"],
)
TOOL_LATENCY = Histogram(
    "titans_tool_latency_seconds",
    "Tool execution latency",
    ["tool_name"],
    buckets=[0.01, 0.05, 0.1, 0.5, 1, 5],
)

# ── Cross-modal alignment ──────────────────────────────────────────────────────
XMODAL_ALIGN_LOSS = Gauge(
    "titans_xmodal_alignment_loss",
    "Cross-modal alignment loss (image↔text)",
)
XMODAL_CLIP_LOSS = Gauge(
    "titans_xmodal_clip_loss",
    "CLIP contrastive loss",
)
