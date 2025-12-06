
try:
    from prometheus_client import Histogram, start_http_server
    _HAVE_PROM = True
except Exception:
    _HAVE_PROM = False

DEPTH_HIST = Histogram('titans_depth', 'Fixed Point Iterations', buckets=[1, 2, 3, 4, 5, 6]) if _HAVE_PROM else None

class TelemetryClient:
    def __init__(self, port: int = 8001) -> None:
        if _HAVE_PROM:
            try:
                start_http_server(port)
                print(f"[Telemetry] Prometheus exporter started on :{port}")
            except OSError:
                print("[Telemetry] Exporter already running.")
        else:
            print("[Telemetry] prometheus_client not installed; metrics disabled.")

    def log_depth(self, m_bar: float) -> None:
        if _HAVE_PROM and DEPTH_HIST is not None:
            DEPTH_HIST.observe(m_bar)
