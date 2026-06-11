"""
OpenTelemetry tracing for Titans++ with Jaeger export.
Each of the 4 modules gets its own span under a parent decode_step span.
"""
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
import os

_tracer: trace.Tracer | None = None


def init_tracing(service_name: str = "titans-plus-plus") -> None:
    global _tracer

    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    endpoint = os.getenv("OTLP_ENDPOINT", "http://jaeger:4317")
    exporter = OTLPSpanExporter(endpoint=endpoint, insecure=True)
    provider.add_span_processor(BatchSpanProcessor(exporter))

    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer(service_name)


def get_tracer() -> trace.Tracer:
    global _tracer
    if _tracer is None:
        init_tracing()
    return _tracer


def span(name: str):
    """Context manager: creates a child span under the active trace context."""
    return get_tracer().start_as_current_span(name)
