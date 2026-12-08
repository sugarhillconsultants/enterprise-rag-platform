"""
app/tracing.py

OpenTelemetry for /ask (self-hosted-llm-platform, Phase 6): one trace from
this service's retrieval through the LLM gateway to the model.

    POST /ask                     this service (FastAPI)
      retrieval                   hybrid search + rerank: chunks, top classification
      generation                  the call to the gateway
        POST /v1/chat             the gateway, continuing this trace (traceparent)
          backend self_hosted     ...and the gateway's own spans below

Off unless OTEL_EXPORTER_OTLP_ENDPOINT is set, and optional altogether: with
the OpenTelemetry packages not installed every span is a no-op, so the
service, its tests and its CI run exactly as before. Spans carry counts and
labels, never query text, chunk text or answers.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

try:
    from opentelemetry import propagate, trace

    _tracer = trace.get_tracer("enterprise-rag-platform")
except ImportError:  # OpenTelemetry not installed: tracing is simply absent
    propagate = trace = _tracer = None


@contextmanager
def span(name: str, **attributes):
    """A span with these attributes, or nothing when OpenTelemetry is absent."""
    if _tracer is None:
        yield None
        return
    with _tracer.start_as_current_span(name, attributes=attributes) as s:
        yield s


def inject(headers: dict) -> dict:
    """Add the current trace context (traceparent) to outgoing headers."""
    if propagate is not None:
        propagate.inject(headers)
    return headers


def setup(app) -> bool:
    """SDK, OTLP exporter and FastAPI instrumentation, when an endpoint is set."""
    if trace is None or not (os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
                             or os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")):
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    name = os.environ.get("OTEL_SERVICE_NAME", "enterprise-rag-platform")
    provider = TracerProvider(resource=Resource.create({"service.name": name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app, excluded_urls="health", exclude_spans=["receive", "send"])
    return True
