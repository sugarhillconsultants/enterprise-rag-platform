"""
tests/test_tracing.py

The /ask trace (app/tracing.py): retrieval and generation spans, and the
trace context handed to the gateway so its spans join the same trace.
Skipped when OpenTelemetry isn't installed (tracing is optional).
"""

import os
import sys

import pytest

pytest.importorskip("opentelemetry.sdk")
from opentelemetry import trace  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tests.test_generation import TS, U, FakeGateway, client  # noqa: E402

EXPORTER = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
trace.set_tracer_provider(_provider)


class RecordingGateway(FakeGateway):
    def __init__(self):
        super().__init__()
        self.traceparents = []

    def __call__(self, request):
        if request.url.path == "/v1/chat":
            self.traceparents.append(request.headers.get("traceparent"))
        return super().__call__(request)


def test_generation_span_and_traceparent_to_the_gateway():
    EXPORTER.clear()
    fake = RecordingGateway()
    client(fake).answer("How fast do we rotate keys?", [U, TS])
    (span,) = [s for s in EXPORTER.get_finished_spans() if s.name == "generation"]
    assert span.attributes["rag.classification"] == "TS" and span.attributes["rag.chunks"] == 2
    assert span.attributes["gateway.served_by"] == "self_hosted"
    # The gateway's server span becomes a child of this one.
    tp = fake.traceparents[0]
    assert tp.split("-")[1] == format(span.context.trace_id, "032x")
    assert tp.split("-")[2] == format(span.context.span_id, "016x")


def test_ask_trace_has_retrieval_then_generation_and_no_text(monkeypatch):
    pytest.importorskip("jose")
    pytest.importorskip("passlib")
    from fastapi.testclient import TestClient
    import app.main as m

    fake = RecordingGateway()
    monkeypatch.setattr(m, "_gateway", client(fake))
    monkeypatch.setattr(m, "_documents", {})
    monkeypatch.setattr(m, "_document_visibility", {})
    monkeypatch.setattr(m, "_sources", {})
    monkeypatch.setattr(m, "_held", {})
    tc = TestClient(m.app)
    tok = tc.post("/token", data={"username": "analyst",
                                  "password": os.environ.get("DEMO_PASSWORD", "changeme123")}).json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}
    secret = "Operation X indicator list from the build server"
    tc.post("/ingest", json={"source_id": "op", "text": secret, "visibility": "TS"}, headers=h)
    EXPORTER.clear()
    with trace.get_tracer("test").start_as_current_span("POST /ask"):  # stands in for the server span
        assert tc.post("/ask", json={"query": "indicator list", "top_k": 1}, headers=h).status_code == 200
    spans = {s.name: s for s in EXPORTER.get_finished_spans()}
    retrieval, generation = spans["retrieval"], spans["generation"]
    assert retrieval.attributes["rag.chunks"] == 1 and retrieval.attributes["rag.classification"] == "TS"
    assert retrieval.end_time <= generation.start_time
    assert retrieval.context.trace_id == generation.context.trace_id
    for s in spans.values():
        assert not any(secret in str(v) or "indicator list" in str(v) for v in (s.attributes or {}).values())
