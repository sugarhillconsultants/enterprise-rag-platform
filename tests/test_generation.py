"""
tests/test_generation.py

Grounded answers through the LLM gateway (app/generation.py), against a
fake gateway (httpx.MockTransport). The property that matters: the prompt
is tagged with the highest classification among its chunks, so the
gateway's policy can keep S/TS text off third-party APIs.
"""

import json
import os
import sys
from dataclasses import dataclass

import httpx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.generation import GatewayClient, GatewayError, build_messages, highest_classification


@dataclass
class Chunk:
    chunk_id: str
    text: str
    visibility: str


class FakeGateway:
    """Records /v1/chat bodies; answers like the gateway, or with a set error."""

    def __init__(self, status=200, body=None, headers=None):
        self.chats, self.tokens = [], 0
        self.status, self.body, self.headers = status, body, headers or {}
        self.content = "Rotate the key [1]."   # what the model "answers"; a test may set it

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            self.tokens += 1
            assert json.loads(request.content)["client_id"] == "rag-platform"
            return httpx.Response(200, json={"access_token": f"t{self.tokens}", "expires_in": 900})
        assert request.headers["authorization"].startswith("Bearer t")
        body = json.loads(request.content)
        self.chats.append(body)
        if self.status != 200:
            return httpx.Response(self.status, json=self.body or {"detail": "refused"}, headers=self.headers)
        pinned = any(t in ("classification:S", "classification:TS") for t in body["tags"])
        return httpx.Response(200, json={
            "content": self.content, "model": "qwen2.5-7b-instruct",
            "served_by": "self_hosted", "route": "pin:" + body["tags"][0] if pinned else "default",
            "cost_usd": 0.0001, "latency_ms": 1200, "total_latency_ms": 1300,
        })


def client(fake):
    return GatewayClient("http://gateway", "rag-platform", "s3cret", transport=httpx.MockTransport(fake))


U = Chunk("runbook::0", "Rotate leaked keys within one hour.", "U")
S = Chunk("ir-plan::2", "Escalate to the on-call lead.", "S")
TS = Chunk("op::7", "Indicator list for operation X.", "TS")


@pytest.mark.parametrize("labels,expected", [
    (["U"], "U"),
    (["U", "S"], "S"),
    (["S", "U", "TS", "U"], "TS"),
    ([], "U"),
    (["U", "SECRET"], "TS"),  # unknown label: fail closed, never "unclassified"
    (["U", ""], "TS"),
    (["u"], "TS"),            # labels are case-sensitive; a lowercase one is unknown
])
def test_highest_classification(labels, expected):
    assert highest_classification(labels) == expected


def test_prompt_is_tagged_with_the_highest_chunk_label():
    fake = FakeGateway()
    a = client(fake).answer("How fast do we rotate keys?", [U, TS])
    assert fake.chats[0]["tags"] == ["classification:TS", "task:rag-answer"]
    assert a.classification == "TS" and a.route == "pin:classification:TS"


def test_unclassified_context_is_tagged_u():
    fake = FakeGateway()
    client(fake).answer("q", [U])
    assert fake.chats[0]["tags"][0] == "classification:U"


def test_prompt_contains_only_the_retrieved_chunks_numbered():
    msgs = build_messages("Who do we escalate to?", [U, S])
    assert msgs[0]["role"] == "system" and "ONLY" in msgs[0]["content"]
    assert "[1] (runbook::0; " in msgs[1]["content"] and "[2] (ir-plan::2; " in msgs[1]["content"]
    assert "Question: Who do we escalate to?\n\n" in msgs[1]["content"]


def test_answer_fields_come_from_the_gateway():
    a = client(FakeGateway()).answer("q", [U])
    assert (a.text, a.served_by, a.model, a.latency_ms) == ("Rotate the key [1].", "self_hosted", "qwen2.5-7b-instruct", 1300)


def test_token_is_reused():
    fake = FakeGateway()
    c = client(fake)
    c.answer("q", [U]); c.answer("q", [U])
    assert fake.tokens == 1


@pytest.mark.parametrize("status", [403, 413, 429])
def test_gateway_refusals_pass_through_with_retry_after(status):
    fake = FakeGateway(status=status, body={"detail": "policy says no"}, headers={"retry-after": "30"})
    with pytest.raises(GatewayError) as exc:
        client(fake).answer("q", [TS])
    assert exc.value.status == status and "policy says no" in exc.value.detail
    assert exc.value.retry_after == "30"


def test_gateway_failure_is_502():
    with pytest.raises(GatewayError) as exc:
        client(FakeGateway(status=500)).answer("q", [U])
    assert exc.value.status == 502


def test_unreachable_gateway_is_502():
    def down(request):
        raise httpx.ConnectError("refused", request=request)
    with pytest.raises(GatewayError) as exc:
        GatewayClient("http://gateway", "rag-platform", "x", transport=httpx.MockTransport(down)).answer("q", [U])
    assert exc.value.status == 502


def test_not_configured_without_env(monkeypatch):
    monkeypatch.delenv("LLM_GATEWAY_URL", raising=False)
    assert GatewayClient.from_env() is None


# --- the /ask endpoint, end to end inside the app (needs the app's web deps)

def test_ask_endpoint_tags_and_returns_route(monkeypatch):
    pytest.importorskip("jose")
    pytest.importorskip("passlib")
    from fastapi.testclient import TestClient
    import app.main as m

    fake = FakeGateway()
    monkeypatch.setattr(m, "_gateway", client(fake))
    monkeypatch.setattr(m, "_documents", {})
    monkeypatch.setattr(m, "_document_visibility", {})
    monkeypatch.setattr(m, "_sources", {})
    monkeypatch.setattr(m, "_held", {})
    tc = TestClient(m.app)
    tok = tc.post("/token", data={"username": "analyst", "password": os.environ.get("DEMO_PASSWORD", "changeme123")}).json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}
    tc.post("/ingest", json={"source_id": "runbook", "text": "Rotate leaked API keys within one hour of discovery.", "visibility": "U"}, headers=h)
    tc.post("/ingest", json={"source_id": "op", "text": "Operation X indicator list: leaked API keys from the build server.", "visibility": "TS"}, headers=h)

    r = tc.post("/ask", json={"query": "leaked API keys", "top_k": 2}, headers=h)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["classification"] == "TS"           # a TS chunk was in the prompt
    assert fake.chats[-1]["tags"][0] == "classification:TS"
    assert body["route"] == "pin:classification:TS" and body["served_by"] == "self_hosted"
    assert {c["visibility"] for c in body["citations"]} == {"U", "TS"}


def test_ask_endpoint_503_when_not_configured(monkeypatch):
    pytest.importorskip("jose")
    pytest.importorskip("passlib")
    from fastapi.testclient import TestClient
    import app.main as m

    monkeypatch.setattr(m, "_gateway", None)
    tc = TestClient(m.app)
    tok = tc.post("/token", data={"username": "analyst", "password": os.environ.get("DEMO_PASSWORD", "changeme123")}).json()["access_token"]
    r = tc.post("/ask", json={"query": "x"}, headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 503


def test_ask_endpoint_passes_429_retry_after(monkeypatch):
    pytest.importorskip("jose")
    pytest.importorskip("passlib")
    from fastapi.testclient import TestClient
    import app.main as m

    monkeypatch.setattr(m, "_gateway", client(FakeGateway(status=429, headers={"retry-after": "17"})))
    monkeypatch.setattr(m, "_documents", {})
    monkeypatch.setattr(m, "_document_visibility", {})
    monkeypatch.setattr(m, "_sources", {})
    monkeypatch.setattr(m, "_held", {})
    tc = TestClient(m.app)
    tok = tc.post("/token", data={"username": "analyst", "password": os.environ.get("DEMO_PASSWORD", "changeme123")}).json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}
    tc.post("/ingest", json={"source_id": "a", "text": "Some text about phishing.", "visibility": "U"}, headers=h)
    r = tc.post("/ask", json={"query": "phishing"}, headers=h)
    assert r.status_code == 429 and r.headers["retry-after"] == "17"
